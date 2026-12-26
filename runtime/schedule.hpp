#pragma once
#include "frames.hpp"
#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// Symbolic names belong to the plan. Resolve them once at each call.
struct Batch {
  size_t begin, end;
  std::string output;  // The image to show if nothing is presented.
  std::vector<std::pair<std::string, AccessMode>> effects;
};

struct Schedule {
  std::vector<Batch> batches;
  std::map<std::string, ArrayView> globals;

  void readBatch(std::istringstream& fields, size_t loopCount) {
    size_t begin = batches.empty() ? 0 : batches.back().end;
    size_t count;
    std::string output;
    if (!(fields >> count >> output) || !count || count > loopCount - begin)
      throw std::runtime_error("Invalid batch extent");
    Batch batch{begin, begin + count, output == "-" ? "" : output, {}};
    for (std::string use; fields >> use;) {
      auto sep = use.find(':');
      auto mode = use.substr(0, sep);
      if (sep == std::string::npos || (mode != "r" && mode != "w" && mode != "rw"))
        throw std::runtime_error("Invalid batch effect: " + use);
      batch.effects.emplace_back(use.substr(sep + 1), mode == "r"   ? AccessMode::Read
                                                      : mode == "w" ? AccessMode::Write
                                                                    : AccessMode::ReadWrite);
    }
    batches.push_back(std::move(batch));
  }

  const ArrayView& resolve(Bindings bindings, const std::string& name) const {
    for (const auto& entry : bindings)
      if (entry.name == name)
        return entry.view;
    auto it = globals.find(name);
    if (it == globals.end())
      throw std::runtime_error(name + " read before first write");
    return it->second;
  }

  void submit(const Batch& batch, Arrays arrays, Bindings bindings, auto&& enqueue) {
    auto resolved = [&](const std::string& name) -> const ArrayView& { return resolve(bindings, name); };
    checkOutputs(arrays);
    // An image orders its layers and levels when they are used. Here it only stays alive.
    auto visit = [&](auto&& apply) {
      auto touch = [&](const ArrayView& v, AccessMode mode) {
        apply(v.storage->access, v.image() ? AccessMode::Size : mode);
      };
      for (const auto& [name, mode] : batch.effects)
        touch(resolved(name), mode);
      for (const auto& entry : bindings)
        if (entry.view.indices)
          apply(entry.view.indices->storage->access, AccessMode::Read);
      for (const auto& arg : arrays) {
        touch(arg.view, arg.access);
        if (arg.view.length)
          apply(arg.view.length->storage->access, AccessMode::Read);
      }
    };
    // Query every alias against the previous state before publishing this submission.
    uint64_t dependency = 0;
    visit([&](const auto& state, auto mode) {
      dependency = std::max(dependency, state.dependency(mode));
    });
    auto serial = enqueue(dependency, resolved);
    visit([&](auto& state, auto mode) { state.record(mode, serial); });
  }
};
