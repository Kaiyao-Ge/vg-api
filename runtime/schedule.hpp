#pragma once
// The batches of the plan, and the dependencies between submissions from what each one reads and writes. GpuQueue
// turns a dependency into a barrier.
#include "frames.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// effects contains names from the plan. Every call resolves them to its own arrays and images.
struct Batch {
  size_t begin, end;
  std::string output;  // The image to show if nothing is presented.
  std::vector<std::pair<std::string, AccessMode>> effects;
};

// True if VG_TRACE is set. Every launch then writes a line to standard error.
inline bool tracing() {
  static const bool on = std::getenv("VG_TRACE") != nullptr;
  return on;
}

struct Schedule {
  std::vector<Batch> batches;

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
      if (sep == std::string::npos || (mode != "r" && mode != "rw"))
        throw std::runtime_error("Invalid batch effect: " + use);
      batch.effects.emplace_back(use.substr(sep + 1), mode == "r" ? AccessMode::Read : AccessMode::ReadWrite);
    }
    batches.push_back(std::move(batch));
  }

  static const ArrayView& resolve(Bindings bindings, const std::string& name) {
    return std::ranges::find(bindings, name, &Binding::name)->view;
  }

  void submit(const Batch& batch, Arrays arrays, Bindings bindings, auto&& enqueue) {
    auto resolved = [&](const std::string& name) -> const ArrayView& { return resolve(bindings, name); };
    checkOutputs(arrays);
    // ImagePool::use tracks the dependencies of every layer and level of an image. Here an image only records that
    // the job uses it, which keeps its storage from being freed too early.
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
    // Several arguments can share one storage. Read all histories before recording this submission in any of them.
    uint64_t dependency = 0;
    visit([&](const auto& state, auto mode) {
      dependency = std::max(dependency, state.dependency(mode));
    });
    auto serial = enqueue(dependency, resolved);
    visit([&](auto& state, auto mode) { state.record(mode, serial); });
  }
};
