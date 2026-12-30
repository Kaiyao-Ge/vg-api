#pragma once
// Read plan.txt and globals.bin. Schedule reads the batch rows, and render.cpp loads the triangles of meshes.bin.
#include "device.hpp"
#include <bit>
#include <charconv>
#include <fstream>

// Triangles from meshes.bin.
struct Mesh {
  std::string name;
  uint32_t count;
  size_t bytes;
};

struct Loop {
  std::string kind, source, depth;
  size_t kernel = 0;  // Index of the loop owning the compute module and pipeline.
  std::vector<std::string> colors, reads;
  vk::Extent2D tile;  // The size of a 2D workgroup in pixels. Zero for a 1D workgroup.
  std::vector<size_t> cubes;
  bool tested = false;  // The depth is only compared, not written.
  bool smooth = false;
  std::optional<size_t> instances;
  vk::CullModeFlags cull = vk::CullModeFlagBits::eNone;
  std::array<Buffer, GpuQueue::capacity> draws{};
  // An image parameter does not name its format, so a draw needs one pipeline for each set of formats.
  std::map<std::pair<std::vector<vk::Format>, Samples>, vk::UniquePipeline> pipelines;
  std::array<vk::DescriptorSet, GpuQueue::capacity> sets{};
};

inline std::vector<uint32_t> readWords(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  auto size = std::streamoff(file.tellg());
  if (size < 0 || size % 4)
    throw std::runtime_error("Cannot read " + path.string());
  std::vector<uint32_t> words(size / 4);
  if (size && !file.seekg(0).read(reinterpret_cast<char*>(words.data()), size))
    throw std::runtime_error("Cannot read " + path.string());
  return words;
}

// The contents of plan.txt and globals.bin. Launch records the commands of the loops.
struct Plan {
  std::vector<uint32_t> globals;
  std::vector<Mesh> meshes;
  size_t uploaded = 0;
  uint32_t arraySlots = 0, maxReads = 0, storageImages = 0, workgroupSize = 0;
  Schedule schedule;
  std::vector<Loop> loops;

  // Mesh rows describe consecutive slices of meshes.bin. Only loop rows select shaders.
  explicit Plan(const std::filesystem::path& module) : globals(readWords(module / "globals.bin")) {
    std::ifstream file(module / "plan.txt");
    if (!file)
      throw std::runtime_error("Cannot read VG plan.txt");
    std::string header;
    if (!(file >> header >> workgroupSize) || header != "workgroup" || !std::has_single_bit(workgroupSize))
      throw std::runtime_error("Missing or invalid workgroup size in plan.txt. Rebuild the VG module.");
    for (std::string line; std::getline(file, line);) {
      std::istringstream fields(line);
      Loop op;
      if (!(fields >> op.kind))
        continue;
      if (op.kind == "batch") {
        schedule.readBatch(fields, loops.size());
        continue;
      }
      if (op.kind == "arrays") {
        if (!(fields >> arraySlots) || !arraySlots)
          throw std::runtime_error("Invalid array binding count: " + line);
        continue;
      }
      if (op.kind == "images") {
        if (!(fields >> maxReads >> storageImages))
          throw std::runtime_error("Invalid image binding count: " + line);
        continue;
      }
      fields >> op.source;
      if (op.kind == "mesh") {
        uint32_t count;
        size_t bytes;
        if (!(fields >> count >> bytes) || !count || count % 3 || !bytes || bytes % count)
          throw std::runtime_error("Invalid mesh: " + line);
        meshes.push_back({op.source, count, bytes});
        uploaded += bytes;
        continue;
      }
      const bool shaded = op.kind == "color" || op.kind == "over" || op.kind == "add";
      if (shaded) {
        std::string names;
        fields >> names;
        std::istringstream list(names);
        for (std::string name; std::getline(list, name, ',');)
          op.colors.push_back(name.substr(name.find(':') + 1));
        op.smooth = names.starts_with("smooth:");
      }
      // Loops of kind depth and discard write only depth. A loop of kind depth has no fragment shader.
      const bool drawn = shaded || op.kind == "depth" || op.kind == "discard";
      if (drawn) {
        fields >> op.depth;
        op.tested = op.depth.starts_with("in:");
        op.depth = op.depth == "-" ? "" : op.depth.substr(op.tested ? 3 : 0);
      } else if (op.kind != "compute" && op.kind != "kernel")
        throw std::runtime_error("Unknown loop: " + line);
      if (!fields)
        throw std::runtime_error("Missing loop source or target: " + line);
      op.kernel = loops.size();
      for (std::string name; fields >> name;) {
        if (name.starts_with('=')) {
          const auto end = name.data() + name.size();
          size_t index = 0;
          auto [next, error] = std::from_chars(name.data() + 1, end, index);
          if (drawn || op.kernel != loops.size() || error != std::errc{} || next != end || index >= loops.size() ||
              loops[index].kernel != index || loops[index].kind != op.kind)
            throw std::runtime_error("Invalid compute module reference: " + line);
          op.kernel = index;
          continue;
        }
        if (name.starts_with('@') && drawn) {
          op.instances = std::stoul(name.substr(1));
          continue;
        }
        if (name.starts_with('!')) {
          op.cull = name == "!front" ? vk::CullModeFlagBits::eBack : vk::CullModeFlagBits::eFront;
          continue;
        }
        if (name.starts_with('/')) {
          std::istringstream size(name.substr(1));
          char x;
          size >> op.tile.width >> x >> op.tile.height;
          continue;
        }
        if (name.starts_with('#')) {
          op.cubes.push_back(std::stoul(name.substr(1)));
          continue;
        }
        op.reads.push_back(name);
      }
      loops.push_back(std::move(op));
    }
    if (!loops.empty() && (schedule.batches.empty() || schedule.batches.back().end != loops.size()))
      throw std::runtime_error("Missing batch schedule");
    for (const auto& loop : loops)
      maxReads = std::max(maxReads, uint32_t(loop.reads.size()));
  }
};
