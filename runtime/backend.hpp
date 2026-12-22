#pragma once
#include "frames.hpp"
#include <filesystem>

namespace vg {
enum class Mode { Compute, Window, Offscreen };
struct Options {
  std::string device;
  std::string storage = "mapped";
  Mode mode = Mode::Compute;
  size_t frames = 0;
  bool report = false;
  std::function<void(uint32_t, uint32_t, std::span<const unsigned char>)> onImage{};
};

// One backend lifetime encloses all host calls, including error unwinding.
void execute(const std::filesystem::path& module, const Options& options,
             const std::function<void(Frames&)>& program);

}  // namespace vg
