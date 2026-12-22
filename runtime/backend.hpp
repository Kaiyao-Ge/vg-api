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

inline void check(Frames& frames) {
  if (frames.fault.view.storage) {
    int error = frames.read(frames.fault, 0);
    if (error)
      throw std::out_of_range((error & 2) ? "GPU range out of bounds"
                                          : "GPU array index out of bounds");
  }
}
}  // namespace vg
