#pragma once
// The interface between a program and its target. render.cpp implements it for vulkan, compute.cpp for native.
#include "frames.hpp"
#include <filesystem>

namespace vg {
enum class Mode { Compute, Window, Offscreen };
struct Input {
  std::array<bool, 256> down{};
  int x = -1, y = -1;
  int width = 1440, height = 1080;  // Of the window, or the size it stands for without one.
};
struct Options {
  std::string device;
  std::string storage = "mapped";
  Mode mode = Mode::Compute;
  size_t frames = 0;
  int width = 960, height = 720;  // Of a new window.
  bool report = false;
  std::function<void(uint32_t, uint32_t, std::span<const unsigned char>)> onImage{};
  Input* input = nullptr;
};

// One backend lifetime encloses all host calls, including error unwinding.
void execute(const std::filesystem::path& module, const Options& options,
             const std::function<void(Frames&)>& program);

}  // namespace vg
