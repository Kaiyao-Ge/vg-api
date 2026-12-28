#pragma once
#include <memory>

namespace vg { struct Input; }

// Keep AppKit and Objective-C ownership in window.mm. Offscreen and compute never start NSApplication.
class MacWindow {
  struct State;
  std::unique_ptr<State> state;
public:
  MacWindow();
  ~MacWindow();
  void* open(int width, int height);
  bool poll();
  void snapshot(vg::Input&) const;
};
