#pragma once
#include "compute.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

using std::cos;
using std::sin;
// Where a part of a value lies.
template <class T> size_t offsetOf(auto part) {
  static T value{};
  return size_t(reinterpret_cast<const char*>(&part(value)) - reinterpret_cast<const char*>(&value));
}
inline float smoothstep(float low, float high, float x) {
  const float t = std::min(std::max((x - low) / (high - low), 0.0f), 1.0f);
  return t * t * (3 - 2 * t);
}

struct Host {
  Frames& vg;

  bool nextFrame() { return vg.advance(); }
  float seconds() const { return vg.elapsed; }
  float deltaTime() const { return vg.delta; }
  template <typename T> void print(const T& value) const { vg.check(); std::cout << value << '\n'; }
};

template <class Program> void runHost(Frames& frames) {
  Program app{{frames}};
  app.vgInit();
  app.main();
}
