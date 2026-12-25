#pragma once
#include "frames.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

using std::cos;
using std::sin;
#ifdef VG_COMPUTE
#include "compute.hpp"
#else
#include <glm/glm.hpp>
using glm::mat4;
using glm::vec2;
using glm::vec3;
using glm::vec4;
template <int... i, class V>
auto swizzled(const V& v) {
  return glm::vec<sizeof...(i), float>(v[i]...);
}
#endif
// Where a part of a value lies. offsetof does not know the columns of a matrix.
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
