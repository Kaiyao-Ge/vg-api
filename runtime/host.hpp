#pragma once
#include "frames.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#ifdef VG_COMPUTE
#include "compute.hpp"
#else
#include <glm/glm.hpp>
using glm::mat4;
using glm::vec2;
using glm::vec3;
using glm::vec4;
using std::cos;
using std::sin;

inline vec3 rotateY(vec3 p, float degreesY) {
  const float a = glm::radians(degreesY);
  return {cos(a) * p.x + sin(a) * p.z, p.y, cos(a) * p.z - sin(a) * p.x};
}
#endif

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
