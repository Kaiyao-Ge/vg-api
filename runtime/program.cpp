#include "frames.hpp"

#ifdef VG_LIVE
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>

using glm::mat4;
using glm::vec2;
using glm::vec3;
using glm::vec4;
using std::cos;
using std::sin;

vec3 rotateY(vec3 p, float degreesY) {
  const float a = glm::radians(degreesY);
  return {cos(a) * p.x + sin(a) * p.z, p.y, cos(a) * p.z - sin(a) * p.x};
}

struct Program {
  Frames& vg;

  bool nextFrame() { return vg.next(); }
  float seconds() const { return vg.elapsed; }
  float deltaTime() const { return vg.delta; }
  template <typename T> void print(const T& value) const { std::cout << value << '\n'; }

#include "program.inc"
};

void runProgram(Frames& frames) {
  Program app{frames};
  app.vgInit();
  app.main();
}
#else
void runProgram(Frames& frames) {
  if (frames.next())
    for (size_t i = 0; i < frames.batchCount; ++i)
      frames.launch(i, 0, {}, {}, "<static>");
}
#endif
