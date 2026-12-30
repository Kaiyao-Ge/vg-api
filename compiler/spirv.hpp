#pragma once
// Write shaders as SPIR-V 1.5 modules, straight from the typed program.
#include "layout.hpp"

namespace vg {
enum Storage : uint32_t {
  UNIFORM = 0, INPUT = 1, OUTPUT = 3, WORKGROUP = 4, PRIVATE = 6, FUNCTION = 7, PUSH = 9, BUFFER = 12
};

// Bindings and push constant offsets come from the plan that the host code uses.
struct Binding {
  string_view name;
  Type type;
  string_view mode;
  int number;
};
struct Field {
  string_view name;
  Type type;
  int offset;
};
struct Interface {
  std::vector<Binding> rows = {};
  Storage storage = PUSH;  // A large block of values is a buffer instead of push constants.
  std::vector<Field> fields = {};
  Table<int> images = {};  // Sampled image -> binding. The key of a cube is # and the index of its image in `rows`.
};

struct ComputeShader {
  std::string bytes, key;  // The key omits only OpName instructions.
};
ComputeShader computeShader(const Program& program, const Interface& interface, Node loop, const Access& access,
                            const Layouts& abi, bool tile);
std::string vertexShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi);
std::string fragmentShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi);
// A vertex and a fragment shader that copy each pixel of the target images to all samples of the attachments. The
// images have consecutive bindings that start at `first`.
std::pair<std::string, std::string> loadShaders(const Program& program, Node loop, int first, const Layouts& abi);
}
