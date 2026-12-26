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
  Table<int> images = {};  // Sampled by name. A cube has the name # and its place in the rows.
};

std::string computeShader(const Program& program, const Interface& interface, Node loop, const Access& access,
                          const Layouts& abi, bool tile);
std::string vertexShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi);
std::string fragmentShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi);
// Fill every sample of the targets from their pixels, bound from `first` on. A vertex and a fragment shader.
std::pair<std::string, std::string> loadShaders(const Program& program, Node loop, int first, const Layouts& abi);
}
