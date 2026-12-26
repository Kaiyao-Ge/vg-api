#pragma once
// What lib/math.vg declares with "extern gpu": one instruction for each of these functions.
#include "layout.hpp"

namespace vg {
struct Instruction {
  string_view name;
  std::vector<Type> params;  // A vector stands for its components.
  int number = 0;            // In GLSL.std.450, or
  string_view spirv = {};    // the name of an instruction of SPIR-V.
  string_view cpu = {};      // A function that LLVM knows. The code generator builds the others itself.
  Value (*value)(std::span<const Value>) = nullptr;  // For constant expressions.
  bool whole = false;  // Does it need whole vectors? Otherwise it takes one component at a time.
};
// The entry of a call or a declaration, none for the functions of the runtime.
const Instruction* instruction(string_view name, Nodes args);
inline const Instruction* instruction(Node node) { return instruction(node->name, node->args); }
}
