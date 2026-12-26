#pragma once
// What lib/math.vg declares with "extern gpu": one instruction for each of these functions.
#include "layout.hpp"

namespace vg {
struct Instruction {
  string_view name;
  std::vector<Type> params;  // A vector stands for its components.
  int number = 0;            // The number in GLSL.std.450, or 0 if `spirv` is set.
  string_view spirv = {};    // The name of a SPIR-V instruction.
  string_view cpu = {};      // The function that CPU code calls. If empty, the code generator handles the instruction.
  Value (*value)(std::span<const Value>) = nullptr;  // For constant expressions.
  bool whole = false;  // True if it takes whole vectors. Otherwise it applies to each component.
};
// Returns the instruction for a call or a declaration, or nullptr if there is none, as for functions of the runtime.
const Instruction* instruction(string_view name, Nodes args);
inline const Instruction* instruction(Node node) { return instruction(node->name, node->args); }
}
