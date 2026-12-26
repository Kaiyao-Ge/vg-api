#pragma once
// Typed VG host code, and compute bodies for the CPU, as the text of one LLVM module.
#include "codegen.hpp"

namespace vg {
// The text and the options of the code generator determine the object file.
std::string listing(const Program& program, const Launches& layout);
}
