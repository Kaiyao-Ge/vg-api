#pragma once
// Reductions and scans become kernels that communicate through ordinary arrays.
#include "ir.hpp"

namespace vg {
constexpr int GROUP_SIZE = 128;
constexpr int TILE[]{16, 8};  // Width and height of a group in a loop over pixels. Images are stored in blocks.

// Returns true for a sum or prefix sum of integers. The library has a sequential definition of both.
bool integerSum(Node loop);
// The name of that definition.
string_view definition(Node loop);
// Substitute the fused projection into the sequential VG sum or scan.
Node serial(const Program& program, Node loop);
void splitCollectives(Program& program, bool reference);
}
