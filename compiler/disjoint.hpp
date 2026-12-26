#pragma once
// Prove that the iterations of a loop touch different elements of an array.
#include "ir.hpp"

namespace vg {
// Returns true if no iteration stores into an element that another iteration stores. With `loads`, no iteration may
// load such an element either. The loop must not write the `steady` arrays.
// The analysis is conservative: false means that two iterations may touch the same element. Without `loads`, the launch
// then tracks the writers at run time, unless the host can check the count. With `loads`, it writes to a new version of
// the array.
bool disjoint(Node loop, Node array, const Set<Node>& steady, bool loads);
}
