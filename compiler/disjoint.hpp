#pragma once
// Do two iterations of a loop ever touch the same element?
#include "ir.hpp"

namespace vg {
// No iteration stores into an element of the array that another one stores, or loads if that counts.
// The indices of two iterations are equal only if they are equal on every axis. Nothing writes the steady arrays.
// False says only that no proof was found, not that two iterations meet. For stores alone, the launch then checks the
// writers at run time. With loads, it writes a new version of the array.
bool disjoint(Node loop, Node array, const Set<Node>& steady, bool loads);
}
