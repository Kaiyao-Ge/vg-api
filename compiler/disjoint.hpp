#pragma once
// Do two iterations of a loop ever touch the same element?
#include "ir.hpp"

namespace vg {
// No iteration stores into an element of the array that another one stores, or loads if that counts.
// The indices of two iterations are equal only if they are equal on every axis. Nothing writes the steady arrays.
bool disjoint(Node loop, Node array, const Set<Node>& steady, bool loads);
}
