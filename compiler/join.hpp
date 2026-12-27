#pragma once
// Put loops over the same range that follow each other into one launch.
#include "ir.hpp"

namespace vg {
// The loops of a GPU function, or of calls that follow each other in one list of statements, run as one loop if their
// ranges are equal and no iteration touches an element that another iteration writes. The bodies keep their order, and
// every array still gets all of its values.
//
// If the compiler does not know that the ranges are equal, or that all subscripts are valid, the CPU compares the
// lengths first. If a comparison fails, the original calls run, and report the same errors as without this pass.
//
// Returns the new functions. Their launches certainly stay within the arrays.
Set<> joinLoops(Program& program);
}
