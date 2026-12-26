#pragma once
// Logical lengths are inferred before fusion. Only the last pass assigns storage.
#include "ir.hpp"

namespace vg {
// Solve capacity bounds without equating a bound with a live element count.
//
// A temporary has the capacity of what it is made from: a number if every call gives the same one, otherwise an
// expression that each call evaluates. A global array outlives the calls, so it needs a bound for all of them.
// Entries that nobody calls still define arrays. Only what the program reaches and uses is checked.
void inferLengths(Program& program, const Set<>& reached, Set<>& used);
// A value needs no storage if nothing that it reads changes before its last use.
void inlineScalars(Program& program);
// An addressable scalar result uses one element, independently of its location.
void bindScalars(Program& program);
// Before its launches, a function gives each result a length to write. Vulkan compares the lengths of a launch.
//
// Only the device knows some of them, so a launch of its own compares these and leaves the common count, or zero.
void bindLengths(Program& program);
}
