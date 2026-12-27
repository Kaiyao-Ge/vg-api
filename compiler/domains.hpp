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
// Store every global scalar that a launch writes in an array of one element.
void bindScalars(Program& program);
// Before its launches, an entry gives each result of variable length a length that the launches can write.
//
// A launch over complete arrays requires equal lengths. The host compares the lengths that it knows. On Vulkan, if
// only the device knows one of them or the length of the result, a separate launch compares them and publishes the
// common count, or zero if they differ.
void bindLengths(Program& program);
}
