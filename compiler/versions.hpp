#pragma once
// New versions of arrays for parallel loops, and copies of values that a second name can still read.
#include "ir.hpp"

namespace vg {
// Mark every place where a second name starts to refer to an array, image or mesh, so that later writes through one
// name do not change the value of the other. Local arrays that a function returns and arguments that the call cannot
// change are not marked.
void shareValues(Program& program);
// The arrays that a called function reads. This leaves out what the arguments of the call read themselves.
Set<> capturedReads(const Program& program, Node call);
// Returns whether this range visits every element of the array, or false if only the device knows the count. `order`
// is the result of `overwrites`. Returns std::nullopt if the compiler does not know the sides. The host then compares
// them before the launch.
std::optional<bool> covers(const Program& program, string_view name, Node count, Node array,
                           const std::vector<int>& order);
// Every lane reads the contents from before the launch, except for its own stores. If a lane may read an element that
// another lane stores, the stores go to a new version of the array. If two lanes may store into the same element, an
// owner array tracks the writers at run time.
std::pair<Node, Access> versionLoop(Program& program, Batch& batch, Node loop, const Access& access,
                                    Table<Type>& scope);
}
