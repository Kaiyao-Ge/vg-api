#pragma once
// Parallel versions, and values that a second name still sees.
#include "ir.hpp"

namespace vg {
// Preserve earlier values only where a second observable binding is formed.
void shareValues(Program& program);
// Read the entry version. Only cross-lane reads require a second buffer.
std::pair<Node, Access> versionLoop(Program& program, Batch& batch, Node loop, const Access& access,
                                    Table<Type>& scope);
}
