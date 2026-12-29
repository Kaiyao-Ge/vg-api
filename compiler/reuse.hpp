#pragma once
#include "ir.hpp"

namespace vg {
// Number of invocations in a fixed one-dimensional domain, or zero without a proof.
int64_t fixedExtent(Node count, const Table<Array>& fixed);

// Select closed, repeatable computations before the target splits their scans and length writes.
void reuseResults(Program& program);
}
