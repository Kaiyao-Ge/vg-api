#pragma once
#include "ir.hpp"

namespace vg {
// Number of invocations in a fixed one-dimensional domain, or zero without a proof.
int64_t fixedExtent(Node count, const Table<Array>& fixed);

// Resolve repeated calls on known global slots before placing shader helper resources.
void bindResults(Program& program);

// Select closed, repeatable computations before the target splits their scans and length writes.
void reuseResults(Program& program);
}
