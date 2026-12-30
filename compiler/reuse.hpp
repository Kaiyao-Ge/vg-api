#pragma once
#include "ir.hpp"

namespace vg {
// Number of invocations in a fixed one-dimensional domain, or zero without a proof.
int64_t fixedExtent(Node count, const Table<Array>& fixed);

// Register the command interface of a shared entry. Remap the lanes once, on success.
bool bindRegion(Program&, Reuse&, const std::vector<int64_t>& dimensions, int64_t lanes);

string_view appendReuse(Program&, Reuse);
void localResults(Program&, const Table<std::vector<Table<string_view>>>& bindings, const Table<string_view>& unknown);

// Select closed, repeatable computations before the target splits their scans and length writes.
void reuseResults(Program& program);
void resultInputs(Program&);
}
