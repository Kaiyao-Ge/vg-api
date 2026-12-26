#pragma once
// The launches of a program in batches, with the arrays and versions that each of them binds.
#include "ir.hpp"

namespace vg {
// Runs once, after all rewrites. Consecutive draws with identical attachments can share a batch.
void finalize(Program& program, bool sequential);
}
