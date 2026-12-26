#pragma once
// The launches of a program in batches, with the arrays and versions that each of them binds.
#include "ir.hpp"

namespace vg {
// Plan once, after all rewrites. Draws may share identical attachments.
void finalize(Program& program, bool sequential);
}
