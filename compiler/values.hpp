#pragma once
// Two rewrites of calls after parsing: short functions replace their calls, then the operands around the calls that
// remain get a fixed order.
#include "layout.hpp"

namespace vg {
// Replace a call of a one-line formula by the formula if each argument is still evaluated exactly once. Literals and
// variables can repeat. Proofs, constant folding and shaders then work on the body of functions such as clamp.
// In a parallel loop, also replace a call of a small function that only defines variables and returns a value, if it
// reads elements.
void inlineCalls(Table<Function>& functions, Names& reserved, const Records& state,
                 const Table<SteadyCall, const Site*>& steadyCalls);
// Bind the operands around a call, so that each is evaluated once and from left to right.
void orderValues(Table<Function>& functions, Names& reserved, const Records& state);
}
