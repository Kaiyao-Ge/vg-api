#pragma once
// A stream operation holds (destination, *sources, element expression).
#include "ir.hpp"

namespace vg {
inline bool streams(Node node) { return is(node, Map, Reduce, Scan); }
// A size as an expression of the CPU.
Node expression(const Size& size);
// The statement that allocates a temporary at the start of a call. An array with a constant size is global and gets new
// storage. Any other array is a local variable of the call. Without `zeros` the contents are undefined.
Node allocation(Node array, const Size& size, bool zeros = false, const Site* site = nullptr);
// A launch with one lane.
Node single(Nodes statements, string_view name = "");
// The placeholder for one element of an input. Meshes with the same vertex type share one.
Node element(Node origin);
Node stream(Node origin);
// Returns true if no step uses the array, or if the first step that uses it writes every element without reading any.
// If this cannot be proved, returns false, and the array starts with zeros.
bool defines(Nodes steps, Node array);
Node substitute(Node expr, const Table<Node, Node>& bindings);
Node rename(Node node, const Table<string_view>& names);
// A function of the library as if this place had expanded it, with temporaries of its own.
Function expanded(Program& program, string_view name, const Site* site);
// The arrays and values that these steps write before their last use of this name. True marks a write that can change
// the length.
Table<bool> overwritten(Nodes steps, string_view name);
// A free name for a function that does the work of these calls.
string_view fusedName(const Table<Function>& functions, Nodes calls);
// Removes those of the named functions that no other function calls and that C++ cannot call.
void dropUncalled(Table<Function>& functions, const Set<>& exports, Set<> names);
void lowerStreams(Program& program);
}
