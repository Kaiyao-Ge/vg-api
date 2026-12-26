#pragma once
// A stream operation holds (destination, *sources, element expression).
#include "ir.hpp"

namespace vg {
inline bool streams(Node node) { return is(node, Map, Reduce, Scan); }
// A size as an expression of the CPU.
Node expression(const Size& size);
// A size that the compiler knows needs new zeros only. Any other temporary lives as long as the call.
Node allocation(Node array, const Size& size, bool zeros = false, const Site* site = nullptr);
// A launch with one lane.
Node single(Nodes statements, string_view name = "");
// One element of an input. Vertices share one mesh origin.
Node element(Node origin);
Node stream(Node origin);
// Is every element new after the first of these steps that uses the array? An unused one needs no value.
// False says only that this is not proven. The array then starts with zeros.
bool defines(Nodes steps, Node array);
Node substitute(Node expr, const Table<Node, Node>& bindings);
Node rename(Node node, const Table<string_view>& names);
// A function of the library as if this place had expanded it, with temporaries of its own.
Function expanded(Program& program, string_view name, const Site* site);
// All that these steps write before their last use of this name, and whether that can change a length.
Table<bool> overwritten(Nodes steps, string_view name);
void lowerStreams(Program& program);
}
