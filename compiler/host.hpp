#pragma once
// Decisions about host access are made after scalar forwarding and GPU fusion.
#include <functional>

#include "ir.hpp"

namespace vg {
struct Traversal {
  Node array, index, start, end;
  bool write;
  Node body;
};
// A CPU loop that visits consecutive elements of one array, while nothing else can observe the array. `write` is true
// if the loop stores the elements.
// Returns std::nullopt if the loop does not match this pattern. Each access then goes through the runtime separately.
std::optional<Traversal> continuous(Node loop);
// Returns the ArrayUse for the arrays that a variable of a function, or a global variable, may refer to: "Host", "Gpu"
// or "Shared".
using Uses = std::function<string_view(std::optional<string_view> function, string_view name)>;
Uses arrayUses(const Program& program);
// Add the ArrayUse to every array allocation in this statement. The statements in the program stay unchanged.
Node localUses(Node node, string_view function, const Uses& use);
}
