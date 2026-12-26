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
// One array traversed by a CPU loop, with no intervening observers. A fill only writes it.
// No value says only that the loop has another form. It then visits the elements one by one.
std::optional<Traversal> continuous(Node loop);
// Who uses the objects that a name of a function, or a global name, may stand for: a name of ArrayUse.
using Uses = std::function<string_view(std::optional<string_view> function, string_view name)>;
Uses arrayUses(const Program& program);
// Attach the hint of the allocation site only to the temporary host expression.
Node localUses(Node node, string_view function, const Uses& use);
}
