#pragma once
// Logical array slots and call-duration borrows.
#include "ir.hpp"

namespace vg {
struct Parser;
struct Use;
using Uses = std::pmr::vector<Use>;
// What a function body uses: the name of a global array, or a call with the uses of the callee.
struct Use {
  string_view global;
  Node call = {};
  const Uses* uses = nullptr;
};
Uses* newUses();  // A trial shares them with its parser, so they live as long as the compilation.

[[noreturn]] void borrowError(string_view message, const Site* site);
// Report recursive GPU helpers, because shaders have no stack.
void checkRecursion(const Parser& parser);
// A call borrows its writable arguments while its body runs.
// Coordinates that are not literals are compared before the call.
void checkBorrows(const Parser& parser);
// The arguments that this statement or call changes.
std::vector<Node> writtenBy(Node x, const Table<Function>& functions);
// CPU state records never become device layouts. Give each field its own slot.
void bindValues(Parser& parser);
}
