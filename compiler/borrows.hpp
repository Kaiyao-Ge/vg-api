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
// The variable and the fields that name this place, nothing for other values.
std::vector<string_view> location(Node value);
// Shaders have no stack.
void checkRecursion(const Parser& parser);
// A call borrows its writable arguments while its body runs.
// Parts of one image with computed numbers pass here. The program compares the numbers before the call.
void checkBorrows(const Parser& parser);
// CPU state records never become device layouts. Give each field its own slot.
void bindValues(Parser& parser);
}
