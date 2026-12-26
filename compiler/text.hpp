#pragma once
// A program as text, for people and for the tests.
//
// The tables come first: `$0` types, `@0` places in the source, then `%0` nodes. Each row has the values of the fields
// in order. Rows are numbered in the order of first use, and the operands and body of a node come before the node.
// Equal nodes have separate rows, except nodes without operands, body or place. After the tables, each field of the
// program has one line per entry. A value is one of these:
// - a number, `true`, `false`, `none` or a reference to a table
// - a string in which `"`, `\`, line feed and carriage return are escaped with `\`
// - `(sequence)`, `{set}` sorted by the text of its entries, `[key value]` in the order of the program or
//   `Name(field value)`, with values inside
#include "ir.hpp"

namespace vg {
std::string write(const Program& program);
}
