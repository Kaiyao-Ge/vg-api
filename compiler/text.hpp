#pragma once
// A program as text, to compare two compilers and to continue from there.
//
// The tables come first: `$0` types, `@0` places in the source, then `%0` nodes, with the values of their fields in
// order. The numbers count first uses. Operands and bodies come before the node that has them. Equal nodes stay apart,
// except those without operands and place. Then each field of the program has one line per entry. A value is a number,
// `true`, `false`, `none`, a string in which `"`, `\` and both ends of a line have a `\`, a reference to a table, or
// one of these with values inside: `(sequence)`, `{set}` in the order of its written entries, `[key value]` in the
// order of the program, `Name(field value)`.
#include "ir.hpp"

namespace vg {
std::string write(const Program& program);
Program read(string_view text);
std::string quoted(string_view text);
}
