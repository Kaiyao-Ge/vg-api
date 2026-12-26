#pragma once
// The C and C++ headers between VG and native code. Array arguments are logical spans.
#include "ir.hpp"

namespace vg {
std::string header(const Program& program);
// How app.o calls an extern function. The launcher looks for those of the user in their own library.
string_view symbol(string_view name, const Function& fn);
// The C++ class of a module. Its functions are in app.o.
std::string moduleHeader(const Program& program);
}
