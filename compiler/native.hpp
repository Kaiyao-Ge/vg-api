#pragma once
// The C and C++ headers between VG and native code. Array arguments are logical spans.
#include "ir.hpp"

namespace vg {
std::string header(const Program& program);
// The C name of an extern function: vg_lib_NAME for those that VG has in lib/, vg_ext_NAME for those of the user.
std::string symbol(string_view name, const Function& fn);
// The functions between a host and its module. Both keep this text, and the runtime compares them.
std::string signatures(const Program& program);
// The C++ class of a module. Its functions are in app.o.
std::string moduleHeader(const Program& program);
}
