#pragma once
// The C and C++ headers between VG and native code. Array arguments are logical spans.
#include "ir.hpp"

namespace vg {
struct Parser;
struct NativeDeclaration {
  std::string symbol, prototype;
};
std::optional<NativeDeclaration> nativeDeclaration(const Parser& parser, string_view name);
// All declarations from the entry and its imports, before filtering for reachability.
std::string header(const Parser& parser, std::string* registration = nullptr);
std::string header(const Program& program);
// The C name of an extern function: vg_lib_NAME for those that VG has in lib/, vg_ext_NAME for those of the user.
std::string symbol(string_view name, const Function& fn);
// The signatures of all exports and extern functions. The host and the module both store this text, and the runtime
// compares the two.
std::string signatures(const Program& program);
// Stable slots for the generated header, program descriptor and indirect calls.
struct Interface {
  std::vector<string_view> exports;
  std::vector<std::string> imports;
  explicit Interface(const Program& program);
};
// The C++ class of a module.
std::string moduleHeader(const Program& program);
}
