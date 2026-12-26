#include "native.hpp"

#include <cstdio>

#include "utf8.hpp"

namespace vg {
static string_view cType(Type t) { return t == I32 ? "int32_t" : t == F32 ? "float" : "const char*"; }
static string_view cppType(Type t) { return t == I32 ? "int" : t == F32 ? "float" : "void"; }

// A literal of C++ with ASCII characters only.
static std::string ascii(string_view text) {
  std::string result = "\"";
  for (char32_t c : decode(text)) {
    char data[16];
    if (c == '"' || c == '\\') result += '\\', result += char(c);
    else if (c >= 0x20 && c < 0x7F) result += char(c);
    else std::snprintf(data, sizeof data, "\\U%08x", unsigned(c)), result += data;
  }
  return result + "\"";
}

std::string header(const Program& program) {
  std::vector<std::string> declarations;
  for (auto& [name, fn] : program.functions) {
    if (!fn.external) continue;
    std::vector<std::string> args{"vg_context* ctx"};
    for (size_t i = 0; i < fn.params.size(); ++i) {
      Node p = fn.params[i];
      auto mode = (*fn.external)[i];
      if (mode.empty()) {
        args.push_back(join(cType(p->type), " v_", p->name));
        continue;
      }
      args.push_back(join(mode == "read" ? "const " : "", cType(p->type->element), "* v_", p->name));
      for (int k = 0; k < p->type->rank; ++k)
        args.push_back(join("int32_t n", p->type->rank > 1 ? show(k) : "", "_", p->name));
    }
    if (fn.result != VOID) args.push_back(join(cType(fn.result), "* result"));
    auto label = fn.provided.empty() ? name : fn.provided;
    declarations.push_back(join("int32_t vg_ext_", label, "(", listed(args, ", "), ");"));
  }
  return join(R"(#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vg_context vg_context;
int32_t vg_error(vg_context*, const char*);
)", listed(declarations, "\n"), R"(
#ifdef __cplusplus
}
#endif
)");
}

string_view symbol(string_view name, const Function& fn) {
  return fn.provided.empty() ? text("vg_user_", name) : text("vg_ext_", fn.provided);
}

std::string moduleHeader(const Program& program) {
  std::string methods, externs;
  for (auto& [name, location] : program.exports) {
    auto& fn = program.functions.at(name);
    std::vector<std::string> params, args{ascii(join("fn.", name))}, outputs, inputs;
    for (size_t i = 0; i < fn.params.size(); ++i) {
      Node p = fn.params[i];
      auto arg = join("v_", p->name);
      if (p->type->array()) {
        const bool writes = fn.writable.has(p->name);
        params.push_back("auto&& " + arg);
        (writes ? outputs : inputs).push_back(join("auto& arg", i, " = call.bind<", writes ? "" : "const ",
                                                   cppType(p->type->element), ">(", arg, ");"));
        arg = join("&arg", i, ".view");
      } else {
        params.push_back(join(cppType(p->type), " ", arg));
      }
      args.push_back(arg);
    }
    outputs.insert(outputs.end(), inputs.begin(), inputs.end());
    auto result = cppType(fn.result);
    methods += join("\n  ", result, " ", name, "(", listed(params, ", "), ") {\n    return invoke(",
                    ascii(join(location, " ", name)), ", [&](Call& call) {\n      ", listed(outputs, " "),
                    "\n      return call.run<", result, ">(", listed(args, ", "), ");\n    });\n  }");
  }
  for (auto& [name, fn] : program.functions)
    if (fn.external)
      externs += join("\n    if (name == \"", symbol(name, fn), "\") return reinterpret_cast<void*>(&vg_ext_",
                      fn.provided.empty() ? name : fn.provided, ");");
  return join(R"(#pragma once
#include "session.hpp"
#include "vg_native.h"
namespace vg {
class Module : public Session {
public:
  Module(Frames& f, const ObjectCode& code) : Session(f, code) {}
)", methods, R"(
};
inline void run(const Options& options, auto body) {
  const auto folder = std::filesystem::path(__FILE__).parent_path();
  const auto code = load(folder, []([[maybe_unused]] const std::string& name) -> void* {)", externs, R"(
    return nullptr;
  });
  execute(folder, options, [&](Frames& f) {
    Module module(f, *code);
    body(module);
  });
}
} // namespace vg
)");
}
}
