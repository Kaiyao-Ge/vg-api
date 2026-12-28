#include "native.hpp"

#include <cstdio>

#include "parser.hpp"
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

// The prefixes differ, because a function of the user can have the same name as one of VG.
std::string symbol(string_view name, const Function& fn) {
  return fn.provided.empty() ? join("vg_ext_", name) : join("vg_lib_", fn.provided);
}

static NativeDeclaration declaration(string_view name, const Function& fn) {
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
  auto id = symbol(name, fn);
  return {id, join("int32_t ", id, "(", listed(args, ", "), ");")};
}

std::optional<NativeDeclaration> nativeDeclaration(const Parser& parser, string_view name) {
  if (!parser.externals.has(name) || parser.signatures.at(name).stage != "cpu") return {};
  return declaration(name, parser.externalFunction(name));
}

static std::string cHeader(const std::vector<std::string>& declarations) {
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

std::string header(const Parser& parser, std::string* registration) {
  std::vector<std::string> declarations;
  for (auto& [name, _] : parser.externals)
    if (auto d = nativeDeclaration(parser, name)) {
      declarations.push_back(std::move(d->prototype));
      if (registration) *registration += join("VG_NATIVE(", d->symbol, ")\n");
    }
  return cHeader(declarations);
}

std::string header(const Program& program) {
  std::vector<std::string> declarations;
  for (auto& [name, fn] : program.functions)
    if (fn.external) declarations.push_back(declaration(name, fn).prototype);
  return cHeader(declarations);
}

std::string signatures(const Program& program) {
  std::vector<std::string> all;
  auto add = [&](string_view name, const Function& fn) {
    std::vector<std::string> params;
    for (size_t i = 0; i < fn.params.size(); ++i) {
      Node p = fn.params[i];
      auto mode = fn.external ? (*fn.external)[i] : fn.writable.has(p->name) ? "write" : "";
      params.push_back(join(p->type, mode.empty() ? "" : " ", mode));
    }
    all.push_back(join(fn.external ? "extern " : "", fn.result, " ", name, "(", listed(params, ", "), ")"));
  };
  for (auto name : program.exports) add(name, program.functions.at(name));
  for (auto& [name, fn] : program.functions)
    if (fn.external) add(symbol(name, fn), fn);
  std::ranges::sort(all);  // The result must not depend on the order in the source.
  return listed(all, "; ");
}

Interface::Interface(const Program& program) : exports(program.exports.begin(), program.exports.end()) {
  for (auto& [name, fn] : program.functions)
    if (fn.external) imports.push_back(symbol(name, fn));
  std::ranges::sort(exports);
  std::ranges::sort(imports);
}

std::string moduleHeader(const Program& program) {
  const Interface api(program);
  std::string macros, methods, externs;
  for (size_t slot = 0; auto name : api.exports) {
    auto& fn = program.functions.at(name);
    std::vector<std::string> params, args{show(slot++)}, outputs, inputs;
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
    macros += join("#ifdef ", name, "\n#error \"vg: ", name,
                   " is a macro in this program, give the export another name\"\n#endif\n");
    outputs.insert(outputs.end(), inputs.begin(), inputs.end());
    auto result = cppType(fn.result);
    methods += join("\n  ", result, " ", name, "(", listed(params, ", "), ") {\n    return invoke(",
                    ascii(name), ", [&](Call& call) {\n      ", listed(outputs, " "),
                    "\n      return call.run<", result, ">(", listed(args, ", "), ");\n    });\n  }");
  }
  for (auto& name : api.imports)
    externs += join("\n    reinterpret_cast<void*>(&", name, "),");
  const auto code = join(R"(class Module : public Session {
public:
  using Session::Session;
)", methods, R"(
};
inline void run(const Options& options, auto body) {
  const auto folder = std::filesystem::path(VG_FILE).parent_path();
  const ObjectCode code(folder, )", ascii(signatures(program)), ", ", api.exports.size(), ", {", externs, R"(
  });
  vg_context context;
  execute(folder, context.connect(options), [&](Frames& f) {
    Module module(f, code, context);
    body(module);
  });
}
)");
  // One program can link several modules. The hash gives the class of each module a namespace of its own.
  uint64_t hash = 0xCBF29CE484222325;
  for (unsigned char c : join(listed(program.files, "\n"), code)) hash = (hash ^ c) * 0x100000001B3;
  return join(R"(#pragma once
#include "session.hpp"
#include "vg_native.h"
)", macros, "namespace vg {\ninline namespace module", hash, " {\n", code, "}\n} // namespace vg\n");
}
}
