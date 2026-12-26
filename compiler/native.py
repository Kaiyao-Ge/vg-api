"""The C and C++ headers between VG and native code. Array arguments are logical spans."""
import json

from .ir import F32, I32, STRING, VOID

C_TYPE = {I32: "int32_t", F32: "float", STRING: "const char*"}
CPP_TYPE = {I32: "int", F32: "float", VOID: "void"}


def header(program):
    declarations = []
    for name, fn in program.functions.items():
        if fn.external is None:
            continue
        args = ["vg_context* ctx"]
        for p, mode in zip(fn.params, fn.external):
            if mode:
                const = "const " if mode == "read" else ""
                axes = range(p.type.rank) if p.type.rank > 1 else [""]
                args.append(const + C_TYPE[p.type.element] + "* v_" + p.name)
                args.extend(f"int32_t n{k}_{p.name}" for k in axes)
            else:
                args.append(C_TYPE[p.type] + " v_" + p.name)
        if fn.result != VOID:
            args.append(C_TYPE[fn.result] + "* result")
        declarations.append(f"int32_t vg_ext_{fn.provided or name}({', '.join(args)});")
    return """#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vg_context vg_context;
int32_t vg_error(vg_context*, const char*);
""" + "\n".join(declarations) + """
#ifdef __cplusplus
}
#endif
"""


def symbol(name, fn):
    """How app.o calls an extern function. The launcher looks for those of the user in their own library."""
    return "vg_ext_" + fn.provided if fn.provided else "vg_user_" + name


def module_header(program):
    """The C++ class of a module. Its functions are in app.o."""
    methods, externs = [], []
    for name, location in program.exports.items():
        fn = program.functions[name]
        params, args, outputs, inputs = [], [json.dumps("fn." + name)], [], []
        for i, p in enumerate(fn.params):
            arg = "v_" + p.name
            if p.type.array:
                const, bindings = ("", outputs) if p.name in fn.writable else ("const ", inputs)
                params.append("auto&& " + arg)
                bindings.append(f"auto& arg{i} = call.bind<{const}{CPP_TYPE[p.type.element]}>({arg});")
                arg = f"&arg{i}.view"
            else:
                params.append(f"{CPP_TYPE[p.type]} {arg}")
            args.append(arg)
        result = CPP_TYPE[fn.result]
        methods.append(f"""
  {result} {name}({', '.join(params)}) {{
    return invoke({json.dumps(f"{location} {name}")}, [&](Call& call) {{
      {' '.join(outputs + inputs)}
      return call.run<{result}>({', '.join(args)});
    }});
  }}""")
    for name, fn in program.functions.items():
        if fn.external is not None:
            externs.append(f"""
    if (name == "{symbol(name, fn)}") return reinterpret_cast<void*>(&vg_ext_{fn.provided or name});""")
    return f"""#pragma once
#include "session.hpp"
#include "vg_native.h"
namespace vg {{
class Module : public Session {{
public:
  Module(Frames& f, const ObjectCode& code) : Session(f, code) {{}}
{''.join(methods)}
}};
inline void run(const Options& options, auto body) {{
  const auto folder = std::filesystem::path(__FILE__).parent_path();
  const auto code = load(folder, []([[maybe_unused]] const std::string& name) -> void* {{{''.join(externs)}
    return nullptr;
  }});
  execute(folder, options, [&](Frames& f) {{
    Module module(f, *code);
    body(module);
  }});
}}
}} // namespace vg
"""


def wrapper(name, fn):
    lines = [f'vg::NativeCall call(vg, native, "{name}");']
    args, outputs = ["&native"], []
    for p, mode in zip(fn.params, fn.external):
        arg = "v_" + p.name
        if not mode:
            args.append(arg + (".c_str()" if p.type == STRING else ""))
            continue
        buf = "buf_" + p.name
        if mode != "read":
            discard = f", !{arg}.view.length" if mode == "write" else ""
            lines.append(f"vg.detach({arg}.view{discard});")
        lines.append(f"vg::Borrow {buf}(call, {arg}, {str(mode != 'write').lower()}, "
                     f"{str(mode != 'read').lower()});")
        args.append(buf + ".data.data()")
        args.extend([f"{arg}.length({k})" for k in range(p.type.rank)] if p.type.rank > 1 else
                    [f"int32_t({buf}.data.size())"])
        if mode != "read":
            outputs.append(f"{buf}.commit();")
    if fn.result != VOID:
        lines.append(C_TYPE[fn.result] + " result{};")
        args.append("&result")
    lines.append(f"call.check(vg_ext_{fn.provided or name}({', '.join(args)}));")
    if fn.result == STRING:
        lines.append("auto value = call.copyString(result);")
    lines.extend(outputs)
    if fn.result != VOID:
        lines.append("return value;" if fn.result == STRING else "return result;")
    return "\n".join(lines)
