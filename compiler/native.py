"""One static C ABI for all host emitters. Array arguments are logical spans."""
from .ir import F32, I32, STRING, VOID

C_TYPE = {I32: "int32_t", F32: "float", STRING: "const char*"}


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
