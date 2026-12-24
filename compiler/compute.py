"""Compute dispatch decisions shared by source and native code generation."""
from dataclasses import replace

from .access import dispatch_arrays
from .native import wrapper
from .codegen import (ACCESS, HOST, KERNEL, block, conflict_checks, emit, module_header, range_size,
                      prepare_versions, commit_versions, extents, hidden_axes, same_size,
                      origin, records, signature, site_table, typename)
from .collectives import serial
from .host import array_uses
from .ir import I32, helpers
from .layout import layouts
from .shapes import unfold


def collective(program, loop):
    """Empty reductions still publish the identity."""
    dst, _, value = loop.body[-1].args
    if loop.name == "sum" and value.type == I32:
        return block(serial(program, loop).body, KERNEL)
    i = emit(loop.args[0], KERNEL)
    item = emit(value, KERNEL)
    out = emit(dst, KERNEL)
    update = ("vgAcc += vgItem;" if loop.name == "sum" else
              f"if (!{i} || vgItem > vgAcc) vgAcc = vgItem;")
    scan = loop.op == "scan"
    return f"""
    {typename(value.type)} vgAcc = 0;
    for (int {i}=0; {i}<vgN; ++{i}) {{
        vgIteration = {i};
        {block(loop.body[:-1], KERNEL)}
        auto vgItem = {item};
        {update}
        {f"{out}[{i}] = vgAcc;" if scan else ""}
    }}
    {"" if scan else f"{out}[0] = vgAcc;"}
"""


def captures(program, fn, loop):
    functions = helpers(program, *loop.body)
    captured = {n.name for f in functions.values() for s in f.body for n in s.walk() if n.op == "global"}
    captured.update(n.name for stmt in loop.body for n in stmt.walk() if n.op in ("var", "global"))
    scalars = {n: v.type for n, v in program.values.items()}
    scalars.update((p.name, p.type) for p in fn.params if not p.type.array)
    scalars.update((n, I32) for n in program.axes)
    checked = any(n.op in ("valid","claim") for stmt in (*loop.body, *(s for f in functions.values() for s in f.body))
                  for n in stmt.walk())
    return functions, {n: t for n, t in scalars.items() if n in captured}, checked


def dispatch_shape(program, batch):
    """Specify host observations once, independently of the instruction emitter."""
    loop, = batch.loops
    _, count, *checks = loop.args
    if loop.op == "parallel" and loop.name != "map":
        out = None
        if loop.name == "compact" and count.args[0].name in program.rebound:
            # The current source may exceed the declared capacity that the output covers.
            out = next(n.args[0] for s in loop.body for n in s.walk() if n.op == "store")
        # Equal lengths already cover every array that the index addresses.
        return count, () if checks else dispatch_arrays(program, batch, loop), checks, out
    dst = loop.body[-1].args[0] if loop.op != "reduce" else None
    # A bounded output acquires a new length, independent of its previous value.
    if dst and (dst.name in program.dynamic or dst.name in program.dynamic_params.get(batch.function, ())):
        checks = [size for size in checks if size.args[0] != dst]
    return count, None, checks, dst


def kernel(program, batch, number):
    loop, = map(unfold, batch.loops)
    access, = batch.accesses
    index = loop.args[0]
    fn = program.functions[batch.function]
    parallel = loop.op == "parallel"
    count, direct, checks, dst = dispatch_shape(program, batch)
    call = [f"const int v_{n} = {emit(length, HOST)};" for n, length in hidden_axes(program, [loop]).items()]
    lengths = {}
    if direct is not None:
        fixed = {k: v for k, v in program.arrays.items() if k not in program.dynamic | program.rebound}
        for key in direct:
            if key in batch.versions:
                src, preserve = batch.versions[key]
                lengths[key] = f"vg.length(v_{src})"
                if preserve is None:
                    call.append(f"const int vgLength_{key} = {lengths[key]};")
                    lengths[key] = f"vgLength_{key}"
        extent = range_size(count, direct, fn.params, fixed, lambda n: lengths.get(n, f"vg.length(v_{n})"), loop)
    else:
        extent = emit(count, HOST)
    for size in checks:
        extent = same_size(loop, extent, size, emit(size, HOST))

    # Kernel arguments include globals captured by helpers. Reference identity
    # is checked on the host before converting any arrays into raw slices.
    name = f"kernel{number}"
    args = ["vgN"]
    params = ["int vgN"]
    outputs = []
    for n, t, mode in batch.arrays:
        params.append(f"Slice<{typename(t.element)}> v_{n}")
        args.append(f"vg::slice(v_{n})")
        if "write" in mode and n not in program.count_only:
            outputs.append(f"{{v_{n}.view, AccessMode::{ACCESS[mode]}}}")
    functions, scalars, checked = captures(program, fn, loop)
    for n, t in scalars.items():
        params.append(f"{typename(t)} v_{n}")
        args.append(f"v_{n}")

    body = ["[[maybe_unused]] int vgIteration = -1;"]
    if checked:
        params.append("const Frames& vgFrames")
        args.append("vg")
    for n, helper in functions.items():
        parameters = ", ".join(f"{typename(p.type)} v_{p.name}" for p in helper.params)
        body.append(f"auto fn_{n} = [&]({parameters}) -> {typename(helper.result)} "
                    f"{{ {block(helper.body, KERNEL)} }};")
    i = emit(index, KERNEL)
    if parallel:
        iteration = f"vgIteration = {i};\n" + block(loop.body, KERNEL)
        body.append(f"for (int {i} = 0; {i} < vgN; ++{i}) {{\n{iteration}\n}}")
    else:
        body.append(f"(void)vgN; [[maybe_unused]] int {i} = 0;\n" + collective(program, loop))

    call.append(f"const int vgN = {extent};")
    call.extend(conflict_checks(access, "vgN"))
    call.extend(prepare_versions(batch, "vgN", lengths))
    if len(outputs) > 1:
        call.append(f"checkOutputs({{{', '.join(outputs)}}});")
    if dst is not None:
        dst = emit(dst, HOST)
        call.append(f"vg.range(vgN, {{{dst}.length()}}, {origin(loop)});")
    place = emit(replace(count, op="index"), HOST) if count.op == "range" else "{}"
    call.append(f"vg.diag.current.range = {place};")
    call.append(f"{name}({', '.join(args)});")
    if dst is not None and direct is None:
        call.append(f"if ({dst}.view.length) vg.write(Array<int>{{*{dst}.view.length}}, 0, vgN);")
    call.extend(commit_versions(batch))
    source = f"static void {name}({', '.join(params)}) {{\n" + "\n".join(body) + "\n}"
    return source, "{\n" + "\n".join(call) + "\n}"


def lower_compute(program, overrides):
    if program.target != "cpu-ref":
        raise ValueError("CPU code generation requires a cpu-ref program")
    if overrides:
        raise ValueError("Graphics overrides require Vulkan")
    abi = layouts(program.records)
    structs = records(program, abi)
    host, init, kernels = [structs], [], []
    site_table(program, host, init)
    for n, value in program.values.items():
        host.append(f"{typename(value.type)} v_{n} = {emit(value, HOST)};")
    for n, (kind, size) in program.arrays.items():
        t = typename(kind.element)
        host.append(f"Array<{t}> v_{n}{{}};")
        allocation = f"vg.array<{t}, sizeof({t}), sizeof({t})>({extents(program, n)})"
        if n in program.count_only:
            init.append(f"v_{n}.view.count = {size};")
            allocation = f"v_{n}"
        if n in program.dynamic:
            allocation = f"vg.bounded({allocation})"
        init.append(f"v_{n} = {allocation};")
    init.append(block(program.startup, HOST))
    host.append("void vgInit() {\n" + "\n".join(init) + "\n}")
    for name, fn in program.functions.items():
        if fn.entry:
            lines = []
            for number, batch in enumerate(program.plan):
                if batch.function == name:
                    source, call = kernel(program, batch, number)
                    kernels.append(source)
                    lines.append(call)
            body = "\n".join(lines)
        elif fn.external is not None:
            body = wrapper(name, fn)
        elif fn.stage == "cpu":
            body = block(fn.body, HOST)
        else:
            continue
        host.append(f"{signature(name, fn)} {{\n{body}\n}}")
    host.extend(kernels)
    text = "\n".join(host) + "\n"
    if program.exports:
        text = module_header(program, text, array_uses(program)[1])
    return [], {}, {}, b"", text
