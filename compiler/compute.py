"""The CPU reference and CUDA share a scalar kernel body and C++ call boundary."""
from pathlib import Path

from .access import direct_accesses
from .native import wrapper
from .codegen import (ACCESS, HOST, KERNEL, block, conflict_checks, emit, helpers, module_header, range_size,
                      origin, records, signature, site_table, typename)
from .collectives import serial
from .host import array_uses
from .ir import I32
from .layout import layouts


def collective(program, loop):
    """Exactly one lane completes a collective, even for an empty input."""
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


def kernel(program, batch, number):
    loop, = batch.loops
    access, = batch.accesses
    index, count, *checks = loop.args
    fn = program.functions[batch.function]
    cuda = program.target == "cuda"
    parallel = loop.op == "parallel"
    stream = not parallel or loop.name == "map"
    if not stream:
        direct = sorted({n.args[0].name for n in direct_accesses(loop)})
        fixed = {k: v for k, v in program.arrays.items() if k not in program.dynamic}
        extent = range_size(count, direct, fn.params, fixed, lambda n: f"vg.length(v_{n})", loop)
    else:
        extent = emit(count, HOST)
        dst = loop.body[-1].args[0] if loop.op != "reduce" else None
        for size in checks:
            # A bounded output acquires the new length, even on its first
            # call when its previous live count was zero.
            if dst is not None and size.args[0] == dst and (
                    dst.name in program.dynamic or dst.name in program.dynamic_params.get(batch.function, ())):
                continue
            extent = f"vg.mapSize({extent}, {emit(size, HOST)}, {origin(loop)})"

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
    functions = helpers(program, *loop.body)
    captured = {n.name for f in functions.values() for s in f.body for n in s.walk() if n.op == "global"}
    captured.update(n.name for stmt in loop.body for n in stmt.walk() if n.op in ("var", "global"))
    scalars = {n: v.type for n, v in program.values.items()}
    scalars.update((p.name, p.type) for p in fn.params if not p.type.array)
    for n, t in scalars.items():
        if n in captured:
            params.append(f"{typename(t)} v_{n}")
            args.append(f"v_{n}")

    checked = any(n.op == "valid" for stmt in (*loop.body, *(s for f in functions.values() for s in f.body))
                  for n in stmt.walk())
    body = ["[[maybe_unused]] int vgIteration = -1;"]
    if checked:
        params.append("int vgTicket" if cuda else "const Frames& vgTicket")
        args.append("vg.ticket()" if cuda else "vg")
    for n, helper in functions.items():
        parameters = ", ".join(f"{typename(p.type)} v_{p.name}" for p in helper.params)
        body.append(f"auto fn_{n} = [&]({parameters}) -> {typename(helper.result)} "
                    f"{{ {block(helper.body, KERNEL)} }};")
    i = emit(index, KERNEL)
    if parallel:
        iteration = f"vgIteration = {i};\n" + block(loop.body, KERNEL)
        if cuda:
            body.append(f"int {i} = int(blockIdx.x * blockDim.x + threadIdx.x);\n"
                        f"if ({i} >= vgN) return;\n{iteration}")
        else:
            body.append(f"for (int {i} = 0; {i} < vgN; ++{i}) {{\n{iteration}\n}}")
    else:
        body.append(f"(void)vgN; [[maybe_unused]] int {i} = 0;\n" + collective(program, loop))

    call = [f"const int vgN = {extent};", *conflict_checks(access, "vgN")]
    if len(outputs) > 1:
        call.append(f"checkOutputs({{{', '.join(outputs)}}});")
    if stream and loop.op != "reduce":
        dst = emit(dst, HOST)
        call.append(f"vg.range(vgN, {{{dst}.length()}}, {origin(loop)});")
    arguments = ", ".join(args)
    if cuda:
        prefix = 'extern "C" __global__'
        lanes = "vgN" if parallel else "1"
        call.append(f"vg::launch(vg, {number}, {lanes}, {arguments});")
    else:
        prefix = "static"
        call.append(f"{name}({arguments});")
    if stream and loop.op != "reduce":
        call.append(f"if ({dst}.view.length) vg.write(Array<int>{{*{dst}.view.length}}, 0, vgN);")
    source = f"{prefix} void {name}({', '.join(params)}) {{\n" + "\n".join(body) + "\n}"
    return source, "{\n" + "\n".join(call) + "\n}"


def lower_compute(program, overrides):
    if overrides:
        raise ValueError("Graphics overrides require Vulkan")
    abi = layouts(program.records)
    structs = records(program, abi, True)
    host, init, kernels = [structs], [], []
    site_table(program, host, init)
    for n, value in program.values.items():
        host.append(f"{typename(value.type)} v_{n} = {emit(value, HOST)};")
    for n, (kind, size) in program.arrays.items():
        t = typename(kind.element)
        host.append(f"Array<{t}> v_{n}{{}};")
        allocation = f"vg.array<{t}, sizeof({t}), sizeof({t})>({size})"
        if n in program.count_only:
            init.append(f"v_{n}.view.count = {size};")
            allocation = f"v_{n}"
        if n in program.dynamic:
            allocation = f"vg.bounded({allocation})"
        init.append(f"v_{n} = {allocation};")
    if program.fault:
        init.append(f"vg.fault = v_{program.fault.name};")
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
    shaders = {}
    if program.target == "cpu-ref":
        host.extend(kernels)
    else:
        header = Path(__file__).resolve().parents[1] / "runtime/slice.hpp"
        program.files.add(header)
        valid = """__device__ bool vgValid(Slice<int> fault, int i, int n, int site, int iteration, int ticket) {
    if (i >= 0 && i < n) return true;
    if (atomicCAS(fault.data, 0, 1) == 0) {
        fault[2] = site;
        fault[3] = i;
        fault[4] = n;
        fault[5] = iteration;
        fault[6] = ticket;
        fault[7] = -1;
    }
    return false;
}"""
        shaders["kernels.cu"] = "\n".join([header.read_text(encoding="utf8"), valid, structs, *kernels])
    text = "\n".join(host) + "\n"
    if program.exports:
        text = module_header(program, text, array_uses(program)[1])
    return [], shaders, {}, b"", text
