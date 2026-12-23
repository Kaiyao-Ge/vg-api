"""Compute dispatch decisions shared by source and native code generation."""
from pathlib import Path

from .access import dispatch_arrays
from .native import wrapper
from .codegen import (ACCESS, HOST, KERNEL, block, conflict_checks, emit, helpers, module_header, range_size,
                      prepare_versions, commit_versions,
                      origin, records, signature, site_table, typename)
from .collectives import serial, warps
from .host import array_uses
from .ir import I32
from .layout import layouts


def collective(program, loop):
    """Empty reductions still publish the identity."""
    dst, _, value = loop.body[-1].args
    if loop.name == "warp_sum":
        i, count, *_ = loop.args
        cursor = emit(i, KERNEL)
        return f"""
    const int vgLane = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int vgWarp = vgLane / 32;
    int vgAcc = 0;
    for (unsigned j = vgLane; j < unsigned({emit(count, KERNEL)}); j += {32*warps(program, loop)}) {{
        int {cursor} = vgIteration = int(j);
        {block(loop.body[:-1], KERNEL)}
        vgAcc += {emit(value, KERNEL)};
    }}
    for (int d=16; d; d/=2) vgAcc += __shfl_down_sync(0xffffffff,vgAcc,d);
    if (!(vgLane & 31)) {emit(dst, KERNEL)}[vgWarp] = vgAcc;
"""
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
    checked = any(n.op in ("valid","claim") for stmt in (*loop.body, *(s for f in functions.values() for s in f.body))
                  for n in stmt.walk())
    return functions, {n: t for n, t in scalars.items() if n in captured}, checked


def dispatch_shape(program, batch):
    """Specify host observations once, independently of the instruction emitter."""
    loop, = batch.loops
    _, count, *checks = loop.args
    if loop.op == "parallel" and loop.name != "map":
        return count, dispatch_arrays(program, batch, loop), (), None
    dst = loop.body[-1].args[0] if loop.op != "reduce" else None
    # A bounded output acquires a new length, independent of its previous value.
    if dst and (dst.name in program.dynamic or dst.name in program.dynamic_params.get(batch.function, ())):
        checks = [size for size in checks if size.args[0] != dst]
    if loop.name == "warp_sum" and not checks:
        count = None  # The live count stays on the device.
    return count, None, checks, dst


def kernel(program, batch, number):
    loop, = batch.loops
    access, = batch.accesses
    index = loop.args[0]
    fn = program.functions[batch.function]
    cuda = program.target == "cuda"
    parallel = loop.op == "parallel"
    warp = loop.name == "warp_sum"
    count, direct, checks, dst = dispatch_shape(program, batch)
    call, lengths = [], {}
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
        extent = emit(count, HOST) if count else "0"
        for size in checks:
            extent = f"vg.mapSize({extent}, {emit(size, HOST)}, {origin(loop)})"

    # Kernel arguments include globals captured by helpers. Reference identity
    # is checked on the host before converting any arrays into raw slices.
    name = f"kernel{number}"
    args = ["vgN"]
    params = ["int vgN"]
    outputs = []
    for n, t, mode in batch.arrays:
        params.append(f"Slice<{typename(t.element)}> v_{n}")
        size_only = ", true" if mode == "size" else ""
        args.append(f"vg::slice(vg, v_{n}{size_only})")
        if "write" in mode and n not in program.count_only:
            outputs.append(f"{{v_{n}.view, AccessMode::{ACCESS[mode]}}}")
    functions, scalars, checked = captures(program, fn, loop)
    for n, t in scalars.items():
        params.append(f"{typename(t)} v_{n}")
        args.append(f"v_{n}")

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
    elif warp:
        body.append(collective(program, loop))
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
    arguments = ", ".join(args)
    if cuda:
        prefix = 'extern "C" __global__'
        lanes = str(32*warps(program, loop)) if warp else "vgN" if parallel else "1"
        call.append(f"vg::launch(vg, {number}, {lanes}, {arguments});")
    else:
        prefix = "static"
        call.append(f"{name}({arguments});")
    if dst is not None:
        call.append(f"if ({dst}.view.length) vg.write(Array<int>{{*{dst}.view.length}}, 0, vgN);")
    call.extend(commit_versions(batch))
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
        valid = """__device__ bool vgReport(Slice<int> fault, int kind, int i, int n, int site, int iteration, int ticket) {
    if (atomicCAS(fault.data, 0, kind) == 0) {
        fault[2] = site;
        fault[3] = i;
        fault[4] = n;
        fault[5] = iteration;
        fault[6] = ticket;
        fault[7] = -1;
    }
    return false;
}
__device__ bool vgValid(Slice<int> fault, int i, int n, int site, int iteration, int ticket) {
    return (i >= 0 && i < n) || vgReport(fault, 1, i, n, site, iteration, ticket);
}
__device__ int vgReserve(Slice<int> owner, int i, int lane) {
    return atomicCAS(owner.data+i, 0, lane+1);
}
__device__ bool vgClaim(Slice<int> fault, int old, int i, int site, int lane, int ticket) {
    return !old || old==lane+1 || vgReport(fault, 3, i, old-1, site, lane, ticket);
}
__device__ bool vgOwned(Slice<int> owner, int i, int lane) {
    return atomicAdd(owner.data+i,0)==lane+1;
}"""
        shaders["kernels.cu"] = "\n".join([header.read_text(encoding="utf8"), valid, structs, *kernels])
    text = "\n".join(host) + "\n"
    if program.exports:
        text = module_header(program, text, array_uses(program)[1])
    return [], shaders, {}, b"", text
