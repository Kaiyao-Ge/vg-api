"""Lower reductions and scans to kernels communicating through ordinary arrays."""
from dataclasses import replace

from .ir import BOOL, I32, Op, Type
from .streams import substitute

GROUP_SIZE = 128
GROUP = Op("builtin_var", I32, name="vgGroup")


def serial(program, loop):
    """Substitute the fused projection into the sequential VG sum or scan."""
    index, count, *_ = loop.args
    dst, _, expr = loop.body[-1].args
    src, out, region = program.sequential[loop.op]
    iteration = next(s for s in region.body if s.op == "for")
    cursor = iteration.args[0].args[0]
    before = tuple(substitute(s, {index: cursor}) for s in loop.body[:-1])
    bindings = {out: dst, Op("length", I32, (src,)): count,
                Op("load", I32, (src, cursor)): substitute(expr, {index: cursor})}
    # A serial reduction has one physical lane but visits N logical items.
    position = Op("assign", args=(Op("builtin_var", I32, name="vgIteration"), cursor))
    iteration = replace(iteration, body=(position, *before, *iteration.body))
    body = tuple(substitute(iteration if s.op == "for" else s, bindings) for s in region.body)
    return Op("parallel", args=loop.args, body=body, name="serial", site=loop.site)


def scan_passes(loop, size, partial):
    """Scan each block, scan the complete blocks' last elements, then add carries."""
    if size <= GROUP_SIZE:
        return (loop,)
    index = loop.args[0]
    dst = loop.body[-1].args[0]
    kind = dst.type.element
    # The last block has no successor, so its sum never needs to be read.
    count = (size - 1) // GROUP_SIZE
    offsets = partial(dst.type, count)

    def integer(n):
        return Op("literal", I32, name=str(n))

    width = integer(GROUP_SIZE)
    end = Op("+", I32, (Op("*", I32, (index, width)), integer(GROUP_SIZE - 1)))
    total = Op("load", kind, (dst, end))
    offset_scan = Op("scan", name="sum", args=(index, integer(count)),
                     body=(Op("store", args=(offsets, index, total)),))

    previous = Op("-", I32, (Op("/", I32, (index, width)), integer(1)))
    carry = Op("load", kind, (offsets, previous))
    value = Op("+", kind, (Op("load", kind, (dst, index)), carry))
    store = Op("store", args=(dst, index, value))
    guard = Op("if", args=(Op(">=", BOOL, (index, width)),), body=(store,))
    add = Op("parallel", name="offsets", args=(index, Op("length", I32, (dst,))), body=(guard,))
    return (replace(loop, name="blocks"), *scan_passes(offset_scan, count, partial), add)


def split_cuda_sums(program):
    """One partial per warp, then one warp. One stream orders scratch reuse."""
    scratch = None
    for name, fn in program.functions.items():
        if not fn.entry:
            continue
        body = []
        for loop in fn.body:
            if loop.op != "reduce" or loop.name != "sum" or loop.body[-1].args[-1].type != I32:
                body.append(loop)
                continue
            index, count, *_ = loop.args
            store = loop.body[-1]
            dst, _, expr = store.args
            loop = replace(loop, name="warp_sum")
            src = count.args[0]
            if src in fn.params or program.arrays[src.name][1] > 128:
                if scratch is None:
                    scratch = program.temporary("vgSums", 1024)
                first = replace(store, args=(scratch, Op("builtin_var", I32, name="vgWarp"), expr))
                body.append(replace(loop, body=(*loop.body[:-1], first)))
                final = replace(store, args=(dst, store.args[1], Op("load", I32, (scratch, index))))
                loop = replace(loop, args=(index, Op("length", I32, (scratch,))), body=(final,))
            body.append(loop)
        program.functions[name] = replace(fn, body=tuple(body))


def warps(program, loop):
    dst, at, _ = loop.body[-1].args
    return program.arrays[dst.name][1] if at.name == "vgWarp" else 1


def split_collectives(program, reference=None):
    """Reuse partial arrays by type and extent. The scheduler tracks each use."""
    partials = {}
    reserved = set(program.arrays) | set(program.values)
    reserved.update(p.name for fn in program.functions.values() for p in fn.params)

    def partial(kind, size):
        key = kind, size
        if key not in partials:
            name = f"vgPartial{len(partials)}"
            while name in reserved:
                name += "_"
            partials[key] = Op("var", kind, name=name)
            program.arrays[name] = key
        return partials[key]

    def passes(loop, params, domains):
        if loop.op not in ("reduce", "scan"):
            return (loop,)
        if reference and loop.name == "sum" and loop.body[-1].args[-1].type == I32:
            return (reference(loop),)
        index, count, *_ = loop.args
        src = count.args[0].name
        dynamic = count.op == "device_length" or src in params
        if loop.op == "scan":
            return (loop,) if dynamic else scan_passes(loop, program.arrays[src][1], partial)
        # Only the Vulkan reduction writes one partial per workgroup.
        dst, _, value = loop.body[-1].args
        store = Op("store", args=(dst, GROUP, value))
        loop = replace(loop, body=(*loop.body[:-1], store))
        if dynamic:
            if loop.name != "sum" or value.type != I32 or domains.get(src, src) not in params:
                return (loop,)
            # This binding can target the scalar directly for a single group.
            tmp = replace(partial(dst.type, GROUP_SIZE), op="partials", args=(dst,))
        else:
            size = program.arrays[src][1]
            if size <= GROUP_SIZE:
                return (loop,)
            groups = min(GROUP_SIZE, (size + GROUP_SIZE - 1) // GROUP_SIZE)
            tmp = partial(dst.type, groups)
        first = replace(store, args=(tmp, GROUP, value))
        load = Op("load", tmp.type.element, (tmp, index))
        final = replace(store, args=(dst, GROUP, load))
        return (replace(loop, body=(*loop.body[:-1], first)),
                replace(loop, args=(index, Op("length", I32, (tmp,))), body=(final,)))

    for name, fn in program.functions.items():
        if fn.entry:
            params = {p.name for p in fn.params}
            domains = program.domains.get(name, {})
            body = tuple(stage for loop in fn.body for stage in passes(loop, params, domains))
            program.functions[name] = replace(fn, body=body)
