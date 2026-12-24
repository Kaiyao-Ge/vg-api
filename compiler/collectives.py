"""Lower reductions and scans to kernels communicating through ordinary arrays."""
from dataclasses import replace

from .ir import BOOL, I32, Op, Type
from .streams import substitute

GROUP_SIZE = 128
TILE = 16, 8  # Width and height of a group in a loop over pixels. Images are stored in blocks.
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


def carry_passes(index, lower, upper):
    """Scan the complete blocks' last elements into upper, then add them to the next blocks."""
    kind = lower.type.element

    def integer(n):
        return Op("literal", I32, name=str(n))

    width = integer(GROUP_SIZE)
    end = Op("+", I32, (Op("*", I32, (index, width)), integer(GROUP_SIZE - 1)))
    total = Op("load", kind, (lower, end))
    carry = Op("scan", name="sum", args=(index, Op("length", I32, (upper,))),
               body=(Op("store", args=(upper, index, total)),))

    previous = Op("-", I32, (Op("/", I32, (index, width)), integer(1)))
    value = Op("+", kind, (Op("load", kind, (lower, index)), Op("load", kind, (upper, previous))))
    store = Op("store", args=(lower, index, value))
    guard = Op("if", args=(Op(">=", BOOL, (index, width)),), body=(store,))
    return carry, Op("parallel", name="offsets", args=(index, Op("length", I32, (lower,))), body=(guard,))


def scan_passes(loop, size, partial):
    """Scan each block, then nest the carry passes until one block remains."""
    if size <= GROUP_SIZE:
        return (loop,)
    dst = loop.body[-1].args[0]
    # The last block has no successor, so its sum never needs to be read.
    count = (size - 1) // GROUP_SIZE
    carry, add = carry_passes(loop.args[0], dst, partial(dst.type, count))
    return (loop, *scan_passes(carry, count, partial), add)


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

    def passes(loop, params):
        if loop.op not in ("reduce", "scan"):
            return (loop,)
        if reference and loop.name == "sum" and loop.body[-1].args[-1].type == I32:
            return (reference(loop),)
        index, count, *_ = loop.args
        src = count.args[0].name
        dynamic = count.op != "length" or src in params or src in program.rebound
        dst, _, value = loop.body[-1].args
        if loop.op == "scan":
            if not dynamic:
                return scan_passes(loop, program.arrays[src][1], partial)
            # The host repeats both passes over as many levels as the length needs.
            lower, upper = (program.temporary(name, None, dst.type) for name in ("vgLower", "vgUpper"))
            program.levels.update({lower.name: dst, upper.name: dst})
            return (loop, *carry_passes(index, lower, upper))
        # Only the Vulkan reduction writes one partial per workgroup.
        store = Op("store", args=(dst, GROUP, value))
        loop = replace(loop, body=(*loop.body[:-1], store))
        if dynamic:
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
            body = tuple(stage for loop in fn.body for stage in passes(loop, params))
            program.functions[name] = replace(fn, body=body)
