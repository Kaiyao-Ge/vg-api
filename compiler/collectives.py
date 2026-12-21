"""Lower reductions and scans to kernels communicating through ordinary arrays."""
from dataclasses import replace

from .ir import BOOL, I32, Op, Type

GROUP_SIZE = 64
GROUP = Op("builtin_var", I32, name="vgGroup")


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
        if count.op == "device_length" or src in params:
            return (loop,)
        size = program.arrays[src][1]
        if loop.op == "scan":
            return scan_passes(loop, size, partial)
        if size <= GROUP_SIZE:
            return (loop,)
        groups = min(GROUP_SIZE, (size + GROUP_SIZE - 1) // GROUP_SIZE)
        store = loop.body[-1]
        dst = store.args[0]
        tmp = partial(dst.type, groups)
        first = replace(store, args=(tmp, GROUP, store.args[-1]))
        load = Op("load", tmp.type.element, (tmp, index))
        final = replace(store, args=(dst, GROUP, load))
        return (replace(loop, body=(*loop.body[:-1], first)),
                replace(loop, args=(index, Op("length", I32, (tmp,))), body=(final,)))

    for name, fn in program.functions.items():
        if fn.entry:
            params = {p.name for p in fn.params}
            body = tuple(stage for loop in fn.body for stage in passes(loop, params))
            program.functions[name] = replace(fn, body=body)
