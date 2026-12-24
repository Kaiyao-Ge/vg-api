"""Axes stay explicit until every check and version is settled, then become one address."""
from dataclasses import replace

from .ir import I32, Op


def axes(x):
    return x.args if x.op in ("index", "range") else (x,)


def shape(a):
    """The loop count that visits every element of this array once."""
    if a.type.rank == 1:
        return Op("length", I32, (a,))
    return Op("range", I32, tuple(Op("axis", I32, (a,), str(k)) for k in range(a.type.rank)))


def flatten(program, node, params=(), sources={}):
    """Kernels receive extents as hidden integers and only compute flat addresses."""
    lane = Op("builtin_var", I32, name="vgIndex")
    index = node.args[0]

    def extent(a, k):
        a = sources.get(a.name, a)
        if a not in params and a.name in program.shapes and a.name not in program.rebound:
            return Op("literal", I32, name=str(program.shapes[a.name][k]))
        length = Op("axis", I32, (a,), str(k))
        for name, known in program.axes.items():
            if known == length:
                break
        else:
            name = program.temporary("vgAxis", None, I32).name
            program.axes[name] = length
        return Op("global", I32, name=name)

    def visit(n):
        if n.op == "axis":
            return extent(*n.args, int(n.name))
        if not (n.args or n.body):
            return n
        if n.op == "valid" and program.target != "vulkan":
            n = replace(n, args=n.args[:2])  # Only a GPU dispatch selects a shader.
        args = tuple(map(visit, n.args))
        if n.op in ("load", "store", "reserve", "owned") and n.args[1].op == "index":
            sizes = [extent(n.args[0], k) for k in range(len(axes(n.args[1])))]
            address, *rest = axes(args[1])
            if n.args[1] == index and sizes == counts:
                address = lane
            else:
                for i, size in zip(rest, sizes[1:]):
                    address = Op("+", I32, (Op("*", I32, (address, size)), i))
            args = (args[0], address, *args[2:])
        return replace(n, args=args, body=tuple(map(visit, n.body)))

    if index.op != "index":
        return visit(node)
    counts = [visit(n) for n in axes(node.args[1])]
    prefix, rest = [], lane
    for var, size in zip(axes(index)[:0:-1], counts[:0:-1]):
        outer = program.temporary("vgRow", None, I32)
        inner = Op("-", I32, (rest, Op("*", I32, (outer, size))))
        prefix += Op("let", args=(outer, Op("/", I32, (rest, size)))), Op("let", args=(var, inner))
        rest = outer
    prefix.append(Op("let", args=(axes(index)[0], rest)))
    node = visit(node)
    return replace(node, args=(lane, node.args[1]), body=(*prefix, *node.body))
