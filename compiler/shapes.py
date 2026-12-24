"""Axes stay explicit until every check and version is settled, then become one address."""
from dataclasses import replace
from functools import reduce

from .ir import DEPTH, I32, Op


LANE = Op("builtin_var", I32, name="vgIndex")


def axes(x):
    return x.args if x.op in ("index", "range") else (x,)


def shape(a):
    """The loop count that visits every element of this array once."""
    if a.type.rank == 1:
        return Op("length", I32, (a,))
    return Op("range", I32, tuple(Op("axis", I32, (a,), str(k)) for k in range(a.type.rank)))


def flatten(program, node, params=(), sources={}, queried=()):
    """Kernels receive extents as hidden integers and only compute flat addresses."""
    index = node.args[0]

    def hidden(value):
        for name, known in program.axes.items():
            if known == value:
                break
        else:
            name = program.temporary("vgAxis", None, I32).name
            program.axes[name] = value
        return Op("global", I32, name=name)

    def extent(a, k):
        a = sources.get(a.name, a)
        if a.type == DEPTH or a in queried:
            return Op("axis", I32, (a,), str(k))  # The shader asks the image itself.
        if a not in params and a.name in program.shapes and (None, a.name) not in program.capacities:
            return Op("literal", I32, name=str(program.shapes[a.name][k]))
        return hidden(Op("axis", I32, (a,), str(k)))

    def visit(n):
        if n.op == "axis":
            return extent(*n.args, int(n.name))
        if n.op == "length" and n.args[0].type.image:
            return reduce(lambda x, y: Op("*", I32, (x, y)), (extent(*n.args, k) for k in range(n.args[0].type.rank)))
        if not (n.args or n.body):
            return n
        if n.op == "valid" and program.target != "vulkan":
            n = replace(n, args=n.args[:2])  # Only a GPU dispatch selects a shader.
        args = tuple(map(visit, n.args))
        if n.op in ("load", "store", "reserve", "owned") and n.args[1].op == "index" and not n.args[0].type.image:
            sizes = [extent(n.args[0], k) for k in range(len(axes(n.args[1])))]
            address, *rest = axes(args[1])
            if n.args[1] == index and sizes == counts:
                address = LANE
            else:
                for i, size in zip(rest, sizes[1:]):
                    address = Op("+", I32, (Op("*", I32, (address, size)), i))
            args = (args[0], address, *args[2:])
        return replace(n, args=args, body=tuple(map(visit, n.body)))

    if index.op != "index":
        return visit(node)
    # The body may change an element that sets an axis.
    counts = [hidden(n) if any(x.op == "load" for x in n.walk()) else visit(n) for n in axes(node.args[1])]
    prefix, rest = [], LANE
    for var, size in zip(axes(index)[:0:-1], counts[:0:-1]):
        outer = program.temporary("vgRow", None, I32)
        inner = Op("-", I32, (rest, Op("*", I32, (outer, size))))
        prefix += Op("let", args=(outer, Op("/", I32, (rest, size)))), Op("let", args=(var, inner))
        rest = outer
    prefix.append(Op("let", args=(axes(index)[0], rest)))
    node = visit(node)
    return replace(node, args=(replace(index, body=tuple(prefix)), replace(node.args[1], args=tuple(counts))))


def unfold(loop):
    """A loop over the flat index, which starts by computing the axes."""
    index, *rest = loop.args
    return replace(loop, args=(LANE, *rest), body=(*index.body, *loop.body)) if index.op == "index" else loop
