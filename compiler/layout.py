"""Shared std430 layouts for records, array elements, Mesh data and value arguments."""
from ctypes import c_float, c_int32
from dataclasses import dataclass
from functools import partial, reduce
from math import atan2, cos, exp, floor, isfinite, log, pi, pow, sin, sqrt, tan
from operator import add, and_, eq, ge, gt, invert, le, lt, mul, ne, neg, not_, or_, sub, truediv, xor
from pathlib import Path
import struct

from .ir import BOOL, F32, I32, MAT4, STRING, VEC2, VEC3, VEC4, Type
from .vgtypes import IVEC2, LIMITS, WIDTH

PUSH_BYTES = 128  # Every device has this many bytes of push constants. runtime/pipelines.hpp uses the same limit.


@dataclass(frozen=True)
class Layout:
    size: int
    alignment: int
    offsets: tuple[int, ...] = ()

    def align(self, offset):
        return offset + (-offset % self.alignment)


def layouts(records):
    result = {I32: Layout(4, 4), F32: Layout(4, 4), VEC2: Layout(8, 8),
              VEC3: Layout(12, 16), VEC4: Layout(16, 16), MAT4: Layout(64, 16)}
    for name, fields in records.items():
        size, alignment, offsets = 0, 1, []
        for kind in fields.values():
            layout = result[kind]
            alignment = max(alignment, layout.alignment)
            offsets.append(layout.align(size))
            size = offsets[-1] + layout.size
        result[Type(name)] = Layout(size + (-size % alignment), alignment, tuple(offsets))
    return result


def truncated(x):
    if not -2**31 <= (n := int(x)) < 2**31:
        raise OverflowError("outside the range of int")
    return n


def power(n):
    if not 0 <= n < 32:
        raise ValueError("shift count outside 0 to 31")
    return 2**n


RULES = {
    "+": add, "-": sub, "*": mul, "/": truediv, "%": lambda x, y: x - y*truncated(x/y), "neg": neg,
    "==": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge, "!": not_,
    "&": and_, "|": or_, "^": xor, "~": invert, "<<": lambda x, n: x*power(n), ">>": lambda x, n: x//power(n),
    "cast": lambda x: x, "construct": lambda x: x,
    "exp": exp, "sqrt": sqrt, "floor": floor, "sin": sin, "cos": cos, "tan": tan, "log": log, "pow": pow,
    "atan": lambda y, x=1.0: atan2(y, x), "radians": lambda x: x*c_float(pi/180).value,
    **{name: rule for name, (_, rule) in LIMITS.items()}}


def step(kind, op, *args):
    """One operation at run time: 32 bits for every result, and an error where the language defines none."""
    if (op == "clamp" and args[1] > args[2] or op == "atan" and args == (0, 0)
            or op == "pow" and (args[0] < 0 or args[0] == 0 >= args[1])):
        raise ValueError(f"outside the domain of {op}")
    value = RULES[op](*args)
    if kind == I32:
        return c_int32(value).value if op in ("abs", "<<") else truncated(value)
    if kind == F32 and not isfinite(value := c_float(value).value):
        raise OverflowError("outside the range of float")
    return value


def constant(node):
    """The value of a constant expression. Vectors, matrices and records are tuples."""
    # An arm that is not chosen may have no value, but it is a constant expression as well.
    if any((n.name if n.op == "builtin" else n.op) not in (*RULES, "literal", "select", "mat4")
           or n.type in (IVEC2, STRING) for n in node.walk()):
        raise ValueError("expected a constant expression")
    return evaluate(node)


def evaluate(node):
    op, kind, args = node.name if node.op == "builtin" else node.op, node.type, node.args
    if op == "literal":
        text = node.name.rstrip("fF")
        return node.name == "true" if kind == BOOL else step(kind, "cast", int(text) if kind == I32 else float(text))
    if op == "select":
        test, yes, no = args
        return evaluate(yes if evaluate(test) else no)
    values = [evaluate(a) for a in args]
    if op == "*" and args[0].type == MAT4:
        columns = [[step(F32, "*", x, scale) for x in column] for column, scale in zip(*values)]
        return tuple(reduce(partial(step, F32, "+"), row) for row in zip(*columns))
    if kind in WIDTH:
        if op == "construct":
            lanes = sum((v if isinstance(v, tuple) else (v,) for v in values), ())
            values = [lanes if lanes[1:] else lanes[0]]
        rows = zip(*(v if isinstance(v, tuple) else (v,)*WIDTH[kind] for v in values))
        return tuple(step(F32, op, *row) for row in rows)
    return step(kind, op, *values) if kind in (BOOL, I32, F32) else tuple(values)


def pack(node, abi):
    kind = node.type
    if node.op == "select":
        test, yes, no = node.args
        return pack(yes if constant(test) else no, abi)
    if kind in (I32, F32):
        return struct.pack("<i" if kind == I32 else "<f", constant(node))
    if kind in WIDTH:
        return struct.pack(f"<{WIDTH[kind]}f", *constant(node))
    if kind == MAT4:
        return b"".join(pack(column, abi) for column in node.args)
    layout = abi[kind]
    data = bytearray(layout.size)
    for offset, arg in zip(layout.offsets, node.args, strict=True):
        field = pack(arg, abi)
        data[offset:offset + len(field)] = field
    return bytes(data)


@dataclass
class PackedMesh:
    vertex: str
    stride: int
    data: bytes | Path


def mesh_data(mesh, abi):
    data = Path(mesh.path) if mesh.path else b"".join(pack(row, abi) for row in mesh.vertices)
    return PackedMesh(str(mesh.vertex), abi[mesh.vertex].size, data)


def globals_data(program, abi, overrides):
    data = bytearray()
    offsets = {}
    overrides = dict(overrides or {})
    for name, init in program.values.items():
        layout = abi[init.type]
        data.extend(bytes(layout.align(len(data)) - len(data)))
        offsets[name] = (len(data), layout.size)
        if name in overrides:
            value = overrides.pop(name)
            if init.type != F32 or not isfinite(value):
                raise ValueError(f"{name} expects a finite float")
            data.extend(struct.pack("<f", value))
        else:
            data.extend(pack(init, abi))
    if overrides:
        raise ValueError(f"Undeclared variable {next(iter(overrides))}")
    return data, offsets
