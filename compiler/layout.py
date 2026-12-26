"""Shared std430 layouts for records, array elements, Mesh data and value arguments."""
from ctypes import c_float, c_int32
from dataclasses import dataclass
from math import isfinite
from operator import add, and_, eq, ge, gt, invert, le, lt, mul, ne, neg, not_, or_, sub, truediv, xor
from pathlib import Path
import struct

from .ir import BOOL, F32, I32, MAT4, STRING, VEC2, VEC3, VEC4, Type
from .instructions import instruction
from .vgtypes import IVEC2, WIDTH, components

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
    "&": and_, "|": or_, "^": xor, "~": invert,
    "<<": lambda x, n: c_int32(x*power(n)).value, ">>": lambda x, n: x//power(n),
    "cast": lambda x: x, "construct": lambda x: x}


def rule(node, records):
    """How a constant expression computes this operation, None if it cannot."""
    if node.op == "member":
        kind = node.args[0].type
        fields = records.get(kind.name)
        places = ([list(fields).index(node.name)] if fields else [int(node.name)] if kind == MAT4
                  else components(node.name))
        return lambda parts: tuple(parts[i] for i in places) if places[1:] else parts[places[0]]
    entry = node.op == "builtin" and instruction(node)
    return entry.value if entry else RULES.get(node.op)


def step(kind, rule, *args):
    """One operation at run time: 32 bits for every result, and an error where the language defines none."""
    value = rule(*args)
    if kind == I32:
        return truncated(value)
    if kind == F32 and not isfinite(value := c_float(value).value):
        raise OverflowError("outside the range of float")
    return value


def varying(node, records={}):
    """The parts that keep this from being a constant expression."""
    return (n for n in node.walk()
            if n.op not in ("literal", "select") and not rule(n, records) or n.type in (IVEC2, STRING))


def constant(node, records={}):
    """The value of a constant expression. Vectors, matrices and records are tuples."""
    # An arm that is not chosen may have no value, but it is a constant expression as well.
    for n in varying(node, records):
        raise ValueError("expected a constant expression", n.site)
    return evaluate(node, records)


def evaluate(node, records):
    op, kind, args = node.op, node.type, node.args
    if op == "literal":
        text = node.name.rstrip("fF")
        if kind == BOOL:
            return text == "true"
        return step(kind, RULES["cast"], int(text) if kind == I32 else float(text))
    if op == "select":
        test, yes, no = args
        return evaluate(yes if evaluate(test, records) else no, records)
    values = [evaluate(a, records) for a in args]
    if op == "member":
        return rule(node, records)(*values)
    if op == "builtin" and instruction(node).whole:
        result = rule(node, records)(*values)
        cast = RULES["cast"]
        return tuple(step(F32, cast, x) for x in result) if kind in WIDTH else step(kind, cast, result)
    if kind in WIDTH:
        if op == "construct":
            parts = sum((v if isinstance(v, tuple) else (v,) for v in values), ())
            values = [parts if parts[1:] else parts[0]]
        rows = zip(*(v if isinstance(v, tuple) else (v,)*WIDTH[kind] for v in values))
        return tuple(step(F32, rule(node, records), *row) for row in rows)
    return step(kind, rule(node, records), *values) if kind in (BOOL, I32, F32) else tuple(values)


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
