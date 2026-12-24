"""Shared std430 layouts for records, array elements, Mesh data and value arguments."""
from dataclasses import dataclass
import math
from pathlib import Path
import struct

from .ir import Type, I32, F32, MAT4, VEC2, VEC3, VEC4
from .vgtypes import LIMITS, WIDTH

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


def constant(node):
    if node.op == "literal":
        return int(node.name) if node.type == I32 else float(node.name.rstrip("fF"))
    if node.op == "neg":
        return -constant(node.args[0])
    if node.op == "builtin" and node.name in LIMITS:
        return LIMITS[node.name][1](*map(constant, node.args))
    if node.op in ("cast", "construct") and node.type in (I32, F32):
        return (int if node.type == I32 else float)(constant(node.args[0]))
    raise ValueError("Global and mesh initializers require numeric literals")


def pack(node, abi):
    kind = node.type
    try:
        if kind in (I32, F32):
            return struct.pack("<i" if kind == I32 else "<f", constant(node))
        if kind in WIDTH:
            values = [constant(arg) for arg in node.args]
            if len(values) == 1:
                values *= WIDTH[kind]
            return struct.pack("<" + "f" * WIDTH[kind], *values)
        if kind == MAT4 and node.name == "mat4":
            return b"".join(pack(column, abi) for column in node.args)
        if node.op != "construct":
            raise ValueError("Global and mesh initializers require numeric literals")
        layout = abi[kind]
        data = bytearray(layout.size)
        for offset, arg in zip(layout.offsets, node.args, strict=True):
            field = pack(arg, abi)
            data[offset:offset + len(field)] = field
        return bytes(data)
    except (OverflowError, struct.error) as error:
        raise ValueError(f"Invalid {kind} initializer") from error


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
            if init.type != F32 or not math.isfinite(value):
                raise ValueError(f"{name} expects a finite float")
            data.extend(struct.pack("<f", value))
        else:
            data.extend(pack(init, abi))
    if overrides:
        raise ValueError(f"Undeclared variable {next(iter(overrides))}")
    return data, offsets
