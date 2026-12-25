"""What lib/math.vg declares with "extern gpu": one instruction for each of these functions."""
from ctypes import c_float, c_int32
from dataclasses import dataclass
import math

from .ir import F32, I32, MAT4, VECTORS


@dataclass(frozen=True)
class Instruction:
    spirv: int | str  # Its number in GLSL.std.450 or the name of an instruction of SPIR-V.
    cpu: object = None  # A function that LLVM knows, or how aot.Code builds the value. Fragments alone have the others.
    cpp: str = ""
    value: object = None  # For constant expressions.
    whole: bool = False  # Does the CPU need whole vectors? Otherwise it takes one component at a time.


def smaller(relation):
    return lambda code, x, y: code.b.select(code.b.fcmp_ordered(relation, y, x), y, x)


def magnitude(code, x):
    return code.b.select(code.b.icmp_signed("<", x, x.type(0)), code.b.neg(x), x)


def smoothstep(code, low, high, x):
    b, real = code.b, x.type
    t = b.fdiv(b.fsub(x, low), b.fsub(high, low))
    t = smaller("<")(code, smaller(">")(code, t, real(0)), real(1))
    return b.fmul(b.fmul(t, t), b.fsub(real(3), b.fmul(real(2), t)))


def reflect(code, v, n):
    twice = code.b.fmul(v.type.element(2), code.dot(n, v))
    return code.lanes(v.type, lambda x, y: code.b.fsub(x, code.b.fmul(twice, y)), [v, n])


def angle(y, x):
    if (y, x) == (0, 0):
        raise ValueError("outside the domain of atan")
    return math.atan2(y, x)


def power(x, y):
    if x < 0 or x == 0 >= y:
        raise ValueError("outside the domain of pow")
    return math.pow(x, y)


def dot(a, b):
    total, *rest = (c_float(x*y).value for x, y in zip(a, b))
    for x in rest:
        total = c_float(total + x).value
    return total


def turn(m, v):
    return tuple(dot(row, v) for row in zip(*m))


# By name and the types of the arguments. A vector stands for its components.
INSTRUCTIONS = {
    ("sin", F32): Instruction(13, "llvm.sin.f32", "sin", math.sin),
    ("cos", F32): Instruction(14, "llvm.cos.f32", "cos", math.cos),
    ("tan", F32): Instruction(15, "tanf", "tanf", math.tan),
    ("atan", F32): Instruction(18, "atanf", "atanf", math.atan),
    ("atan", F32, F32): Instruction(25, "atan2f", "atan2f", angle),
    ("exp", F32): Instruction(27, "llvm.exp.f32", "expf", math.exp),
    ("log", F32): Instruction(28, "llvm.log.f32", "logf", math.log),
    ("log2", F32): Instruction(30, "llvm.log2.f32", "log2f", math.log2),
    ("pow", F32, F32): Instruction(26, "llvm.pow.f32", "powf", power),
    ("sqrt", F32): Instruction(31, "llvm.sqrt.f32", "sqrtf", math.sqrt),
    ("floor", F32): Instruction(8, "llvm.floor.f32", "floorf", math.floor),
    ("abs", F32): Instruction(4, "llvm.fabs.f32", "fabsf", abs),
    ("min", F32, F32): Instruction(37, smaller("<"), "std::min<float>", min),
    ("max", F32, F32): Instruction(40, smaller(">"), "std::max<float>", max),
    ("smoothstep", F32, F32, F32): Instruction(49, smoothstep, "smoothstep"),
    ("dot", F32, F32): Instruction("Dot", lambda code, x, y: code.dot(x, y), "dot", dot, whole=True),
    ("reflect", F32, F32): Instruction(71, reflect, whole=True),  # About 8 % faster than the formula on Radeon.
    ("operator*", MAT4, F32): Instruction("MatrixTimesVector", lambda code, m, v: code.turn(m, v),
                                           value=turn, whole=True),
    ("dFdx", F32): Instruction("DPdx"),
    ("dFdy", F32): Instruction("DPdy"),
    ("abs", I32): Instruction(5, magnitude, "std::abs", lambda x: c_int32(abs(x)).value),
    ("min", I32, I32): Instruction(39, "llvm.smin.i32", "std::min<int>", min),
    ("max", I32, I32): Instruction(42, "llvm.smax.i32", "std::max<int>", max),
    ("transpose", MAT4): Instruction("Transpose", lambda code, m: code.transpose(m), "transpose", whole=True),
    ("inverse", MAT4): Instruction(34, lambda code, m: code.inverse(m), "inverse", whole=True),
}


def instruction(node):
    """The entry of a call or a declaration, None for the functions of the runtime."""
    return INSTRUCTIONS.get((node.name, *(F32 if a.type in VECTORS.values() else a.type for a in node.args)))
