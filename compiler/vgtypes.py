"""Type rules shared by CPU expressions, vertex functions and fragment bodies."""
from .ir import BOOL, DEPTH, F32, I32, MAT4, VEC2, VEC3, VEC4, VECTORS, Op, Type

IVEC2 = Type("ivec2")
WIDTH = {kind: size for size, kind in VECTORS.items()}
CPU = {
    "rotateY": (VEC3, VEC3, F32),
    "nextFrame": (BOOL,), "seconds": (F32,), "deltaTime": (F32,),
}
SIGNATURES = CPU | {
    "mat4": (MAT4, VEC4, VEC4, VEC4, VEC4), "transpose": (MAT4, MAT4),
    "cross": (VEC3, VEC3, VEC3), "radians": (F32, F32),
    "inverse": (MAT4, MAT4), "mod": (F32, F32, F32), "step": (F32, F32, F32),
}
FORMATS = {"": "Half", "f32": "Float", "unorm8": "Unorm8", "srgb8": "Srgb8"}  # Names in runtime/frames.hpp.


def surface(kind, form):
    return "Surface::" + ("Depth32" if kind == DEPTH else FORMATS[form])


SAMPLES = {"sample", "tile", "cube"}
REPLACED = {"texture": "sample(img,uv) or img[y,x]", "textureLod": "sample(img,uv,level)",
            "textureSize": "img.length(0) and img.length(1)", "texelFetch": "img[y,x]", "gl_FragCoord": "f.pixel"}
# Functions that integers have too, with the number of arguments.
LIMITS = {"abs": (1, abs), "min": (2, min), "max": (2, max),
          "clamp": (3, lambda x, low, high: min(max(x, low), high))}


def member(base, field, records, fail):
    if base.type in WIDTH:
        size = WIDTH[base.type]
        group = next((g for g in ("xyzw", "rgba", "stpq") if set(field) <= set(g[:size])), None)
        if not group or not 1 <= len(field) <= 4:
            fail(f"Invalid swizzle {field} for {base.type}")
        if base.op == "member" and base.args[0].type in WIDTH:
            base, field = base.args[0], "".join(base.name[group.index(c)] for c in field)  # p.yx.x is p.y
        result = VECTORS.get(len(field), F32)
    else:
        result = records.get(base.type.name, {}).get(field)
        if base.type.array or result is None:
            hint = ", only the fragment loop knows it. Pass f.pixel as an argument" if field == "pixel" else ""
            fail(f"Unknown field {field} on {base.type}{hint}")
    return Op("member", result, (base,), field)


def filled(kind, records, value=0):
    """A value as layout.constant returns it, written with literals. A single number fills every part."""
    parts = (VEC4,)*4 if kind == MAT4 else tuple(records.get(kind.name, {}).values()) or (F32,)*WIDTH.get(kind, 0)
    if not parts:
        return Op("literal", kind, name=str(value))
    values = value if isinstance(value, tuple) else (value,)*len(parts)
    args = tuple(filled(t, records, v) for t, v in zip(parts, values, strict=True))
    return Op("builtin", kind, args, "mat4") if kind == MAT4 else Op("construct", kind, args)


def whole(node):
    """An integer literal, with or without a sign."""
    return node.type == I32 and (node.args[0] if node.op == "neg" else node).op == "literal"


def constructor(kind, args, fail):
    if kind in (I32, F32):
        if len(args) != 1 or args[0].type not in (I32, F32, BOOL):
            fail(f"Invalid {kind} cast")
        return Op("cast", kind, args)
    width = WIDTH | {IVEC2: 2, I32: 1, F32: 1}
    if (not args or any(a.type not in width for a in args)
            or (sum(width[a.type] for a in args) != width[kind]
                and not (len(args) == 1 and width[args[0].type] == 1))):
        fail(f"Invalid constructor for {kind}")
    return Op("construct", kind, args)


def builtin(name, args, fail):
    types = tuple(a.type for a in args)
    if name in SIGNATURES and types == SIGNATURES[name][1:]:
        return SIGNATURES[name][0]
    if name in SIGNATURES:
        fail(f"{name} expects " + ", ".join(map(str, SIGNATURES[name][1:])))
    first = types[0] if types else None
    if name in LIMITS and types == (I32,)*LIMITS[name][0]:
        return I32
    if first in WIDTH:
        if name == "dot" and types == (first, first):
            return F32
        if name in ("normalize", "length") and len(types) == 1:
            return F32 if name == "length" else first
        if name == "reflect" and types == (first, first):
            return first
    if first == F32 or first in WIDTH:
        if name in ("sin", "cos", "fract", "floor", "exp", "abs", "sqrt", "tan", "atan", "log") and len(types) == 1:
            return first
        if name == "mix" and types in ((first, first, first), (first, first, F32)):
            return first
        if name == "clamp" and types in ((first, first, first), (first, F32, F32)):
            return first
        if name in ("pow", "atan") and types == (first, first):
            return first
        if name in ("min", "max") and types in ((first, first), (first, F32)):
            return first
        if name == "smoothstep" and types == (first, first, first):
            return first
    fail(f"Unknown function or invalid arguments for {name}")
