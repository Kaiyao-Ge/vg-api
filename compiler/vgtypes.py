"""Type rules shared by CPU expressions, vertex functions and fragment bodies."""
from .ir import BOOL, DEPTH, F32, I32, MAT4, VEC2, VEC3, VEC4, VECTORS, Op, Type

IVEC2 = Type("ivec2")
WIDTH = {kind: size for size, kind in VECTORS.items()}
CPU = {"nextFrame": BOOL, "seconds": F32, "deltaTime": F32}  # Functions of the runtime.
FORMATS = {"": "Half", "f32": "Float", "unorm8": "Unorm8", "srgb8": "Srgb8"}  # Names in runtime/frames.hpp.


def surface(kind, form):
    return "Surface::" + ("Depth32" if kind == DEPTH else FORMATS[form])


SAMPLES = {"sample", "tile", "cube"}
REPLACED = {"texture": "sample(img,uv) or img[y,x]", "textureLod": "sample(img,uv,level)",
            "textureSize": "img.length(0) and img.length(1)", "texelFetch": "img[y,x]", "gl_FragCoord": "f.pixel"}


def components(field):
    """Which components a swizzle reads."""
    group = next(g for g in ("xyzw", "rgba", "stpq") if set(field) <= set(g))
    return [group.index(c) for c in field]


def member(base, field, records, fail):
    if base.type in WIDTH:
        size = WIDTH[base.type]
        group = next((g for g in ("xyzw", "rgba", "stpq") if set(field) <= set(g[:size])), None)
        if not group or not 1 <= len(field) <= 4:
            fail(f"Invalid swizzle {field} for {base.type}")
        if base.op == "member" and base.args[0].type in WIDTH:
            base, field = base.args[0], "".join(base.name[group.index(c)] for c in field)  # p.yx.x is p.y
        result = VECTORS.get(len(field), F32)
    elif base.type == MAT4 and field in (*"xyzw", *"0123"):
        result, field = VEC4, str("xyzw0123".index(field) % 4)  # The number tells a column from other members.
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
        return Op("literal", kind, name=str(value).lower())
    values = value if isinstance(value, tuple) else (value,)*len(parts)
    args = tuple(filled(t, records, v) for t, v in zip(parts, values, strict=True))
    return Op("construct", kind, args)


def whole(node):
    """An integer literal, with or without a sign."""
    return node.type == I32 and (node.args[0] if node.op == "neg" else node).op == "literal"


def constructor(kind, args, fail):
    if kind in (I32, F32):
        if len(args) != 1 or args[0].type not in (I32, F32, BOOL):
            fail(f"Invalid {kind} cast")
        return Op("cast", kind, args)
    if kind == MAT4:
        if [a.type for a in args] != [VEC4]*4:
            fail("mat4 expects four columns of vec4")
        return Op("construct", kind, args)
    width = WIDTH | {IVEC2: 2, I32: 1, F32: 1}
    if (not args or any(a.type not in width for a in args)
            or (sum(width[a.type] for a in args) != width[kind]
                and not (len(args) == 1 and width[args[0].type] == 1))):
        fail(f"Invalid constructor for {kind}")
    return Op("construct", kind, args)
