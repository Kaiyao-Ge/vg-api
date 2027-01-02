"""Small executable model of the scalar/array part of docs/spec.zh-CN.md.

Only for finite, well-typed test programs. Deliberately independent of the
compiler, generated code and the VG prelude. No fusion, storage plan or GPU.
"""
from dataclasses import dataclass
from contextlib import suppress
from copy import deepcopy
from functools import partial, reduce
from itertools import combinations, product
import math
import operator
import re
import struct


class Fault(Exception):
    """A required language diagnostic, distinct from an unsupported test."""


class Parser:
    # A direct syntax tree. Keep calls and entire streams until evaluation.
    precedence = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
                  "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}

    def __init__(self, source):
        self.records, self.functions, self.kinds = {"mat3": [("vec3", c) for c in "xyz"]}, {}, {}
        self.least = 1
        self.hosted = set()
        pattern = (r'"[^"\n]*"|' r"//[^\n]*|/\*[\s\S]*?\*/|[a-zA-Z_]\w*|"
                   r"(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?[fF]?|\+\+|--|&&|\|\||<<|>>|[-+*/%<>=!]=|\S")
        self.tokens = [w for w in re.findall(pattern, source) if not w.startswith(("//", "/*"))][::-1]

    def peek(self):
        return self.tokens[-1] if self.tokens else ""

    def take(self, expected=None):
        if not self.tokens or expected and self.peek() != expected:
            raise SyntaxError(f"expected {expected}, found {self.peek()!r}")
        return self.tokens.pop()

    def eat(self, word):
        if self.peek() != word:
            return False
        self.take()
        return True

    def several(self, item):
        items = [item()]
        while self.eat(","):
            items.append(item())
        return items

    def kind(self):
        t = self.take()
        if t == "Array":
            self.take("<")
            t = self.kind()
            rank = int(self.take()) if self.eat(",") else 1
            self.take(">")
            t += "[" + ","*(rank-1) + "]"
        elif t in ("Image", "Images"):
            axes = "[,]" if t == "Image" else "[,,]"
            self.take("<")
            t = self.kind() + ":" + (self.take() if self.eat(",") else "half") + axes
            self.take(">")
        elif t == "Depth":
            t = "float:depth[,]"
        elif t == "Mesh":
            self.take("<")
            t = "Mesh " + self.kind()
            self.take(">")
        elif t not in ("int", "float", "bool", "void", "vec2", "vec3", "vec4", "mat4", "string", "auto") and t not in self.records:
            raise NotImplementedError(t)
        return t

    def program(self):
        globals_ = []
        while self.tokens:
            if self.eat("struct"):
                name = self.take()
                self.take("{")
                fields = []
                while not self.eat("}"):
                    fields.append((self.kind(), self.take()))
                    self.take(";")
                self.take(";")
                self.records[name] = fields
                continue
            self.eat("const")  # A named constant is treated like a global that nothing writes.
            if self.peek() not in ("gpu", "cpu"):
                globals_.append(self.statement())
                continue
            self.least = int(self.take() == "cpu")  # The minimum length: a temporary of a GPU function can be empty.
            result, name = self.kind(), self.take()
            if self.least:
                self.hosted.add(name)
            if name == "operator":
                name += self.take()
            self.take("(")
            params = []
            while self.peek() != ")":
                params.append((self.kind(), self.eat("&"), self.take()))
                self.kinds[params[-1][2]] = params[-1][0]
                if not self.eat(","):
                    break
            self.take(")")
            self.result = result
            self.functions.setdefault(name, []).append((params, result, []))
            self.functions[name][-1][2].extend(self.block())
        return globals_, self.functions

    def expr(self, priority=0, expected=None):
        w = self.take()
        if w == "{" and expected and expected.endswith("[]"):
            items = []
            while self.peek() != "}":
                items.append(self.expr(expected=expected[:-2]))
                if not self.eat(","):
                    break
            self.take("}")
            return "list", expected[:-2], items
        if w == "{" and expected in self.records:
            self.tokens.append(w)
            w = expected
        if w == "(":
            node = self.expr()
            self.take(")")
        elif w == "-":
            node = ("neg", self.expr(11))
        elif w in ("!", "~"):
            node = (w, self.expr(11))
        elif w[0].isdigit() or w.startswith("."):
            node = ("lit", int(w) if w.isdigit() else float(w.rstrip("fF")))
        elif w in ("true", "false"):
            node = ("lit", w == "true")
        elif w.startswith('"'):
            node = ("lit", w[1:-1].encode())
        elif w == "&":
            node = ("borrow", self.expr(11))
        elif w in self.records or self.eat("("):
            if w in self.records:
                self.take("{")
            end = "}" if w in self.records else ")"
            choices = [self.records[w]] if w in self.records else [f[0] for f in self.functions.get(w, ())]
            args = []
            while self.peek() != end:
                kinds = [c[len(args)][0] for c in choices if len(args) < len(c)]
                args.append(self.expr(expected=next((k for k in kinds if k.endswith("]") or k in self.records), None)))
                if not self.eat(","):
                    break
            self.take(end)
            node = ("call", w, args)
        else:
            node = ("var", w)
        while self.peek() in ("[", "."):
            if self.eat("["):
                node = ("item", node, self.several(self.expr))
                self.take("]")
            else:
                self.take(".")
                field = self.take()
                if field == "length" and self.eat("("):
                    axis = None if self.peek() == ")" else int(self.take())
                    self.take(")")
                    node = ("len", node, axis)
                elif field in ("level", "levels") and self.eat("("):
                    node = (field, node, *([self.expr()] if field == "level" else []))
                    self.take(")")
                else:
                    node = ("field", node, field)
        while self.precedence.get(self.peek(), -1) >= priority:
            op = self.take()
            node = (op, node, self.expr(self.precedence[op]+1))
        if priority == 0 and self.eat("?"):
            yes = self.expr()
            self.take(":")
            node = ("select", node, yes, self.expr())
        return node

    def block(self):
        if not self.eat("{"):
            return [self.statement()]
        body = []
        while not self.eat("}"):
            body.append(self.statement())
        return body

    def target_kind(self, target):
        """Type for a braced initializer assigned to a field or array element."""
        if target[0] == "var":
            return self.kinds.get(target[1])
        if target[0] == "field":
            fields = self.records.get(self.target_kind(target[1]), ())
            return next((kind for kind, field in fields if field == target[2]), None)
        if target[0] == "item":
            kind = self.target_kind(target[1])
            if kind and kind.endswith("]"):
                base, _, axes = kind.partition("[")
                left = len(axes) - len(target[2])
                return base + ("[" + ","*(left-1) + "]" if left else "")

    def update(self):
        if self.peek() in ("++", "--"):
            op = self.take()[0]
            return "write", self.expr(), op, ("lit", 1)
        target = self.expr()
        if self.peek() == ";":
            return "do", target
        op = self.take()
        if op not in ("=", "+=", "-=", "*=", "/=", "%="):
            raise SyntaxError(op)
        return "write", target, op[:-1], self.expr(expected=self.target_kind(target))

    def statement(self):
        if self.peek() in ("while", "if"):
            op = self.take()
            self.take("(")
            test = self.expr()
            self.take(")")
            body = self.block()
            return op, test, body, self.block() if op == "if" and self.eat("else") else []
        parallel = self.eat("parallel")
        if self.eat("for"):
            self.take("(")
            if parallel and self.eat("auto"):
                name = self.take()
                self.take(":")
                source = self.expr()
                self.take(")")
                return "vertices", name, source, self.block()
            if parallel:
                names = self.several(lambda: self.take("int") and self.take())
                for part in (":", "range", "("):
                    self.take(part)
                counts = self.several(self.expr)
                self.take(")")
                self.take(")")
                return "parallel", names, counts, self.block()
            init, test = self.statement(), self.expr()
            self.take(";")
            step = self.update()
            self.take(")")
            return "for", init, test, step, self.block()
        if self.peek() in ("int", "float", "bool", "string", "Array", "Image", "Images", "Depth", "Mesh", "vec2", "vec3",
                           "vec4", "mat4") or self.peek() in self.records:
            kind, name = self.kind(), self.take()
            self.kinds[name] = kind
            if self.eat("="):
                value = self.expr(expected=kind)
            elif kind.endswith("]"):
                sizes = None
                if self.eat("("):
                    sizes = self.several(self.expr)
                    self.take(")")
                value = ("new", kind, sizes, self.least)
            else:
                value = ("zero", kind)
            node = ("let", kind, name, value)
        elif self.peek() in ("break", "continue"):
            node = (self.take(),)
        elif self.eat("return"):
            node = ("return", self.expr(expected=self.result) if self.peek() != ";" else ("known", None))
        else:
            node = self.update()
        self.take(";")
        return node


def number(x):
    if isinstance(x, bytes):
        return x
    if isinstance(x, float):
        x, = struct.unpack("f", struct.pack("f", x))
        if not math.isfinite(x):
            raise ArithmeticError("outside finite f32 domain")
    elif not -2**31 <= x < 2**31:
        raise ArithmeticError("outside i32 domain")
    return x


class Record(dict):
    def __init__(self, kind, fields):
        super().__init__(fields)
        self.kind = kind


def plain(kind):
    """Returns the type without the storage format of an image."""
    base, bracket, axes = kind.partition("[")
    return base.partition(":")[0] + bracket + axes


def kind_of(x):
    """Returns the type of a value as a parameter spells it, or an empty string for a stream or value with an error."""
    if isinstance(x, tuple):
        return "mat4" if isinstance(x[0], tuple) else f"vec{len(x)}"
    if isinstance(x, (Failed, Fault)):
        return ""
    if isinstance(x, Array):
        return plain(x.kind) + "[" + ","*(len(x.shape)-1) + "]"
    if isinstance(x, Mesh):
        return "Mesh " + x.vertices.kind
    return x.kind if isinstance(x, Record) else {bytes: "string", str: "function"}.get(type(x), type(x).__name__)


def spread(function, args):
    """Returns the vector size if the call applies a function of floats to each component, otherwise 0."""
    kinds = {kind_of(x) for x in args} - {"int", "float"}
    if len(kinds) == 1 and {function[1], *(plain(p[0]) for p in function[0])} == {"float"}:
        kind = kinds.pop()
        return int(kind[3]) if kind.startswith("vec") else 0
    return 0


def closest(functions, args):
    """Selects the overload. Equal types come first, then int to float, then one call per component, then auto.
    Returns None if no overload matches."""
    def rank(function):
        if spread(function, args):
            return 2
        kinds = [(plain(param[0]), kind_of(x)) for param, x in zip(function[0], args)]
        return max((0 if want == got else 1 if (want, got) == ("float", "int") else
                    3 if want == "auto" or not got else 4 for want, got in kinds), default=0)

    fitting = [f for f in functions if len(f[0]) == len(args) and rank(f) < 4]
    return min(fitting, key=rank, default=None)


def cast(kind, x):
    if kind == "auto" or kind.endswith("]") or isinstance(x, (dict, Mesh, bytes, Fault)):
        return x
    if kind == "mat4":
        return tuple(cast("vec4", column) for column in (x if isinstance(x, tuple) else (x,)*4))
    kind, _, form = kind.partition(":")
    if kind.startswith("vec"):
        lanes = x if isinstance(x, tuple) else (x,) * int(kind[3])
        return tuple(cast("float:" + form, v) for v in lanes)
    return stored(form, number({"int": int, "float": float, "bool": bool}[kind](x)))


def stored(form, x):
    """Round one component to the storage format of an image."""
    if form == "half":
        return struct.unpack("e", struct.pack("e", x))[0]
    if form in ("unorm8", "srgb8"):
        return number(math.floor(min(max(x, 0), 1)*255 + 0.5) / 255)
    return x


def swizzle(names):
    return [next(g.index(c) for g in ("xyzw", "rgba", "stpq") if c in g) for c in names]


def member(x, name):
    if not isinstance(x, tuple):
        return x[name]
    lanes = tuple(x[i] for i in swizzle(name))
    return lanes if len(lanes) > 1 else lanes[0]


def replaced(x, name, value):
    lanes = dict(zip(swizzle(name), value if isinstance(value, tuple) and name[1:] else (value,)*len(name)))
    return tuple(lanes.get(k, old) for k, old in enumerate(x))


def wrap(x):
    return (x + 2**31) % 2**32 - 2**31


def binary(op, a, b):
    if op == "*" and isinstance(a, tuple) and isinstance(a[0], tuple):
        if isinstance(b[0], tuple):
            return tuple(binary("*", a, column) for column in b)
        total, *rest = (binary("*", column, x) for column, x in zip(a, b, strict=True))
        for part in rest:
            total = binary("+", total, part)
        return total
    if isinstance(a, tuple) or isinstance(b, tuple):
        n = len(a if isinstance(a, tuple) else b)
        a, b = (v if isinstance(v, tuple) else (v,)*n for v in (a, b))
        return tuple(binary(op, x, y) for x, y in zip(a, b, strict=True))
    if op in ("<<", ">>") and not 0 <= b < 32:
        raise ArithmeticError("shift count")
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
           "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge,
           "==": operator.eq, "!=": operator.ne, "&": operator.and_, "|": operator.or_, "^": operator.xor,
           "<<": lambda x, n: wrap(x << n), ">>": operator.rshift, "%": lambda x, y: x - y*binary("/", x, y)}
    if isinstance(a, float) or isinstance(b, float):
        a, b = number(float(a)), number(float(b))
    elif op == "/":
        return number((1 if a*b >= 0 else -1) * (abs(a)//abs(b)))
    return number(ops[op](a, b))


@dataclass(eq=False)
class Array:
    kind: str
    items: list
    shape: tuple
    levels: tuple = ()  # The mip levels from level 1 on.
    capacity: float = None

    def __post_init__(self):
        if self.capacity is None:
            self.capacity = len(self.items)


class Failed(Array):
    """A stream whose computation has an error. The error is reported only when an element is used, or a length that
    depends on the elements."""
    def __init__(self, kind, fault, sizes=None):
        self.kind, self.fault, self.sizes, self.capacity, self.levels = kind, fault, sizes, 0, ()

    @property
    def items(self):
        raise self.fault

    @property
    def shape(self):
        if self.sizes is None:
            raise self.fault
        return self.sizes


def layer(a, i):
    if not 0 <= i < a.shape[0]:
        raise Fault("E0201")
    n = math.prod(a.shape[1:])
    return Array(a.kind, a.items[i*n:(i+1)*n], a.shape[1:], tuple(layer(b, i) for b in a.levels))


def level(a, k):
    if not 0 <= k <= len(a.levels):
        raise Fault("E0201")
    a = a.levels[k-1] if k else a
    return Array(a.kind, a.items.copy(), a.shape)


def lerp(a, b, t):
    return binary("+", binary("*", a, 1-t), binary("*", b, t))


def sample(image, uv, level, edge):
    """Interpolates between the four nearest pixels of each of the two nearest mip levels."""
    def bilinear(a):
        h, w = a.shape
        x, y = uv[0]*w - 0.5, uv[1]*h - 0.5
        col, row = math.floor(x), math.floor(y)
        rows = [[a.items[edge(row+j, h)*w + edge(col+i, w)] for i in (0, 1)] for j in (0, 1)]
        return lerp(*(lerp(*r, x-col) for r in rows), y-row)

    levels = [image, *image.levels]
    at = min(max(level, 0), len(levels)-1)
    low = math.floor(at)
    return lerp(bilinear(levels[low]), bilinear(levels[min(low+1, len(levels)-1)]), at-low)


def cube(images, direction, level):
    """The largest component selects the face. Coordinates are clamped to this face."""
    n, h, w = images.shape
    if n != 6 or h != w:
        raise Fault("E0202")
    x, y, z = direction
    axis = max((2, 1, 0), key=lambda k: abs(direction[k]))
    major = direction[axis]
    s, t = ((-z, -y), (x, z), (x, -y))[axis] if major > 0 else ((z, -y), (x, -z), (-x, -y))[axis]
    uv = tuple(number((v/abs(major) + 1)/2) for v in (s, t))
    return sample(layer(images, 2*axis + (major < 0)), uv, level, lambda i, n: min(max(i, 0), n-1))


def halve(a):
    """Average blocks of 2 x 2 pixels. Sides must be even or 1."""
    if len(a.shape) == 3:
        parts = [halve(layer(a, i)) for i in range(a.shape[0])]
        return Array(a.kind, [x for p in parts for x in p.items], (a.shape[0], *parts[0].shape))
    h, w = a.shape
    if any(n % 2 and n > 1 for n in (h, w)):
        raise NotImplementedError("odd size")
    items = []
    for y, x in product(range(max(h//2, 1)), range(max(w//2, 1))):
        block = [a.items[min(2*y+j, h-1)*w + min(2*x+i, w-1)] for j in (0, 1) for i in (0, 1)]
        items.append(cast(a.kind, lerp(lerp(*block[:2], 0.5), lerp(*block[2:], 0.5), 0.5)))
    return Array(a.kind, items, (max(h//2, 1), max(w//2, 1)))


@dataclass(eq=False)
class Mesh:
    vertices: Array


def extent(sizes, least=1):
    if min(sizes) < least or math.prod(sizes) >= 2**31:
        raise Fault("E0202")
    return math.prod(sizes)


def known(x):
    if isinstance(x, Fault):
        raise x
    return x


def same(arrays):
    if any(a.shape != arrays[0].shape for a in arrays):
        raise Fault("E0202")
    return arrays[0].shape


class Returned(Exception):
    pass


class Break(Exception):
    pass


class Continue(Exception):
    pass


def along(x, n):
    return sum(a*b for a, b in zip(x, n))


def bent(v, n, eta):
    c = along(n, v)
    k = 1 - eta*eta*(1 - c*c)
    return tuple(0.0 if k < 0 else eta*a - (eta*c + math.sqrt(k))*b for a, b in zip(v, n))


def smooth(low, high, x):
    t = min(max((x - low)/(high - low), 0), 1)
    return t*t*(3 - 2*t)


def remainder(x, y):
    r = number(x % y)
    return 0.0 if r == y else r


# Functions of numbers. For vectors they apply to each component.
FUNCTIONS = {"exp": math.exp, "sqrt": math.sqrt, "abs": abs, "floor": math.floor, "sin": math.sin, "cos": math.cos,
             "tan": math.tan, "log": math.log, "log2": math.log2, "pow": math.pow,
             "atan": lambda y, x=1.0: math.atan2(y, x), "radians": lambda x: x*number(math.pi/180), "min": min, "max": max,
             "clamp": lambda x, low, high: min(max(x, low), high), "ceil": math.ceil, "asin": math.asin,
             "acos": math.acos, "round": lambda x: math.floor(x + 0.5), "mod": remainder,
             "fract": lambda x: min(x - math.floor(x), 1 - 2**-24), "sign": lambda x: (x > 0) - (x < 0),
             "step": lambda edge, x: x >= edge, "mix": lambda a, b, t: a + (b - a)*t, "smoothstep": smooth}
GEOMETRY = {"length": lambda v: math.hypot(*v), "distance": math.dist,
            "normalize": lambda v: tuple(x/math.hypot(*v) for x in v),
            "cross": lambda a, b: tuple(a[i]*b[j] - a[j]*b[i] for i, j in ((1, 2), (2, 0), (0, 1))),
            "reflect": lambda v, n: tuple(x - 2*along(n, v)*y for x, y in zip(v, n)), "refract": bent}


def turned(m, v):
    """The product of a matrix with a vector or, column by column, with another matrix."""
    if isinstance(v[0], tuple):
        return tuple(turned(m, column) for column in v)
    return tuple(number(along(row, v)) for row in zip(*m))


def frame(n):
    s = -1 if n[2] < 0 else 1
    a = 1/(s + n[2])
    x, y = (1 - s*a*n[0]*n[0], -s*a*n[0]*n[1], -s*n[0]), (-a*n[0]*n[1], s - a*n[1]*n[1], -n[1])
    return tuple(map(number, x)), tuple(map(number, y)), n


MATRIX = {"operator*": turned, "transpose": lambda m: tuple(zip(*m)), "tangentFrame": frame}


def parts(value):
    if isinstance(value, (dict, Array, Mesh)):
        yield id(value)
    if isinstance(value, dict):
        for field in value.values():
            yield from parts(field)
    if type(value) is Array and value.items and isinstance(value.items[0], Record):
        for record in value.items:
            yield from parts(record)


class Machine:
    def __init__(self, functions, frames, records, hosted):
        self.records = records
        self.hosted, self.shader = hosted, False  # The names of the CPU functions, and true while GPU code runs.
        self.readonly = set()
        self.borrowed = set()
        self.fixed = set()  # A constraint on a writable position, never copied with its value.
        self.modified = []
        self.functions = functions
        self.frames = frames
        self.globals = {}
        self.out = []
        self.accesses = None

    def initial_lengths(self):
        """Gives an array without a declared length the largest shape that any assignment in the program can need."""
        arrays = {k: a for k, (_, a) in self.globals.items() if isinstance(a, Array)}
        sizes, flows, results = {(None, k): a.shape for k, a in arrays.items()}, [], ("filter", "map", "scan")

        def key(function, name):
            return (function, name) if (function, name) in sizes else (None, name)

        def visit(function, node):
            op, *args = node
            if op == "let":
                sizes[function, args[1]] = (0,)
                flows.append(((function, args[1]), function, args[2]))
            elif op == "write" and args[0][0] == "var":
                flows.append((key(function, args[0][1]), function, args[2]))
            elif op == "return":
                flows.append(((function, ""), function, args[0]))
            elif op == "call" and args[0] in self.functions:
                for (_, _, name), arg in (pair for f in self.functions[args[0]] for pair in zip(f[0], args[1])):
                    if arg[0] == "borrow":
                        arg = arg[1]
                        if arg[0] == "var":
                            flows.append((key(function, arg[1]), args[0], ("var", name)))
                    flows.append(((args[0], name), function, arg))
            for x in node:
                if x and isinstance(x, (tuple, list)):
                    visit(function, x)

        def length(function, expr):
            op, *args = expr
            if op == "var":
                return sizes.get(key(function, args[0]), (0,))
            if op == "call" and args[0] in results:
                return length(function, args[1][0])
            if op == "call":
                return sizes.get((args[0], ""), (0,))
            if op == "new" and args[1] and all(n[0] == "lit" for n in args[1]):
                return tuple(n[1] for n in args[1])
            return (0,)

        for name, params, body in ((name, f[0], f[2]) for name, family in self.functions.items() for f in family):
            sizes |= {(name, p): (0,) for _, _, p in params}
            if body:
                visit(name, body)
        previous = None
        while previous != sizes:
            previous = sizes.copy()
            for target, function, expr in flows:
                sizes[target] = max(sizes.get(target, (0,)), length(function, expr))

        def room(target):
            """Returns the largest shape that is written to the target, directly or through a writable parameter."""
            return max((length(f, x) if x[0] == "call" and f not in self.hosted else
                        room((f, x[1])) if x[0] == "var" and f != target[0] and target[0] is None else (0,)
                        for t, f, x in flows if t == target), default=(0,))

        for name, a in arrays.items():
            if not a.items:
                a.shape = room((None, name))
                a.items = [cast(a.kind, 0)] * math.prod(a.shape)

    def coordinates(self, node, env):
        """Evaluate the destination subscripts once. Resolve the variable or field at each actual access."""
        _, base, subs = node
        while base[0] == "item":
            subs = base[2] + subs
            base = base[1]
        return base, [self.value(sub, env) for sub in subs]

    def check(self, a, at, write):
        i = 0
        for x, n in zip(at, a.shape, strict=True):
            if not 0 <= x < n:
                raise Fault("E0201")
            i = i*n + x
        if write:
            if id(a) in self.readonly:
                raise Fault("E0103")
            if a.kind.endswith(":srgb8"):
                raise Fault("E0102")
            if self.accesses is None:
                self.modified.append(id(a))
            if self.accesses is not None and self.accesses.setdefault((a, i), self.lane) != self.lane:
                raise Fault("E0203")
        return i

    def capture(self, node, env):
        """Evaluate coordinates once, even when fields and subscripts alternate."""
        op = node[0]
        if op not in ("field", "item", "level"):
            return node
        base = self.capture(node[1], env)
        if op == "field":
            return op, base, node[2]
        indices = node[2] if op == "item" else [node[2]]
        return op, base, [("known", self.value(i, env)) for i in indices]

    def part(self, node, env):
        """Separate fixed array regions from replaceable elements and fields."""
        selectors = []
        while node[0] in ("item", "level"):
            op, node, index = node
            selectors = [(op, i) for i in index] + selectors
        if not selectors:
            return
        a = self.value(node, env)
        if isinstance(a, Array) and sum(op == "item" for op, _ in selectors) < len(a.shape):
            for op, index in selectors:
                node = op, node, [index]
            return node

    def store(self, node, x, env):
        """Merge a changed part into the current parent, preserving any earlier sibling writes."""
        op, base, [(_, i)] = node
        a = self.value(base, env)
        if op == "level":
            if i > len(a.levels):
                raise Fault("E0201")
            if i:
                a.levels = (*a.levels[:i-1], x, *a.levels[i:])
            else:
                a.items = x.items
        else:
            a.levels = a.levels if x.levels else ()
            for whole, layer in zip((a, *a.levels), (x, *x.levels)):
                n = len(layer.items)
                whole.items[i*n:(i+1)*n] = layer.items
        if base[0] in ("item", "level"):
            self.store(base, a, env)

    def box(self, node):
        """Array prefixes compare on common axes. A mip index is independent of the image layer."""
        mip, at = None, []
        while node[0] in ("item", "level"):
            op, node, [(_, i)] = node
            if op == "level":
                mip = i
            else:
                at.insert(0, i)
        return mip, *at

    def element(self, a, i):
        return self.changes.get((a, i), a.items[i]) if self.accesses is not None else a.items[i]

    def updated(self, kind, old, fields, value):
        """A copy of old with one nested field or component replaced."""
        if not fields:
            return cast(kind, value)
        name, *rest = fields
        if isinstance(old, tuple):
            part = "vec4" if kind == "mat4" else f"vec{len(name)}" if len(name) > 1 else "float"
            return cast(kind, replaced(old, name, self.updated(part, member(old, name), rest, value)))
        kind = next(t for t, k in self.records[kind] if k == name)
        return Record(old.kind, old | {name: self.updated(kind, old[name], rest, value)})

    def value(self, node, env, owners=None):
        op, *args = node
        def get(n):
            return self.value(n, env)
        if op == "lit":
            return number(args[0])
        if op == "known":
            return args[0]
        if op == "borrow":
            raise Fault("E0103")
        if op == "var":
            name = args[0]
            if name in env:
                return known(env[name][1])
            if name in self.functions:
                return name
            x = self.globals[name][1]
            if self.borrowed.intersection(parts(x)):
                raise Fault("E0103")
            return x
        if op == "field":
            base = get(args[0])
            return base.vertices if isinstance(base, Mesh) else member(base, args[1])
        if op == "item":
            a = self.value(args[0], env, owners)
            if isinstance(a, Array) and len(args[1]) < len(a.shape):
                if owners is not None:
                    owners.append(a)
                for i in args[1]:
                    a = layer(a, get(i))
                return a
            at = list(map(get, args[1]))
            if isinstance(a, bytes):
                if not 0 <= at[0] < len(a):
                    raise Fault("E0201")
                return a[at[0]]
            return self.element(a, self.check(a, at, False))
        if op == "level":
            k = args[1][0] if type(args[1]) is list else args[1]
            a = self.value(args[0], env, owners)
            if owners is not None:
                owners.append(a)
            return level(a, get(k))
        if op == "levels":
            return 1 + len(get(args[0]).levels)
        if op == "new":
            kind, sizes, least = args
            t = kind.split("[")[0]
            if sizes and len(sizes) == 2 and t in self.records and kind == t+"[]":
                n = extent((get(sizes[0]),), least)
                seed = get(sizes[1])
                return Array(t, [deepcopy(seed) for _ in range(n)], (n,))
            shape = tuple(map(get, sizes)) if sizes else (0,)*(kind.count(",")+1)
            n = extent(shape, least) if sizes else 0
            first = 1.0 if t == "float:depth" else self.zero(t)
            room = n if sizes else math.inf
            if sizes and not least and sizes[0][0] == "len":
                room = get(sizes[0][1]).capacity  # A length of another array also gives its capacity.
            return Array(t, [deepcopy(first) for _ in range(n)], shape, capacity=room)
        if op == "zero":
            return self.zero(args[0])
        if op == "list":
            kind, items = args
            return Array(kind, [deepcopy(cast(kind, get(n))) for n in items], (len(items),))
        if op == "!":
            return not get(args[0])
        if op == "~":
            return ~get(args[0])
        if op in ("&&", "||"):
            return get(args[1]) if get(args[0]) == (op == "&&") else op == "||"
        if op == "select":
            return get(args[1] if get(args[0]) else args[2])
        if op == "len":
            a = get(args[0])
            if isinstance(a, bytes):
                return len(a)
            return math.prod(a.shape) if args[1] is None else a.shape[args[1]]
        if op == "call":
            name, actual = args
            if isinstance(env.get(name, ("", 0))[1], str):
                name = env[name][1]  # A function passed as an argument.
            if name in self.records:
                return Record(name, {k: deepcopy(cast(t,get(a))) for (t,k),a in zip(self.records[name],actual,strict=True)})
            if name == "scatterAdd":
                keys, values, bins = actual
                if bins[0] != "borrow":
                    raise Fault("E0103")
                keys, values, bins = get(keys), get(values), get(bins[1])
                if id(bins) in self.readonly:
                    raise Fault("E0103")
                return self.scatter(keys, values, bins)
            if name == "clear":
                dst = self.capture(actual[0], env)
                color = get(actual[1])
                if not (part := self.part(dst, env)):
                    return self.call(name, [get(dst), color])
                x = get(part)
                self.changed(part, env)
                self.call(name, [x, color])
                return self.store(part, x, env)
            if name not in self.functions:
                read = self.captured if name in ("map", "filter") else self.value
                return self.call(name, [read(a, env) for a in actual])
            values, saved, pending = [], set(), []
            read = self.captured if self.streams(name) else self.value
            for arg in actual:
                mut, start = arg[0] == "borrow", len(self.modified)
                if mut:
                    arg = self.capture(arg[1], env)
                    root = arg
                    while root[0] in ("field", "level", "item"):
                        root = root[1]
                    if root[0] != "var":
                        raise Fault("E0103")
                    pending.append((len(values), arg))
                    values.append(None)
                else:
                    # A slice is a new Python value. Remember its source without rerunning any indices.
                    owners = []
                    x = read(arg, env, owners)
                    # Within a parallel loop reads must see the values written by this iteration.
                    values.append(x if self.accesses is not None else deepcopy(x))
                if saved.intersection(self.modified[start:]):
                    raise Fault("E0103")
                if not mut:
                    saved.update(parts(x))
                    if isinstance(x, Array) and owners:
                        saved.add(id(owners[0]))
            active, places, boxes = set(), [], []
            for i, arg in pending:
                part = self.part(arg, env)
                values[i] = x = get(part or arg)
                if part:
                    arg = part
                    places.append((arg, x))
                    root = self.changed(arg, env)
                    boxes.append((root, *self.box(arg)))
                else:
                    if arg[0] == "item" and not isinstance(x, Record):
                        raise Fault("E0103")
                    if active.intersection(parts(x)) or self.readonly.intersection(parts(x)):
                        raise Fault("E0103")
                    active.update(parts(x))
            if any(box[0] in active for box in boxes):
                raise Fault("E0103")
            active.update(box[0] for box in boxes)
            if any(all(None in pair or pair[0] == pair[1] for pair in zip(a, b)) for a, b in combinations(boxes, 2)):
                raise Fault("E0103")
            function = closest(self.functions[name], values)
            if function and any(mut != (arg[0] == "borrow") for (_, mut, _), arg in zip(function[0], actual)):
                raise Fault("E0103")
            self.modified.extend(active)
            outer, fixed = self.borrowed, self.fixed
            self.borrowed = outer | active
            self.fixed = fixed | {id(x) for _, x in places}
            result = self.call(name, values)
            self.borrowed, self.fixed = outer, fixed
            for part, x in places:
                with suppress(Fault):  # Writing another part has removed this level.
                    self.store(part, x, env)
            return result
        if op == "neg":
            x = get(args[0])
            return self.call("operator-", [x]) if isinstance(x, Record) else binary("-", 0, x)
        return self.binary(op, get(args[0]), get(args[1]))

    def binary(self, op, a, b):
        return self.call("operator" + op, [a, b]) if Record in (type(a), type(b)) else binary(op, a, b)

    def changed(self, node, env):
        """Record a change of the array or image containing a part."""
        while node[0] in ("item", "level"):
            node = node[1]
        a = id(self.value(node, env))
        if a in self.readonly:
            raise Fault("E0103")
        self.modified.append(a)
        return a

    def streams(self, name):
        """Returns true if this function returns a stream. Errors in its arguments then belong to the stream."""
        return any(kind == "auto" and body[0][0] == "return" and body[0][1][0] == "call" and (
            body[0][1][1] in ("map", "filter", "scan", "sum")
            or body[0][1][1] in self.functions and self.streams(body[0][1][1])) for _, kind, body in self.functions[name])

    def captured(self, node, env, owners=None):
        """Evaluates an argument at the call. Returns an error as a value, to be reported by an element that uses it."""
        try:
            return self.value(node, env, owners)
        except Fault as fault:
            if fault.args[0] == "E0103":
                raise
            return fault

    def zero(self, kind):
        return Record(kind, {k: self.zero(t) for t, k in self.records[kind]}) if kind in self.records else cast(kind, 0)

    def scatter(self, keys, values, bins):
        self.modified.append(id(bins))
        merged = bins.items.copy()
        if isinstance(values, Array):
            same([keys, values])
        for i, key in enumerate(keys.items):
            self.check(bins, [key], False)
            merged[key] = binary("+", merged[key], values.items[i] if isinstance(values, Array) else values)
        bins.items = merged

    def call(self, name, args):
        if function := closest(self.functions.get(name, ()), args):
            if size := spread(function, args):
                return tuple(self.call(name, [number(float(x[i] if isinstance(x, tuple) else x)) for x in args])
                             for i in range(size))
            params, kind, body = function
            local = {key: (t, cast(t, x)) for (t,_,key), x in zip(params, args, strict=True)}
            if self.shader and name in self.hosted:
                raise Fault("E0101")
            outer, caller = self.readonly, self.shader
            self.shader = name not in self.hosted
            self.readonly = set()
            for t, mut, k in params:
                if mut:
                    continue
                value = local[k][1]
                if isinstance(value, Record) and not any(isinstance(v, (dict, Array, Mesh)) for v in value.values()):
                    local[k] = t, deepcopy(value)
                else:
                    self.readonly.update(parts(value))
            try:
                self.run(body, local)
            except Returned as ret:
                if kind.endswith("]"):
                    ret.args[0].items  # Report the error of a stream here.
                return deepcopy(cast(kind, ret.args[0])) if kind != "void" else None
            finally:
                self.readonly, self.shader = outer, caller
            return None
        if name == "present":
            return None
        if name == "clear":
            a, value = args
            if id(a) in self.readonly:
                raise Fault("E0103")
            self.modified.append(id(a))
            a.items, a.levels = [cast(a.kind, value)] * len(a.items), ()
            return None
        if name == "cube":
            images, direction, *level = args
            return cube(images, direction, float(level[0]) if level else 0.0)
        if name in ("sample", "tile"):
            image, uv, *level = args
            edge = (lambda i, n: i % n) if name == "tile" else (lambda i, n: min(max(i, 0), n-1))
            return sample(image, uv, float(level[0]) if level else 0.0, edge)
        if name == "mipmaps":
            levels = [args[0]]
            while max(levels[-1].shape[-2:]) > 1:
                levels.append(halve(levels[-1]))
            return Array(args[0].kind, args[0].items, args[0].shape, tuple(levels[1:]))
        if name == "print":
            self.out.append(args[0])
            return None
        if name == "nextFrame":
            self.frames -= 1
            return self.frames >= 0
        if name in ("abs", "min", "max", "clamp") and args[-1:] and all(type(x) is int for x in args):
            return wrap(FUNCTIONS[name](*args))
        if name in FUNCTIONS and not isinstance(args[0], Array):
            wide = max((len(a) for a in args if isinstance(a, tuple)), default=0)
            rows = zip(*(a if isinstance(a, tuple) else (a,)*max(wide, 1) for a in args))
            lanes = tuple(number(float(FUNCTIONS[name](*row))) for row in rows)
            return lanes if wide else lanes[0]
        if name in MATRIX:
            columns = [tuple(a.values()) if isinstance(a, Record) else a for a in args]
            result = MATRIX[name](*columns)
            return Record("mat3", zip("xyz", result)) if len(result) == 3 and isinstance(result[0], tuple) else result
        if name in GEOMETRY:
            result = GEOMETRY[name](*args)
            return tuple(map(number, result)) if isinstance(result, tuple) else number(result)
        if name == "mat4":
            return cast(name, tuple(args))
        if name in ("int", "float", "vec2", "vec3", "vec4"):
            lanes = tuple(v for a in args for v in (a if isinstance(a, tuple) else (a,)))
            return cast(name, lanes if len(lanes) > 1 else lanes[0])
        if name == "filter":
            a, fn, *extra = args
            try:
                items = [x for x in a.items if self.call(fn, [x, *map(known, extra)])]
            except Fault as fault:
                return Failed(a.kind, fault)
            return Array(a.kind, items, (len(items),), capacity=len(a.items))
        if name in ("reshape", "flatten"):
            a, *shape = args
            shape = tuple(shape) or (len(a.items),)
            if name == "reshape" and extent(shape) != len(a.items):
                raise Fault("E0202")
            return Array(a.kind, a.items, shape)
        if name == "mesh":
            vertices, *indices = args
            if not vertices.items or any(len(a.items) % 3 for a in indices or args):
                raise Fault("E0202")
            for i in range(sum(len(a.items) for a in indices)):
                self.check(vertices, [indices[0].items[i]], False)
            return Mesh(Array(vertices.kind, vertices.items, vertices.shape))
        if name == "map":
            split = next(i for i, x in enumerate(args) if isinstance(x, str))
            fn, extra = args[split], args[split+1:]
            kind, shape = self.functions[fn][0][1] if len(self.functions[fn]) == 1 else "auto", None
            try:
                shape = args[0].shape
                same(args[:split])
                rows = zip(*(a.items for a in args[:split]))
                items = [self.call(fn, [*xs, *map(known, extra)]) for xs in rows]
            except Fault as fault:
                return Failed(kind, fault, shape)
            return Array(kind_of(items[0]) if kind == "auto" and items else kind, items, shape)
        if name in ("min", "max"):
            return FUNCTIONS[name](args[0].items)
        if name == "dot" and not isinstance(args[0], Array):
            pairs = zip(*args) if isinstance(args[0], tuple) else [args]
            return reduce(partial(binary, "+"), (binary("*", *pair) for pair in pairs))
        if name in ("dot", "sum", "scan"):
            a = args[0]
            items = a.items
            if name == "dot":
                same(args)
                items = [binary("*", x, y) for x,y in zip(items, args[1].items)]
            total = cast(a.kind, 0)
            prefix = []
            for x in items:
                total = binary("+", total, x)
                prefix.append(total)
            return Array(a.kind, prefix, a.shape) if name == "scan" else total
        raise NotImplementedError(name)

    def replace(self, a, image):
        if a.shape != image.shape:
            raise Fault("E0202")
        a.items, a.levels = [cast(a.kind, x) for x in image.items], ()

    def loop(self, test, body, step, env):
        while self.value(test, env):
            try:
                self.run(body, env)
            except Break:
                return
            except Continue:
                pass
            self.run(step, env)

    def run(self, body, env):
        def get(n):
            return self.value(n, env)
        for op, *args in body:
            if op == "let":
                kind, key, expr = args
                value = get(expr)
                if isinstance(value, Array):
                    value.items  # Report the error of a stream here.
                value = deepcopy(cast(kind, value))
                if self.shader and isinstance(value, Array) and expr[0] != "new":
                    value.capacity = math.inf  # The capacity of this temporary is not limited.
                env[key] = kind, value
            elif op == "return":
                raise Returned(get(args[0]))
            elif op == "do":
                get(args[0])
            elif op == "write":
                dst, update, expr = args
                dst = self.capture(dst, env)
                if not update and dst[0] in ("item", "level"):
                    # Resolve the destination in the current array only after the RHS runs.
                    expr = ("known", get(expr))
                root, fields = dst, []
                while root[0] == "field":
                    root, fields = root[1], [root[2], *fields]
                if part := self.part(dst, env):
                    self.changed(part, env)
                    image, x = get(expr), get(part)
                    self.replace(x, image)
                    self.store(part, x, env)
                elif root[0] == "item":
                    base, at = self.coordinates(root, env)
                    if update:
                        a = get(base)
                        old = reduce(member, fields, self.element(a, self.check(a, at, False)))
                    rhs = get(expr)
                    a = get(base)
                    i = self.check(a, at, True)
                    rhs = self.binary(update, old, rhs) if update else rhs
                    value = deepcopy(self.updated(a.kind, self.element(a, i), fields, rhs))
                    if self.accesses is not None:
                        self.changes[a,i] = value
                    else:
                        a.items[i] = value
                else:
                    old = get(dst)
                    if id(old) in self.readonly:
                        raise Fault("E0103")
                    rhs = get(expr)
                    if isinstance(old, Mesh):
                        self.modified.append(id(old))
                        old.vertices = deepcopy(rhs.vertices)
                    elif isinstance(old, Array) and id(old) in self.fixed:
                        self.modified.append(id(old))
                        self.replace(old, rhs)
                    elif isinstance(old, Array):
                        self.modified.append(id(old))
                        # A GPU function writes the elements into its target. On the CPU the value replaces it.
                        # A longer target of map or scan is an error (section 7) unless its length varies. Whether it
                        # does depends on the whole program. This model does not know, and accepts every target.
                        if not self.shader:
                            old.capacity = rhs.capacity
                        elif rhs.capacity > old.capacity:
                            raise Fault("E0202")
                        old.kind, old.items, old.shape, old.levels = rhs.kind, deepcopy(rhs.items), rhs.shape, rhs.levels
                    elif isinstance(old, dict):
                        self.modified.extend(parts(old))
                        old.update(deepcopy(self.binary(update, old, rhs) if update else rhs))
                    elif dst[0] == "field":
                        base = get(dst[1])
                        if id(base) in self.readonly:
                            raise Fault("E0103")
                        self.modified.append(id(base))
                        rhs = self.binary(update, old, rhs) if update else rhs
                        if isinstance(base, tuple):
                            self.run([("write", dst[1], "", ("known", replaced(base, dst[2], rhs)))], env)
                        else:
                            base[dst[2]] = rhs
                    else:
                        key = dst[1]
                        scope = env if key in env else self.globals
                        kind = scope[key][0]
                        scope[key] = kind, cast(kind, self.binary(update, old, rhs) if update else rhs)
            elif op == "parallel":
                keys, counts, statements = args
                counts = [get(n) for n in counts]
                extent(counts, 0)
                self.accesses, pending = {}, {}
                for lane in product(*map(range, counts)):
                    self.lane = lane
                    self.changes = {}
                    try:
                        self.run(statements, env | {k: ("int", i) for k,i in zip(keys, lane, strict=True)})
                    except Continue:
                        pass
                    pending.update(self.changes)
                for (a,i), x in pending.items():
                    a.items[i], a.levels = x, ()
                self.accesses = None
            elif op == "vertices":
                name, source, statements = args
                mesh = get(source[1])
                if id(mesh) in self.readonly and any(s[0] == "write" and s[1][0] != "item" for s in statements):
                    raise Fault("E0103")
                self.accesses, self.changes, pending = {}, {}, {}
                for self.lane, v in enumerate(mesh.vertices.items):
                    self.changes = {}
                    self.run(statements, env | {name: (mesh.vertices.kind, v)})
                    pending.update(self.changes)
                for (a,i), x in pending.items():
                    a.items[i] = x
                self.accesses = None
            elif op == "for":
                init, test, step, statements = args
                self.run([init], env)
                self.loop(test, statements, [step], env)
            elif op == "if":
                self.run(args[1] if get(args[0]) else args[2], env)
            elif op == "while":
                self.loop(args[0], args[1], [], env)
            elif op in ("break", "continue"):
                raise Break if op == "break" else Continue
            else:
                raise NotImplementedError(op)


def evaluate(source, frames=1):
    """Return the ordered observations up to success or a required error."""
    parser = Parser(source)
    declarations, functions = parser.program()
    machine = Machine(functions, frames, parser.records, parser.hosted)
    try:
        machine.run(declarations, machine.globals)
        machine.initial_lengths()
        machine.call("main", [])
    except Fault as error:
        found = error.args[0]
        return [] if found == "E0101" else machine.out, found  # A compiler error, so no output.
    return machine.out, None
