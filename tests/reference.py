"""Small executable model of the scalar/array part of spec.md.

Only for finite, well-typed test programs. Deliberately independent of demo,
compiler, generated C++ and the VG prelude. No fusion, storage plan or GPU.
"""
from dataclasses import dataclass
import math
import operator
import re
import struct


class Fault(Exception):
    """A required language diagnostic, distinct from an unsupported test."""


class Parser:
    # A direct syntax tree. Keep calls and entire streams until evaluation.
    precedence = {"==": 1, "!=": 1, "<": 2, ">": 2, "<=": 2, ">=": 2,
                  "+": 3, "-": 3, "*": 4, "/": 4}

    def __init__(self, source):
        pattern = (r"//[^\n]*|/\*[\s\S]*?\*/|[a-zA-Z_]\w*|"
                   r"(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?[fF]?|\+\+|--|[-+*/<>=!]=|\S")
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

    def kind(self):
        t = self.take()
        if t == "Array":
            self.take("<")
            t = self.kind() + "[]"
            self.take(">")
        elif t not in ("int", "float", "bool", "void"):
            raise NotImplementedError(t)
        return t

    def program(self):
        globals_, functions = [], {}
        while self.tokens:
            if self.peek() not in ("gpu", "cpu"):
                globals_.append(self.statement())
                continue
            self.take()
            result, name = self.kind(), self.take()
            self.take("(")
            params = []
            while self.peek() != ")":
                params.append((self.kind(), self.take()))
                if not self.eat(","):
                    break
            self.take(")")
            functions[name] = params, result, self.block()
        return globals_, functions

    def expr(self, priority=0):
        w = self.take()
        if w == "(":
            node = self.expr()
            self.take(")")
        elif w == "-":
            node = ("-", ("lit", 0), self.expr(5))
        elif w[0].isdigit() or w.startswith("."):
            node = ("lit", int(w) if w.isdigit() else float(w.rstrip("fF")))
        elif self.eat("("):
            args = []
            while self.peek() != ")":
                args.append(self.expr())
                if not self.eat(","):
                    break
            self.take(")")
            node = ("call", w, args)
        else:
            node = ("var", w)
        if self.eat("["):
            node = ("item", node, self.expr())
            self.take("]")
        elif self.eat("."):
            for part in ("length", "(", ")"):
                self.take(part)
            node = ("len", node)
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

    def update(self):
        if self.peek() in ("++", "--"):
            op = self.take()[0]
            return "write", self.expr(), op, ("lit", 1)
        target = self.expr()
        if self.peek() == ";":
            return "do", target
        op = self.take()
        if op not in ("=", "+=", "-=", "*=", "/="):
            raise SyntaxError(op)
        return "write", target, op[:-1], self.expr()

    def statement(self):
        if self.peek() in ("while", "if"):
            op = self.take()
            self.take("(")
            test = self.expr()
            self.take(")")
            return op, test, self.block()
        parallel = self.eat("parallel")
        if self.eat("for"):
            self.take("(")
            if parallel:
                self.take("int")
                name = self.take()
                for part in (":", "range", "("):
                    self.take(part)
                count = self.expr()
                self.take(")")
                self.take(")")
                return "parallel", name, count, self.block()
            init, test = self.statement(), self.expr()
            self.take(";")
            step = self.update()
            self.take(")")
            return "for", init, test, step, self.block()
        if self.peek() in ("int", "float", "Array"):
            kind, name = self.kind(), self.take()
            if self.eat("="):
                value = self.expr()
            elif kind.endswith("[]"):
                size = None
                if self.eat("("):
                    size = self.expr()
                    self.take(")")
                value = ("new", kind[:-2], size)
            else:
                raise SyntaxError(name)
            node = ("let", kind, name, value)
        elif self.eat("return"):
            node = ("return", self.expr())
        else:
            node = self.update()
        self.take(";")
        return node


def number(x):
    if isinstance(x, float):
        x, = struct.unpack("f", struct.pack("f", x))
        if not math.isfinite(x):
            raise ArithmeticError("outside finite f32 domain")
    elif not -2**31 <= x < 2**31:
        raise ArithmeticError("outside i32 domain")
    return x


def cast(kind, x):
    if kind.endswith("[]"):
        return x
    return number({"int": int, "float": float, "bool": bool}[kind](x))


def binary(op, a, b):
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
           "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge,
           "==": operator.eq, "!=": operator.ne}
    if isinstance(a, float) or isinstance(b, float):
        a, b = number(float(a)), number(float(b))
    elif op == "/":
        return number((1 if a*b >= 0 else -1) * (abs(a)//abs(b)))
    return number(ops[op](a, b))


@dataclass(eq=False)
class Array:
    kind: str
    items: list
    fixed: bool = False
    capacity: int | None = None


class Returned(Exception):
    pass


class Machine:
    def __init__(self, functions, frames):
        self.functions = functions
        self.frames = frames
        self.globals = {}
        self.out = []
        self.accesses = None

    def initial_lengths(self):
        # For direct global definitions, the empty input state of a filter
        # propagates through maps and scans, even with explicit capacity.
        arrays = {k: a for k, (_, a) in self.globals.items() if isinstance(a, Array)}
        sizes = {k: a.capacity for k, a in arrays.items()}

        def length(expr):
            op, name, *_ = expr
            if op == "var":
                return sizes.get(name)
            if op == "call" and name == "filter":
                return 0
            if op == "call" and name in ("map", "scan"):
                return length(expr[2][0])

        definitions = [(s[1][1], s[3]) for _, _, body in self.functions.values() for s in body
                       if s[0] == "write" and s[1][0] == "var" and s[1][1] in arrays]
        for _ in range(len(definitions)):
            for key, expr in definitions:
                if (n := length(expr)) is not None:
                    sizes[key] = n
        for key, a in arrays.items():
            if sizes[key] == 0:
                a.fixed = False
                a.items.clear()
            elif sizes[key] and not a.fixed:
                a.fixed = True
                a.items = [cast(a.kind, 0)] * sizes[key]

    def address(self, node, env, write=False):
        _, base, sub = node
        a, i = self.value(base, env), self.value(sub, env)
        self.check(a, i, write)
        return a, i

    def check(self, a, i, write):
        if i < 0 or i >= len(a.items):
            raise Fault("E0201")
        # Distinct iterations may share reads. Reject read/write and write/write
        # conflicts even when a particular sequential order would look correct.
        if self.accesses is not None:
            readers, writers = self.accesses.setdefault((a, i), (set(), set()))
            if writers - {self.lane} or write and readers - {self.lane}:
                raise Fault("E0203")
            (writers if write else readers).add(self.lane)

    def value(self, node, env):
        op, *args = node
        def get(n):
            return self.value(n, env)
        if op == "lit":
            return number(args[0])
        if op == "var":
            name = args[0]
            if name in self.functions:
                return name
            return (env if name in env else self.globals)[name][1]
        if op == "item":
            a, i = self.address(node, env)
            return a.items[i]
        if op == "new":
            t, size = args
            n = get(size) if size else 0
            if size and n < 1:
                raise Fault("E0202")
            return Array(t, [cast(t, 0)] * n, bool(size), n if size else None)
        if op == "select":
            return get(args[1] if get(args[0]) else args[2])
        if op == "len":
            return len(get(args[0]).items)
        if op == "call":
            return self.call(args[0], [get(a) for a in args[1]])
        return binary(op, get(args[0]), get(args[1]))

    def call(self, name, args):
        if name in self.functions:
            params, kind, body = self.functions[name]
            local = {key: (t, cast(t, x)) for (t,key), x in zip(params, args, strict=True)}
            try:
                self.run(body, local)
            except Returned as ret:
                return cast(kind, ret.args[0])
            return None
        if name == "print":
            self.out.append(args[0])
            return None
        if name == "nextFrame":
            self.frames -= 1
            return self.frames >= 0
        if name in ("int", "float"):
            return cast(name, args[0])
        if name == "filter":
            a, fn, *extra = args
            return Array(a.kind, [x for x in a.items if self.call(fn, [x, *extra])])
        if name == "map":
            split = next(i for i, x in enumerate(args) if isinstance(x, str))
            fn, extra = args[split], args[split+1:]
            rows = zip(*(a.items for a in args[:split]), strict=True)
            return Array(self.functions[fn][1], [self.call(fn, [*xs, *extra]) for xs in rows])
        if name == "max":
            return max(args[0].items)
        if name in ("dot", "sum", "scan"):
            a = args[0]
            items = a.items
            if name == "dot":
                items = [binary("*", x, y) for x,y in zip(items, args[1].items, strict=True)]
            total = cast(a.kind, 0)
            prefix = []
            for x in items:
                total = binary("+", total, x)
                prefix.append(total)
            return Array(a.kind, prefix) if name == "scan" else total
        raise NotImplementedError(name)

    def run(self, body, env):
        def get(n):
            return self.value(n, env)
        for op, *args in body:
            if op == "let":
                kind, key, expr = args
                env[key] = kind, cast(kind, get(expr))
            elif op == "return":
                raise Returned(get(args[0]))
            elif op == "do":
                get(args[0])
            elif op == "write":
                dst, update, expr = args
                if dst[0] == "item":
                    a, i = self.address(dst, env, True)
                    old = a.items[i]
                    rhs = get(expr)
                    self.check(a, i, True)
                    a.items[i] = cast(a.kind, binary(update, old, rhs) if update else rhs)
                else:
                    key = dst[1]
                    scope = env if key in env else self.globals
                    kind, old = scope[key]
                    rhs = get(expr)
                    if isinstance(old, Array):
                        if (old.fixed and len(old.items) != len(rhs.items)
                                or old.capacity is not None and len(rhs.items) > old.capacity):
                            raise Fault("E0202")
                        old.items[:] = rhs.items
                    else:
                        scope[key] = kind, cast(kind, binary(update, old, rhs) if update else rhs)
            elif op == "parallel":
                key, count, statements = args
                n = get(count)
                if n < 0:
                    raise Fault("E0202")
                self.accesses = {}
                for i in range(n):
                    self.lane = i
                    self.run(statements, env | {key: ("int", i)})
                self.accesses = None
            elif op == "for":
                init, test, step, statements = args
                self.run([init], env)
                while get(test):
                    self.run(statements, env)
                    self.run([step], env)
            elif op == "if":
                if get(args[0]):
                    self.run(args[1], env)
            elif op == "while":
                while get(args[0]):
                    self.run(args[1], env)
            else:
                raise NotImplementedError(op)


def evaluate(source, frames=1):
    """Return the ordered observations up to success or a required error."""
    declarations, functions = Parser(source).program()
    machine = Machine(functions, frames)
    try:
        machine.run(declarations, machine.globals)
        machine.initial_lengths()
        machine.call("main", [])
    except Fault as error:
        return machine.out, error.args[0]
    return machine.out, None
