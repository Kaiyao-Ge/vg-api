"""Typed VG host code, and compute bodies for the CPU, as one object file via LLVM."""
import copy
from dataclasses import replace
import os
from pathlib import Path
import re
import struct

from llvmlite import binding as llvm, ir

from .codegen import (block_size, complete, control_arrays, drawn_targets, hidden_axes, launch_size, reports,
                      used_meshes, value_places)
from .collectives import GROUP_SIZE
from .compute import captures, dispatch_shape
from .host import array_uses, continuous, local_uses
from .ir import (BOOL, DEPTH, F32, I32, I64, MAT4, STRING, VEC4, VOID, Op, Type, branches, diagnostic, resource_name,
                 step_first)
from .layout import globals_data, layouts
from .shapes import unfold
from .vgtypes import LIMITS, WIDTH, surface

i1, i8, i32, i64 = map(ir.IntType, (1, 8, 32, 64))
fp, void = ir.FloatType(), ir.VoidType()
ptr = i8.as_pointer()
null = ptr(None)
zero, one = i32(0), i32(1)
INTEGER = {"%": "srem", "&": "and_", "|": "or_", "^": "xor", "<<": "shl", ">>": "ashr"}

VECTORS = {ir.ArrayType(fp, n) for n in WIDTH.values()} | {ir.ArrayType(ir.ArrayType(fp, 4), 4)}
HANDLES = {"allocate", "bounded", "shadow", "share", "reshape", "slot", "pack", "snapshot", "packet", "build",
           "mipmaps"}

# Values of the enumerations in frames.hpp.
SURFACE = {name: k for k, name in enumerate(
    ("Color", "Depth", "Shadow", "Half", "Float", "Unorm8", "Srgb8", "Depth32"))}
ACCESS = {"size": 0, "read": 1, "write": 2, "read_write": 3}
ROLE = {"Data": 0, "Control": 1, "Diagnostic": 2}
USE = {"Host": 0, "Gpu": 1, "Shared": 2, "Overwrite": 3}
SYMBOLS = Path(__file__).resolve().parents[1] / "runtime/symbols.def"


def constant(module, name, value, private=True):
    g = ir.GlobalVariable(module, value.type, name)
    g.initializer = value
    g.global_constant = True
    if private:
        g.linkage = "internal"
    return g


def data(text):
    raw = bytearray(text.encode("utf8")) + b"\0"
    return ir.Constant(ir.ArrayType(i8, len(raw)), raw)


def slot_name(node):
    """The compiler's own variables never meet the names of a program."""
    return "@"*(node.op == "builtin_var") + node.name


def pack(axes):
    """A subscript or an extent in the C ABI: its rank, then always three axes."""
    return [i32(len(axes)), *axes, *[zero]*(3-len(axes))]


class Code:
    def __init__(self, program, module):
        self.p = program
        self.module = module
        self.strings = {}
        self.globals = {}
        self.exits, self.marks, self.returning = {}, [], None
        self.layout = layouts(program.records)
        self.types = {I32: i32, F32: fp, BOOL: i1, VOID: void, STRING: ptr, I64: i64}
        self.types.update((kind, ir.ArrayType(fp, n)) for kind, n in WIDTH.items())
        self.types[MAT4] = ir.ArrayType(self.types[VEC4], 4)
        for name, fields in program.records.items():
            # Explicit padding after every field gives memory the shared layout.
            layout, members = self.layout[Type(name)], []
            for t, at, end in zip(fields.values(), layout.offsets, (*layout.offsets[1:], layout.size)):
                members += [self.types[t], ir.ArrayType(i8, end - at - self.layout[t].size)]
            self.types[Type(name)] = ir.LiteralStructType(members)

    def type(self, kind):
        if kind.name == "@index":
            return ir.ArrayType(i32, 3)
        return ptr if kind.resource else self.types[kind]

    def field(self, kind, name):
        """The position of a member. Vectors take their first letter."""
        if kind in WIDTH:
            return next(group.index(name[0]) for group in ("xyzw", "rgba", "stpq") if name[0] in group)
        return 2 * list(self.p.records[kind.name]).index(name)

    def string(self, text):
        if text not in self.strings:
            g = constant(self.module, f"str.{len(self.strings)}", data(text))
            self.strings[text] = g.gep([zero, zero])
        return self.strings[text]

    def origin(self, node):
        return self.string(node.site.show()) if node.site else null

    def start(self, fn, kernel=False):
        self.kernel = kernel
        self.slots = self.globals.copy()
        self.slices = {}
        self.ctx = fn.args[0]
        self.entry = ir.IRBuilder(fn.append_basic_block("entry"))
        self.b = ir.IRBuilder(fn.append_basic_block("body"))
        fn.attributes.add("uwtable")

    def finish(self):
        if not self.b.block.is_terminated:
            self.b.ret_void()
        self.entry.branch(self.b.function.blocks[1])

    def call(self, name, ty, *args):
        fn = self.module.globals.get(name)
        if fn is None:
            fn = ir.Function(self.module, ir.FunctionType(ty, [a.type for a in args]), name)
        return self.b.call(fn, args)

    def rt(self, name, ty, *args):
        return self.call("vg_"+name, ty, self.ctx, *args)

    def local(self, name, value, kind=None):
        if kind == STRING:
            value = self.rt("text", ptr, value)
        dest = self.entry.alloca(value.type)
        self.slots[name] = dest
        self.b.store(value, dest)
        return dest

    def var(self, name):
        return self.b.load(self.slots[name])

    def address(self, node):
        if node.op == "member":
            obj, = node.args
            return self.b.gep(self.address(obj), [zero, i32(self.field(obj.type, node.name))])
        return self.slots[slot_name(node)]

    @staticmethod
    def choose(b, condition, yes, no):
        with b.if_else(condition) as (then, otherwise):
            with then:
                first = yes()
                left = b.block
            with otherwise:
                second = no()
                right = b.block
        result = b.phi(first.type)
        result.add_incoming(first, left)
        result.add_incoming(second, right)
        return result

    def index(self, node):
        if node.op == "range":
            return pack([self.expr(x) for x in node.args])
        value = self.expr(node)
        if node.type.name != "@index":
            return pack([value])
        return pack([self.b.extract_value(value, k) for k in range(node.type.rank)])

    def length(self, array):
        if not self.kernel:
            return self.rt("length", i32, self.expr(array))
        if array.name in self.lengths:
            return self.lengths[array.name]
        _, live, capacity = self.slices[array.name]
        b = self.entry if self.stable_lengths else self.b
        size = self.choose(b, b.icmp_unsigned("==", live, null), lambda: capacity,
                           lambda: b.load(b.bitcast(live, i32.as_pointer())))
        if self.stable_lengths:
            self.lengths[array.name] = size
        return size

    def access(self, node):
        a, index, *rhs = node.args
        kind = a.type.element
        b = self.b
        at = self.expr(index) if self.kernel else self.index(index)
        if self.kernel:
            field = self.field(kind, node.name) if node.name else None
            base = b.bitcast(self.slices[a.name][0], self.type(kind).as_pointer())
            dest = b.gep(base, [at] if field is None else [at, i32(field)])
            if rhs:
                return b.store(self.expr(rhs[0]), dest)
            return b.load(dest)
        offset, ty = 0, kind
        for name in filter(None, node.name.split(".")):
            k = self.field(ty, name)
            if ty in WIDTH:
                offset, ty = offset + 4*k, F32
            else:
                offset, ty = offset + self.layout[ty].offsets[k//2], self.p.records[ty.name][name]
        tmp = self.entry.alloca(self.type(ty))
        if rhs:
            b.store(self.expr(rhs[0]), tmp)
        self.rt("access", void, self.expr(a), *at, i32(offset),
                i32(self.layout[ty].size), b.bitcast(tmp, ptr), i32(int(bool(rhs))), self.origin(node))
        if not rhs:
            return b.load(tmp)

    def valid(self, node):
        b = self.b
        if node.op == "valid":
            index, size = map(self.index, node.args[:2])
            ok = i1(1)
            for i, n in zip(index[1:], size[1:node.args[0].type.rank+1]):
                ok = b.and_(ok, b.icmp_unsigned("<", i, n))
        elif node.op == "claim":
            old, index = self.expr(node.args[0]), self.index(node.args[1])
            me = b.add(self.lane, one)
            ok = b.or_(b.icmp_signed("==",old,zero), b.icmp_signed("==",old,me))
            size = [b.sub(old,one)]
        else:
            owner, sub = node.args
            index = self.expr(sub)
            address = b.gep(b.bitcast(self.slices[owner.name][0], i32.as_pointer()), [index])
            me = b.add(self.lane, one)
            old = b.load(address)
            if node.op == "owned":
                return b.icmp_signed("==", old, me)
            with b.if_then(b.icmp_signed("==", old, zero)):
                b.store(me, address)
            return old
        with b.if_then(b.not_(ok), likely=False):
            self.rt("bounds" if node.op=="valid" else "collision", void, *index, *size, i32(int(node.name)), self.lane)
        return ok

    def cast(self, value, ty):
        if value.type == ty:
            return value
        if value.type == i1:
            return self.b.uitofp(value, fp) if ty == fp else self.b.zext(value, ty)
        return self.b.sitofp(value, fp) if ty == fp else self.b.fptosi(value, ty)

    def expr(self, node):
        b, op, name, a = self.b, node.op, node.name, node.args
        ty = self.type(node.type)
        if op == "value":
            return name
        if op == "slot":
            return self.rt("slot", ptr) if node.type.array else ir.Constant(ty, None)
        if op == "literal":
            if ty == ptr:
                return self.string(name)
            if ty == fp:
                return fp(float(name.rstrip("fF")))
            return ty(int(name=="true") if ty==i1 else int(name))
        if op in ("var", "global", "builtin_var", "partials", "image", "mesh"):
            value = self.var(slot_name(node))
            return self.call("vg_chars", ptr, value) if node.type == STRING else value
        if op == "member" and not self.kernel:
            # Transfer one field instead of the whole element.
            base, path = node, []
            while base.op == "member" and (base.args[0].type not in WIDTH or len(base.name) == 1):
                path.insert(0, base.name)
                base = base.args[0]
            if path and base.op == "load":
                return self.access(replace(base, name=".".join(path)))
        if op == "member":
            value = self.expr(a[0])
            if a[0].type not in WIDTH or len(name) == 1:
                return b.extract_value(value, self.field(a[0].type, name))
            return self.join(ty, [b.extract_value(value, self.field(a[0].type, c)) for c in name])
        if op in ("allocate", "shadow") and node.type.image:
            return self.image(node)
        if op in ("allocate", "bounded"):
            alloc = a[0] if op == "bounded" else node
            shape, hint = alloc.args[:node.type.rank], alloc.args[node.type.rank:]
            return self.allocate(node.type, [self.expr(x) for x in shape], op=="bounded", self.origin(alloc),
                                 use=hint[0].name.split("::")[1] if hint else "Host")
        if op == "clear":
            return self.rt("clear", void, self.expr(a[0]), self.color(a[1]), i32(int(not node.name)))
        if op == "insert":
            array, i, image = map(self.expr, a)
            return self.rt("insert", void, array, i, image, self.origin(node))
        if op == "mipmaps":
            return self.rt("mipmaps", ptr, self.expr(a[0]))
        if op == "present":
            return self.rt("present", void, self.storage(a[0]))
        if op == "snapshot":
            return self.snapshot(node)
        if op == "packet":
            return self.rt("domain", ptr, self.expr(a[0]))
        if op == "pack":
            return self.rt("pack", ptr, b.bitcast(self.expr(a[0]), i32))
        if op == "word":
            return b.bitcast(self.rt("word", i32, self.expr(a[0])), ty)
        if op == "index":
            value = ty(None)
            for k, axis in enumerate(a):
                value = b.insert_value(value, self.expr(axis), k)
            return value
        if op == "axis":
            return self.call("vg_axis", i32, self.expr(a[0]), i32(int(name)))
        if op == "length":
            return self.length(a[0])
        if op == "capacity":
            return self.call("vg_capacity", i32, self.expr(a[0]))
        if op in ("load", "store"):
            return self.access(node)
        if op == "share":
            return self.rt("share", ptr, self.expr(a[0]))
        if op == "unshare":
            return self.call("vg_unshare", void, self.expr(a[0]))
        if op == "reshape":
            array, *axes = map(self.expr, a)
            return self.rt("reshape", ptr, array, *pack(axes), self.origin(node))
        if op == "build":
            vertices, indices = *map(self.expr, a), *[null]*(2-len(a))
            return self.rt("mesh", ptr, vertices, indices, self.origin(node))
        if op in ("valid", "claim", "reserve", "owned"):
            return self.valid(node)
        if op == "sequence":
            for stmt in node.body:
                self.stmt(stmt)
            return self.expr(a[0])
        if op == "select":
            return self.choose(b, self.expr(a[0]), lambda: self.expr(a[1]), lambda: self.expr(a[2]))
        if op == "call":
            return self.invoke(node)
        if I64 in (node.type, *(x.type for x in a)) and op != "literal":
            return self.wide(node)
        if node.type.name not in self.p.records and (ty in VECTORS or any(self.type(x.type) in VECTORS for x in a)):
            return self.vector(node)
        args = [self.expr(x) for x in a]
        if op == "builtin" and ty == i32 and name in LIMITS:
            return self.limit(name, *args)
        if op == "builtin" and node.type == F32 and name in SCALAR_MATH:
            return SCALAR_MATH[name](self, *args)
        if op == "builtin":
            if name == "nextFrame":
                return b.icmp_signed("!=", self.rt("next", i32), zero)
            if name == "textLength":
                return b.trunc(self.call("strlen", i64, *args), i32)
            if name == "textAt":
                return self.rt("text_at", i32, *args, self.origin(node))
            if name in ("deltaTime", "seconds"):
                return self.rt("clock", fp, i32(int(name=="deltaTime")))
            if name in ("tan", "atan"):
                return self.call({1: name, 2: "atan2"}[len(args)] + "f", fp, *args)
            if name == "clamp":
                return self.call("llvm.minnum.f32", fp, self.call("llvm.maxnum.f32", fp, *args[:2]), args[2])
            return self.call("llvm."+("fabs" if name=="abs" else name)+".f32", fp, *args)
        if op == "construct" and node.type.name in self.p.records:
            value = ty(None)
            for j, item in enumerate(args):
                value = b.insert_value(value, item, 2*j)
            return value
        if op in ("cast", "construct"):
            return self.cast(args[0], ty)
        if op == "neg":
            return b.fneg(args[0]) if ty == fp else b.neg(args[0])
        if op in ("!", "~"):
            return b.not_(args[0])
        if a and a[0].type == STRING:
            if op == "+":
                return self.rt("concat", ptr, *args)
            return b.icmp_signed(op, self.call("strcmp", i32, *args), zero)
        if op in ("==","!=","<",">","<=",">="):
            compare = b.icmp_signed
            if args[0].type == fp:
                compare = b.fcmp_unordered if op=="!=" else b.fcmp_ordered
            return compare(op, *args)
        if op in ("+", "-", "*", "/"):
            ops = (b.fadd,b.fsub,b.fmul,b.fdiv) if ty == fp else (b.add,b.sub,b.mul,b.sdiv)
            return ops["+-*/".index(op)](*args)
        if op in INTEGER:
            return getattr(b, INTEGER[op])(*args)
        raise ValueError(diagnostic("E0102", f"Unsupported native operation {op}", node.site))

    def limit(self, name, x, *bounds):
        if name == "abs":
            return self.call("llvm.abs.i32", i32, x, i1(0))
        if name != "min":
            x = self.call("llvm.smax.i32", i32, x, bounds[0])
        return x if name == "max" else self.call("llvm.smin.i32", i32, x, bounds[-1])

    def allocate(self, kind, shape, bounded, site=null, role="Data", use="Host"):
        layout = self.layout[kind.element]
        return self.rt("alloc", ptr, *pack(shape), i32(layout.align(layout.size)), i32(int(bounded)), site,
                       i32(ROLE[role]), i32(USE[use]))

    # Images. A program holds handles, as for arrays.
    def image(self, node):
        if len(node.args) > 1:
            *shape, form = node.args
            return self.sized(node.type, node.name, list(map(self.expr, shape)), form.name, self.origin(node))
        kind = SURFACE["Shadow" if node.op == "shadow" else "Depth" if node.type == DEPTH else "Color"]
        return self.rt("target", ptr, self.string(node.name), i32(kind), self.color(node.args[0]))

    def sized(self, kind, name, shape, form, site=null):
        return self.rt("image", ptr, self.string(name), i32(SURFACE[form[9:]]), *pack(shape),
                       i32(WIDTH.get(kind.element, 1)), site)

    def storage(self, node):
        """What a draw or a presentation names."""
        return self.call("vg_storage", ptr, self.expr(node))

    def color(self, node):
        value = self.expr(node)
        lanes = [value] if value.type == fp else [self.b.extract_value(value, i) for i in range(value.type.count)]
        return self.spill(self.join(self.types[VEC4], (lanes + [fp(0)]*3)[:4]))

    def spill(self, value):
        cell = self.entry.alloca(value.type)
        self.b.store(value, cell)
        return self.b.bitcast(cell, ptr)

    def snapshot(self, node):
        src, *index = node.args
        at, site = (self.expr(index[0]), self.origin(node)) if index else (zero, null)
        return self.rt("snapshot", ptr, self.expr(src), i32(len(index)), at, site)

    # Vectors and matrices are arrays of floats. LLVM finds the SIMD instructions.
    def join(self, ty, parts):
        value = ty(None)
        for k, part in enumerate(parts):
            value = self.b.insert_value(value, part, k)
        return value

    def parts(self, value):
        return [self.b.extract_value(value, k) for k in range(value.type.count)]

    def lanes(self, ty, scalar, args):
        columns = [self.parts(x) if x.type in VECTORS else [x]*ty.count for x in args]
        return self.join(ty, [scalar(*row) for row in zip(*columns)])

    def dot(self, x, y):
        total, *rest = [self.b.fmul(*pair) for pair in zip(self.parts(x), self.parts(y))]
        for part in rest:
            total = self.b.fadd(total, part)
        return total

    def norm(self, x):
        return self.call("llvm.sqrt.f32", fp, self.dot(x, x))

    def vector(self, node):
        b, op, name, ty = self.b, node.op, node.name, self.type(node.type)
        args = [self.expr(x) for x in node.args]
        if op == "construct":
            values = [p for x in args for p in (self.parts(x) if x.type in VECTORS else [self.cast(x, fp)])]
            return self.join(ty, values if len(values) > 1 else values*ty.count)
        if name == "mat4":
            return self.join(ty, args)
        if name == "transpose":
            return self.join(ty, [self.join(ty.element, row) for row in zip(*map(self.parts, self.parts(args[0])))])
        if name == "inverse":
            return self.inverse(ty, args[0])
        if op == "*" and node.args[0].type == MAT4:
            rows = zip(*map(self.parts, self.parts(args[0])))
            return self.join(ty, [self.dot(self.join(ty, row), args[1]) for row in rows])
        if name == "dot":
            return self.dot(*args)
        if name == "length":
            return self.norm(*args)
        if name == "normalize":
            scale = b.fdiv(fp(1), self.norm(*args))
            return self.lanes(ty, b.fmul, [args[0], scale])
        if name == "reflect":
            twice = b.fmul(fp(2), self.dot(*args))
            return self.lanes(ty, lambda x, n: b.fsub(x, b.fmul(twice, n)), args)
        if name == "cross":
            x, y = map(self.parts, args)
            return self.join(ty, [b.fsub(b.fmul(x[i], y[j]), b.fmul(y[i], x[j])) for i, j in ((1,2), (2,0), (0,1))])
        if name == "rotateY":
            (x, y, z), angle = self.parts(args[0]), SCALAR_MATH["radians"](self, args[1])
            c, s = (self.call(f"llvm.{f}.f32", fp, angle) for f in ("cos", "sin"))
            return self.join(ty, [b.fadd(b.fmul(c, x), b.fmul(s, z)), y, b.fsub(b.fmul(c, z), b.fmul(s, x))])
        # Every other operation works on each component as on scalars.
        return self.lanes(ty, lambda *row: self.expr(replace(node, type=F32, args=tuple(
            Op("value", F32, name=x) for x in row))), args)

    def inverse(self, ty, matrix):
        """The adjugate divided by the determinant. LLVM shares the repeated products."""
        b, m = self.b, [self.parts(column) for column in self.parts(matrix)]

        def minor(rows, columns):
            total, (row, *rest) = None, rows
            for k, c in enumerate(columns):
                term = m[c][row]
                if rest:
                    term = b.fmul(term, minor(rest, [x for x in columns if x != c]))
                total = term if total is None else (b.fsub if k % 2 else b.fadd)(total, term)
            return total

        def entry(row, column):
            value = minor([x for x in range(4) if x != column], [x for x in range(4) if x != row])
            return b.fmul(scale, b.fneg(value) if (row + column) % 2 else value)

        scale = b.fdiv(fp(1), minor([*range(4)], [*range(4)]))
        return self.join(ty, [self.join(ty.element, [entry(r, c) for r in range(4)]) for c in range(4)])

    def wide(self, node):
        """64-bit integers only occur in the tests before a launch."""
        b, op = self.b, node.op
        args = [b.sext(x, i64) if x.type == i32 else x for x in map(self.expr, node.args)]
        if op == "cast":
            return args[0]
        if op in ("+", "-", "*"):
            return {"+": b.add, "-": b.sub, "*": b.mul}[op](*args)
        return b.icmp_signed(op, *args)

    def external(self, name, fn, args):
        native = [self.rt("begin", ptr, self.string(name))]
        for actual, p, mode in zip(args, fn.params, fn.external):
            if mode:
                native += [self.rt("borrow", ptr, actual, i32(int(p.type.element==F32)),
                                   i32(int(mode!="write")), i32(int(mode!="read")))]
                rank = p.type.rank
                native += [self.call("vg_axis", i32, actual, i32(k)) for k in range(rank)] if rank > 1 else [
                    self.rt("length", i32, actual)]
            else:
                native.append(actual)
        if fn.result != VOID:
            dest = self.entry.alloca(self.type(fn.result))
            self.b.store(dest.type.pointee(None), dest)
            native.append(dest)
        status = self.call(("vg_ext_" if fn.provided else "vg_user_")+name, i32, *native)
        text = fn.result == STRING
        result = self.rt("end", ptr, status, self.b.load(dest) if text else null, i32(int(text)))
        if fn.result != VOID:
            return result if text else self.b.load(dest)

    def invoke(self, node):
        name = node.name
        fn = self.p.functions.get(name)
        args = [self.address(x) if fn and not x.type.resource and fn.params[i].name in fn.writable
                else self.expr(x) for i,x in enumerate(node.args)]
        if name == "print":
            kind = node.args[0].type
            if kind == BOOL:
                kind, args = I32, [self.cast(args[0], i32)]
            return self.rt("print_"+kind.name, void, *args)
        if self.kernel:
            # GPU helpers are inlined so their captured globals share the kernel ABI.
            outer = self.slots, self.returning
            self.slots, self.returning = self.slots.copy(), (
                self.entry.alloca(self.type(fn.result)), self.b.append_basic_block())
            for p, v in zip(fn.params, args):
                self.local(p.name, v)
            for stmt in fn.body:
                self.stmt(stmt)
            dest, end = self.returning
            self.b.position_at_end(end)
            self.slots, self.returning = outer
            return self.b.load(dest)
        if node.site:
            self.rt("enter", void, self.string(node.site.label()))
        if fn.external is not None:
            result = self.external(name, fn, args)
        else:
            result = self.b.call(self.module.globals["fn."+name], [self.ctx, *args])
        if node.site:
            self.rt("leave", void)
        return result

    def creates(self, body):
        return self.holds(body) or not self.kernel and any(n.type == STRING for s in body for n in s.walk())

    def holds(self, body):
        """Does this code create handles of arrays or images?"""
        return not self.kernel and any(n.op in HANDLES or
                                       (n.op == "call" and n.type.resource) for s in body for n in s.walk())

    def scope(self, body):
        # Locals declared inside an iteration die before the next iteration.
        saved = self.slots.copy()
        scoped = self.creates(body)
        if scoped:
            mark = self.rt("mark", i32)
            self.marks.append(mark)
        for stmt in body:
            self.stmt(stmt)
            if self.b.block.is_terminated:
                break
        if scoped:
            self.marks.pop()
            if not self.b.block.is_terminated:
                self.rt("release", void, mark, null)
        self.slots = saved

    def loop(self, test, body):
        b = self.b
        cond, work, done = (b.append_basic_block() for _ in range(3))
        outer = self.exits, self.marks
        self.exits, self.marks = {"break": done, "continue": cond}, []
        b.branch(cond)
        b.position_at_end(cond)
        b.cbranch(test(), work, done)
        b.position_at_end(work)
        body()
        if not b.block.is_terminated:
            b.branch(cond)
        b.position_at_end(done)
        self.exits, self.marks = outer

    def stmt(self, s):
        if s.op == "for" and not self.kernel and (span := continuous(s, True)):
            return self.window(s, *span)
        if s.op not in ("let", "assign", "store", "call", "sequence", "present", "clear") or not self.holds((s,)):
            return self.step(s)
        # Temporaries end with their statement, so the next write finds unshared storage.
        mark = self.rt("mark", i32)
        self.step(s)
        if s.op != "let" or s.args[0].type != STRING:
            declared = s.op == "let" and s.args[0].type.resource
            self.rt("release", void, mark, self.var(s.args[0].name) if declared else null)

    def window(self, s, array, index, start, end, write, body):
        """Visit a run of elements at once. The runtime checks and writes back whole windows. A fill reads nothing."""
        b = self.b
        limit = (zero, zero) if end.op == "length" else (one, self.expr(end))
        access = next((n for n in s.body[0].walk() if n.op == "load"), s.body[0])
        self.rt("each", void, self.expr(array), self.expr(start), *limit,
                i32(2 if access.op == "store" else int(write)), self.origin(access))
        first, count, k = (self.entry.alloca(i32) for _ in range(3))
        item = self.entry.alloca(ptr)
        outer = self.slots
        self.slots = outer | {index.name: self.entry.alloca(i32)}

        def more():
            b.store(self.rt("window", ptr, first, count), item)
            return b.icmp_unsigned("!=", b.load(item), null)

        def step():
            at = b.load(k)
            b.store(b.add(b.load(first), at), self.slots[index.name])
            data = b.bitcast(b.load(item), self.type(array.type.element).as_pointer())
            self.slots["@vgItem"] = b.gep(data, [at])
            self.step(body)
            b.store(b.add(at, one), k)

        def run():
            b.store(zero, k)
            self.loop(lambda: b.icmp_signed("<", b.load(k), b.load(count)), step)

        self.loop(more, run)
        self.slots = outer

    def step(self, s):
        b, op, args = self.b, s.op, s.args
        if op == "let":
            self.local(slot_name(args[0]), self.expr(args[1]), args[0].type)
        elif op == "assign" and args[0].type == STRING:
            self.call("vg_assign", void, self.var(args[0].name), self.expr(args[1]))
        elif op == "assign" and args[0].type.resource:
            self.call("vg_rebind", void, self.expr(args[0]), self.expr(args[1]))
        elif op == "assign":
            b.store(self.expr(args[1]), self.address(args[0]))
        elif op == "block":
            self.scope(s.body)
        elif op == "if":
            left = []
            with b.if_else(self.expr(args[0])) as arms:
                for arm, body in zip(arms, branches(s)):
                    with arm:
                        self.scope(body)
                        left.append(b.block.is_terminated)
            if all(left):
                b.unreachable()
        elif op in self.exits:
            if self.marks:
                self.rt("release", void, self.marks[0], null)
            b.branch(self.exits[op])
        elif op in ("for","while"):
            def iteration():
                self.scope(tuple(step_first(s.body, args[2])) if op=="for" else s.body)
                if op=="for" and not b.block.is_terminated:
                    self.scope((args[2],))
            if op=="for":
                self.stmt(args[0])
            test = args[1 if op=="for" else 0]
            def condition():
                if not self.creates((test,)):
                    return self.expr(test)
                mark = self.rt("mark", i32)
                result = self.expr(test)
                self.rt("release", void, mark, null)
                return result
            self.loop(condition, iteration)
        elif op == "return":
            if not args:
                self.rt("release", void, self.mark, null)
                b.ret_void()
                return
            value = self.expr(args[0])
            if self.kernel:
                dest, end = self.returning
                b.store(value, dest)
                b.branch(end)
                return
            self.rt("release", void, self.mark, value if value.type==ptr else null)
            b.ret(value)
        elif op == "publish":
            n = self.expr(args[-1])
            for arr in args[:-1]:
                b.store(n, b.bitcast(self.slices[arr.name][1], i32.as_pointer()))
        elif op == "merge":
            base = b.bitcast(self.slices[args[0].name][0], i32.as_pointer())
            dest = b.gep(base, [self.expr(args[1])])
            b.store(b.add(b.load(dest), self.expr(args[2])), dest)
        else:
            self.expr(s)

    def host(self):
        p = self.p
        vulkan = p.target == "vulkan"
        use = array_uses(p)[0] if vulkan else lambda *_: "Host"
        for name, (kind, _) in p.arrays.items():
            self.global_var(name, kind)
        for name, value in (*p.values.items(), *p.initializers.items()):
            self.global_var(name, value.type)
        for name in used_meshes(p):
            self.global_var(name, Type("Mesh"))
        for name in p.counts:
            if name in p.eliminated:
                self.global_var(name, p.eliminated[name][0])
        functions = {name: fn for name, fn in p.functions.items()
                     if (fn.entry or fn.stage=="cpu") and fn.external is None}
        for name, fn in functions.items():
            params = [self.type(q.type).as_pointer() if q.name in fn.writable and not q.type.resource
                      else self.type(q.type) for q in fn.params]
            ty = ir.FunctionType(self.type(fn.result), [ptr, *params])
            ir.Function(self.module, ty, "fn."+name).linkage = "internal"
        if vulkan:
            data, places = globals_data(p, self.layout, None)
            self.places = {n: (*places[n], value.type) for n, value in p.values.items()}
            self.globals_end = len(data)
        for name, fn in functions.items():
            func = self.module.globals["fn."+name]
            self.start(func)
            if not fn.entry or vulkan:
                self.mark = self.rt("mark", i32)
            for q, arg in zip(fn.params, func.args[1:]):
                if q.name in fn.writable and not q.type.resource:
                    self.slots[q.name] = arg
                else:
                    self.local(q.name, arg, q.type)
            if fn.entry and vulkan:
                self.launches(name, fn)
            elif fn.entry:
                for idx, batch in enumerate(p.plan):
                    if batch.function == name:
                        self.dispatch(idx, batch, fn)
            else:
                if name == "main" and p.graphics and not p.interactive:
                    self.rt("next", i32)
                for stmt in fn.body:
                    self.stmt(local_uses(stmt, name, use) if vulkan else stmt)
                    if self.b.block.is_terminated:
                        break
            if not self.b.block.is_terminated and (not fn.entry or vulkan):
                self.rt("release", void, self.mark, null)
            self.finish()

        self.start(ir.Function(self.module, ir.FunctionType(void,[ptr]), "vg_entry"))
        b = self.b
        if vulkan:
            self.rt("check_size", void, i32(block_size(p, self.layout, self.places, self.globals_end)))
            for name, (at, length, _) in self.places.items():
                self.rt("load", void, i32(at), i32(length), b.bitcast(self.globals[name], ptr))
            for name in used_meshes(p):
                b.store(self.rt("lookup", ptr, self.string(name)), self.globals[name])
        else:
            for name, value in p.values.items():
                b.store(self.expr(value), self.globals[name])
        controls = control_arrays(p)
        for name, (kind, n) in p.arrays.items():
            if kind.image:
                shape = [i32(x) for x in p.shapes[name]]
                b.store(self.sized(kind, name, shape, surface(kind, p.formats[name])), self.globals[name])
                continue
            role = "Diagnostic" if p.fault and name == p.fault.name else "Control" if name in controls else "Data"
            handle = self.allocate(kind, [i32(x) for x in p.shapes.get(name, (n,))], not vulkan and name in p.dynamic,
                                   role=role, use=use(None, name))
            b.store(handle, self.globals[name])
        if p.sites:
            rows = [self.string(s) for s in p.sites]
            table = constant(self.module, "sites", ir.Constant(ir.ArrayType(ptr,len(rows)), rows))
            self.rt("sites", void, table.gep([zero,zero]), i32(len(rows)))
        if p.fault:
            self.rt("fault", void, self.var(p.fault.name))
        for name, value in p.initializers.items():
            b.store(self.expr(value), self.globals[name])
        for name, counter in p.counts.items() if vulkan else ():
            if name in p.eliminated:
                # Range checks against formal parameters still use the upper bound.
                b.store(self.rt("prefix", ptr, self.rt("slot", ptr), i32(p.eliminated[name][1])), self.globals[name])
            self.call("vg_counter", void, self.var(name), self.var(counter))
        for stmt in p.startup:
            self.stmt(stmt)
        if "main" not in functions:
            self.rt("next", i32)
        self.b.call(self.module.globals["fn.main" if "main" in functions else "fn."], [self.ctx])
        self.finish()

    def global_var(self, name, kind):
        g = ir.GlobalVariable(self.module, self.type(kind), "g."+name)
        g.linkage = "internal"
        g.initializer = g.type.pointee(None)
        self.globals[name] = g

    def capacity(self, name):
        return self.call("vg_capacity", i32, self.var(name))

    def conflicts(self, access, n, site):
        b = self.b
        for (x, y), (limit, message, origin) in access.conflicts.items():
            alias = b.icmp_unsigned("==", self.var(x), self.var(y))
            with b.if_then(b.and_(alias, b.icmp_signed(">=", n, i32(limit)))):
                self.rt("conflict", void, self.string("VG E0203  "+message),
                        self.string(origin.show()) if origin else site)

    def prepare(self, batch, n, lengths):
        """Give the launch its own outputs before any of them is written."""
        b = self.b
        access = batch.accesses[0]
        covers = batch.loops[0].args[1].op in ("length", "literal", "range")
        for key, kind, mode in batch.arrays:
            if key in batch.versions:
                prev, preserve = batch.versions[key]
                keep = i32(int(preserve)) if preserve is not None else b.zext(
                    b.icmp_signed("!=", n, lengths.get(key) or self.capacity(prev)), i32)
                self.local(key, self.rt("successor", ptr, self.var(prev), keep))
            elif key in batch.owners:
                size = self.capacity(batch.owners[key])
                if key in batch.sparse_keys:
                    keys = self.capacity(batch.sparse_keys[key])
                    size = b.select(b.icmp_unsigned("<=", keys, b.lshr(size, one)), b.add(keys, keys), size)
                self.local(key, self.allocate(kind, [size], False, use="Gpu"))
            elif "write" in mode:
                extent = i32(-1)
                if mode == "write" and key in access.writes_each and covers:
                    extent = n
                    # Another parameter may read the old contents through the same handle.
                    for other, t, use in batch.arrays:
                        if t == kind and "read" in use:
                            extent = b.select(b.icmp_unsigned("==", self.var(key), self.var(other)), i32(-1), extent)
                self.rt("edit", void, self.var(key), extent)
        for key, mode in batch.resources.items():
            if key.endswith(".vertices") and "write" in mode:
                self.rt("edit", void, self.var(key.removesuffix(".vertices")), i32(-1))

    def commit(self, batch):
        for key, (prev, _) in batch.versions.items():
            self.call("vg_commit", void, self.var(prev), self.var(key))

    # Vulkan: the runtime gets the number of a shader, its arrays, its images and its push constants.
    def launches(self, name, fn):
        p = self.p
        hidden, places, end = value_places(p, name, self.layout, self.places, self.globals_end)
        for key, length in hidden.items():
            self.local(key, self.expr(length))
        for key, (at, size, _) in places.items():
            self.rt("store", void, i32(at), i32(size), self.spill(self.var(key)))
        for symbol, source in p.domains.get(name, {}).items():
            self.local(symbol, self.rt("domain", ptr, self.var(source)))
        for i, batch in enumerate(p.plan):
            if batch.function != name or batch.tests:
                continue
            ticket = end if reports(p, batch) else None
            self.levels(batch, lambda: self.launch(i, batch, fn, ticket))

    def levels(self, batch, launch):
        """Climb until one block remains, or descend adding the carries of each level."""
        loop = batch.loops[0]
        level = loop.args[1].args[0].name if loop.args[1].args else None
        if level not in self.p.levels:
            return launch()
        store = next(n for s in loop.body for n in s.walk() if n.op == "store")
        climb = loop.op == "scan"
        if climb:
            upper, lower = store.args[0], store.args[2].args[0]
            self.rt("levels", void, self.expr(self.p.levels[level]))
        else:
            lower, upper = store.args[0], store.args[2].args[1].args[0]

        def step():
            mark = self.rt("mark", i32)
            self.local(upper.name, self.rt("level", ptr, zero))
            self.local(lower.name, self.rt("level", ptr, one))
            launch()
            if not climb:
                self.rt("drop_level", void)
            self.rt("release", void, mark, null)

        move = ("climb", i32(GROUP_SIZE)) if climb else ("descend",)
        self.loop(lambda: self.b.icmp_signed("!=", self.rt(move[0], i32, *move[1:]), zero), step)

    def count(self, batch, loop, site):
        """Check one launch. The length may only be known on the device."""
        b = self.b
        count, limits, most = launch_size(self.p, batch, loop)
        def fixed(name):
            return self.call("vg_fixed", i32, self.var(name))

        command = null, null
        if count.op == "device_length":
            n = self.capacity(count.name)
        elif count.op == "indirect":
            command = [self.expr(x) for x in count.args]
            source = self.p.domains.get(batch.function, {}).get(count.args[0].name, count.name)
            n = self.capacity(source) if limits else zero
        elif complete(loop):
            n = fixed(count.args[0].name) if count.op == "length" else self.expr(count)
            for length in loop.args[2:]:
                self.match(count, length, n, fixed(length.args[0].name), site)
        else:
            n = self.rt("extent", i32, *self.index(count), site)
        for name, whole in limits if count.op != "range" else ():
            self.rt("range", void, n, fixed(name) if whole else self.capacity(name), zero, site)
        if most is not None:
            n = b.select(b.icmp_signed("<", n, i32(most)), n, i32(most))
        return n, command

    def match(self, count, other, n, size, site):
        if other.args and other.args[0].type.rank > 1:
            self.rt("same_shape", void, self.expr(count.args[0]), self.expr(other.args[0]), site)
        else:
            self.rt("range", void, n, size, one, site)

    def launch(self, number, batch, fn, ticket):
        b, p = self.b, self.p
        n, command = zero, (null, null)
        for loop, access in zip(batch.loops, batch.accesses):
            site = self.origin(loop)
            if loop.op in ("parallel", "reduce", "scan"):
                n, command = self.count(batch, loop, site)
            for key, place in access.cubes.items():
                self.rt("cube", void, self.var(key), self.string(place.show()))
            self.conflicts(access, n, null)
        loop = batch.loops[0]
        count = loop.args[1]
        if ticket is not None:
            place = self.index(count) if count.op == "range" else pack([zero])
            self.rt("store", void, i32(ticket), i32(4), self.spill(self.rt("ticket", i32, *place)))

        def submit():
            # Bind only the active prefix of the shared scratch array.
            if loop.op == "reduce" and loop.body[-1].args[0].op == "partials":
                scratch = loop.body[-1].args[0]
                self.local(scratch.name, self.rt("partials", ptr, self.expr(scratch.args[0]), self.var(scratch.name),
                                                 n, i32(GROUP_SIZE)))
            for key, _, mode in batch.arrays:
                self.rt("bind", void, self.var(key), i32(ACCESS[mode]), i32(int(key in batch.accesses[0].writes_each)))
            for target, borrowed in drawn_targets(p, batch):
                self.rt("own", void, self.expr(target), i32(int(borrowed)))
            drawn = {name: Op("var", value.type, name=name) for name, value in p.initializers.items()}
            drawn.update((name, Op("var", kind, name=name)) for name, (kind, _) in p.arrays.items() if kind.image)
            drawn.update((resource_name(q), q) for q in fn.params if q.type.resource)
            for key in batch.resources:
                if key.endswith(".vertices"):
                    self.rt("bind_mesh", void, self.string(key), self.var(key.removesuffix(".vertices")))
                elif key in drawn:
                    self.rt("bind_image", void, self.string(key), self.storage(drawn[key]))
            kernel = i32(number)
            if batch.fast:
                safe = i1(1)
                for test in p.plan[batch.fast].tests:
                    safe = self.b.and_(safe, self.expr(test))
                kernel = self.b.select(safe, i32(batch.fast), kernel)
            self.rt("launch", void, kernel, n, *command, self.string(batch.function))
            self.commit(batch)

        if loop.op == "reduce" and count.args[0].op == "partials":
            with b.if_then(b.icmp_signed(">", self.capacity(count.args[0].name), one)):
                self.prepare(batch, n, {})
                submit()
        else:
            self.prepare(batch, n, {})
            submit()

    def dispatch(self, number, batch, fn):
        b = self.b
        loop, = map(unfold, batch.loops)
        access, = batch.accesses
        site = self.origin(loop)
        count, direct, checks, out = dispatch_shape(self.p, batch)
        for name, length in hidden_axes(self.p, [loop]).items():
            self.local(name, self.expr(length))
        n = self.rt("extent", i32, *self.index(count), site)
        lengths = {}
        if direct is not None:
            for key in direct:
                src = batch.versions[key][0] if key in batch.versions else key
                lengths[key] = self.rt("length", i32, self.var(src))
                self.rt("range", void, n, lengths[key], zero, site)
        if batch.versions or batch.owners:
            mark = self.rt("mark", i32)
        self.prepare(batch, n, lengths)
        for size in checks:
            self.match(count, size, n, self.expr(size), site)
        if out is not None:
            self.rt("range", void, n, self.call("vg_capacity", i32, self.var(out.name)), zero, site)

        self.conflicts(access, n, site)
        outputs = [self.var(k) for k, _, mode in batch.arrays if "write" in mode and k not in self.p.count_only]
        for j, dst in enumerate(outputs):
            for prev in outputs[:j]:
                with b.if_then(b.icmp_unsigned("==", dst, prev)):
                    self.rt("conflict", void, self.string("VG E0203  Array arguments have overlapping outputs"), site)

        _, scalars, _ = captures(self.p, fn, loop)
        actuals = [self.ctx, n]
        for key, _, mode in batch.arrays:
            handle = self.var(key)
            address = null if mode=="size" or key in self.p.count_only else self.call("vg_address", ptr, handle, zero)
            actuals.extend([address, self.call("vg_address", ptr, handle, one), self.call("vg_capacity",i32,handle)])
        actuals.extend(self.var(k) for k in scalars)
        # start() creates fresh function state, sharing module types and interned strings.
        kernel = copy.copy(self).body(number, loop, batch.arrays, scalars, actuals)
        b.call(kernel, actuals)
        if out is not None and direct is None:
            self.rt("publish", void, self.var(out.name), n)
        self.commit(batch)
        if batch.versions or batch.owners:
            self.rt("release", void, mark, null)

    def body(self, number, loop, arrays, scalars, actuals):
        func = ir.Function(self.module, ir.FunctionType(void, [v.type for v in actuals]), "kernel"+str(number))
        func.linkage = "internal"
        self.start(func, True)
        # Only publish can change a live extent within a dispatch.
        self.stable_lengths = not any(n.op == "publish" for n in loop.walk())
        self.lengths = {}
        args = iter(func.args[1:])
        n = next(args)
        for name, _, _ in arrays:
            self.slices[name] = next(args), next(args), next(args)
        for name in scalars:
            self.local(name, next(args))

        b = self.b
        cursor = self.local(slot_name(loop.args[0]), zero)
        reduce = loop.op in ("reduce", "scan")
        if reduce:
            dst, _, term = loop.body[-1].args
            ty = self.type(term.type)
            acc = self.entry.alloca(ty)
            b.store(ty(None), acc)
            output = b.bitcast(self.slices[dst.name][0], ty.as_pointer())

        def iteration():
            self.lane = b.load(cursor)
            if reduce:
                for op in loop.body[:-1]:
                    self.stmt(op)
                v, prev = self.expr(term), b.load(acc)
                if loop.name=="max":
                    cmp = b.fcmp_ordered if ty==fp else b.icmp_signed
                    value = b.select(b.or_(b.icmp_signed("==", self.lane, zero), cmp(">",v,prev)), v, prev)
                else:
                    value = b.fadd(v, prev) if ty == fp else b.add(v, prev)
                b.store(value, acc)
                if loop.op=="scan":
                    b.store(value, b.gep(output,[self.lane]))
            else:
                self.scope(loop.body)
            b.store(b.add(self.lane, one), cursor)

        self.loop(lambda: b.icmp_unsigned("<", b.load(cursor), n), iteration)
        if loop.op == "reduce":
            b.store(b.load(acc), output)
        self.finish()
        return func


def fract(code, x):
    return code.b.fsub(x, code.call("llvm.floor.f32", fp, x))


def pick(relation):
    return lambda code, x, y: code.b.select(code.b.fcmp_ordered(relation, y, x), y, x)


def smoothstep(code, low, high, x):
    b = code.b
    t = b.fdiv(b.fsub(x, low), b.fsub(high, low))
    t = pick("<")(code, pick(">")(code, t, fp(0)), fp(1))
    return b.fmul(b.fmul(t, t), b.fsub(fp(3), b.fmul(fp(2), t)))


# Definitions from the GLSL specification.
SCALAR_MATH = {
    "fract": fract, "min": pick("<"), "max": pick(">"), "smoothstep": smoothstep,
    "radians": lambda code, x: code.b.fmul(x, fp(0.01745329251994329577)),
    "mix": lambda code, x, y, t: code.b.fadd(code.b.fmul(x, code.b.fsub(fp(1), t)), code.b.fmul(y, t)),
    "mod": lambda code, x, y: code.b.fsub(x, code.b.fmul(y, code.call("llvm.floor.f32", fp, code.b.fdiv(x, y)))),
    "step": lambda code, edge, x: code.b.select(code.b.fcmp_ordered("<", x, edge), fp(0), fp(1)),
}


def undefined(data):
    """Names an object expects from the runtime. LLVM may add calls of its own, such as sincosf."""
    names = set()
    if data[:4] == b"\x7fELF":
        table, = struct.unpack_from("<Q", data, 40)
        count = struct.unpack_from("<H", data, 60)[0]
        sections = [struct.unpack_from("<IIQQQQIIQQ", data, table + 64*k) for k in range(count)]
        symbols = next(s for s in sections if s[1] == 2)
        strings = sections[symbols[6]][4]
        for at in range(symbols[4] + 24, symbols[4] + symbols[5], 24):
            name, _, _, section = struct.unpack_from("<IBBH", data, at)
            if not section:
                names.add(data[strings+name:data.index(0, strings+name)])
    else:
        table, count = struct.unpack_from("<II", data, 8)
        strings, k = table + 18*count, 0
        while k < count:
            at = table + 18*k
            short, name, _, section, extra = struct.unpack_from("<IIIhxxxB", data, at)
            if not section:
                names.add(data[strings+name:data.index(0, strings+name)] if not short else data[at:at+8].rstrip(b"\0"))
            k += 1 + extra
    return {n.decode() for n in names}


def check_symbols(data):
    known = re.findall(r"(?m)^(?:VG|LIBC)\((\w+)\)", SYMBOLS.read_text())
    for name in sorted(undefined(data).difference(known)):
        if not name.startswith("vg_user_"):
            raise ValueError("The VG runtime does not provide " + name)


def compile_object(program):
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    triple = "x86_64-w64-windows-gnu" if os.name == "nt" else llvm.get_default_triple()
    cpu = llvm.Target.from_triple(triple).create_target_machine(codemodel="small", reloc="pic")
    module = ir.Module()
    module.triple = cpu.triple
    module.data_layout = str(cpu.target_data)
    Code(program, module).host()
    uses_args = any(name in program.functions and program.functions[name].provided
                    for name in ("argumentCount", "argument"))
    mode = (1 if program.interactive else 2) if program.graphics else 0
    version = int(re.search(r"VG_ABI (\d+)", SYMBOLS.read_text())[1])
    for name, value in (("vg_abi", version), ("usesArguments", int(uses_args)), ("defaultMode", mode)):
        constant(module, name, i32(value), private=False)
    compiled = llvm.parse_assembly(str(module))
    compiled.verify()
    with llvm.create_pass_builder(cpu, llvm.create_pipeline_tuning_options(speed_level=2)) as pb:
        pb.getModulePassManager().run(compiled, pb)
    data = cpu.emit_object(compiled)
    check_symbols(data)
    return data
