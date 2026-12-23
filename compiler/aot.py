"""Typed VG compute bodies -> LLVM object and optional embedded NVPTX."""
import os

from llvmlite import binding as llvm, ir

from .compute import captures, dispatch_shape
from .collectives import warps
from .ir import BOOL, F32, I32, STRING, VOID, Type, diagnostic
from .layout import layouts

i1, i8, i32, fp, void = ir.IntType(1), ir.IntType(8), ir.IntType(32), ir.FloatType(), ir.VoidType()
ptr = i8.as_pointer()
null = ptr(None)
zero, one = i32(0), i32(1)


def machine(nvidia):
    triple = "nvptx64-nvidia-cuda" if nvidia else (
        "x86_64-w64-windows-gnu" if os.name == "nt" else llvm.get_default_triple())
    return llvm.Target.from_triple(triple).create_target_machine(
        cpu="sm_75" if nvidia else "", codemodel="small", reloc="default" if nvidia else "pic")


def emit(module, target, ptx=False):
    compiled = llvm.parse_assembly(str(module))
    compiled.verify()
    with llvm.create_pass_builder(target, llvm.create_pipeline_tuning_options(speed_level=3 if ptx else 2)) as pb:
        pb.getModulePassManager().run(compiled, pb)
    return target.emit_assembly(compiled) if ptx else target.emit_object(compiled)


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


class Code:
    def __init__(self, program, tm):
        self.p = program
        self.module = ir.Module()
        self.module.triple = tm.triple
        self.module.data_layout = str(tm.target_data)
        self.nv = tm.triple.startswith("nvptx")
        self.contract = ("contract",) if self.nv else ()  # FMA without reassociation.
        self.strings = {}
        self.globals = {}
        self.layout = layouts(program.records)
        self.types = {I32: i32, F32: fp, BOOL: i1, VOID: void, STRING: ptr}
        for name, fields in program.records.items():
            self.types[Type(name)] = ir.LiteralStructType([self.types[t] for t in fields.values()])

    def type(self, kind):
        return ptr if kind.array else self.types[kind]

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
        self.ctx = None if self.nv else fn.args[0]
        self.entry = ir.IRBuilder(fn.append_basic_block("entry"))
        self.b = ir.IRBuilder(fn.append_basic_block("body"))
        if not self.nv:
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
            idx = list(self.p.records[obj.type.name]).index(node.name)
            return self.b.gep(self.address(obj), [zero, i32(idx)])
        return self.slots[node.name]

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
        idx = self.expr(index)
        field = list(self.p.records[kind.name]).index(node.name) if node.name else None
        if self.kernel:
            base = b.bitcast(self.slices[a.name][0], self.type(kind).as_pointer())
            dest = b.gep(base, [idx] if field is None else [idx, i32(field)])
            if rhs:
                return b.store(self.expr(rhs[0]), dest)
            return b.load(dest)
        offset = self.layout[kind].offsets[field] if field is not None else 0
        ty = rhs[0].type if rhs else kind
        tmp = self.entry.alloca(self.type(ty))
        if rhs:
            b.store(self.expr(rhs[0]), tmp)
        self.rt("access", void, self.expr(a), idx, i32(offset), i32(self.layout[ty].size),
                b.bitcast(tmp, ptr), i32(int(bool(rhs))), self.origin(node))
        if not rhs:
            return b.load(tmp)

    def valid(self, node):
        b = self.b
        if node.op == "valid":
            index, size = map(self.expr, node.args[-2:])
            ok = b.icmp_unsigned("<", index, size)
        elif node.op == "claim":
            old, index = map(self.expr, node.args[-2:])
            me = b.add(self.lane, one)
            ok = b.or_(b.icmp_signed("==",old,zero), b.icmp_signed("==",old,me))
            size = b.sub(old,one)
        else:
            owner, sub = node.args[-2:]
            index = self.expr(sub)
            address = b.gep(b.bitcast(self.slices[owner.name][0], i32.as_pointer()), [index])
            me = b.add(self.lane, one)
            if node.op == "owned":
                return b.icmp_signed("==", b.atomic_rmw("add",address,zero,"monotonic"), me)
            return b.extract_value(b.cmpxchg(address, zero, me, "monotonic"), 0)
        with b.if_then(b.not_(ok), likely=False):
            if self.nv:
                buf = b.bitcast(self.slices[node.args[0].name][0], i32.as_pointer())
                old = b.extract_value(b.cmpxchg(buf, zero, one if node.op=="valid" else i32(3), "monotonic"), 0)
                with b.if_then(b.icmp_signed("==", old, zero)):
                    for k, v in enumerate((i32(int(node.name)), index, size, self.lane, self.ticket, i32(-1)), 2):
                        b.store(v, b.gep(buf, [i32(k)]))
            else:
                self.rt("bounds" if node.op=="valid" else "collision", void, index, size, i32(int(node.name)), self.lane)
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
        if op == "slot":
            return self.rt("slot", ptr) if node.type.array else ir.Constant(ty, None)
        if op == "literal":
            if ty == ptr:
                return self.string(name)
            if ty == fp:
                return fp(float(name.rstrip("fF")))
            return ty(int(name=="true") if ty==i1 else int(name))
        if op in ("var", "global", "builtin_var"):
            value = self.var(name)
            return self.call("vg_chars", ptr, value) if node.type == STRING else value
        if op == "member":
            return b.extract_value(self.expr(a[0]), list(self.p.records[a[0].type.name]).index(name))
        if op in ("allocate", "bounded"):
            alloc = a[0] if op == "bounded" else node
            return self.allocate(node.type, self.expr(alloc.args[0]), op=="bounded", self.origin(alloc))
        if op == "length":
            return self.length(a[0])
        if op == "capacity":
            return self.call("vg_capacity", i32, self.expr(a[0]))
        if op in ("load", "store"):
            return self.access(node)
        if op == "share":
            return self.rt("share", ptr, self.expr(a[0]))
        if op in ("valid", "claim", "reserve", "owned"):
            return self.valid(node)
        if op == "%":
            return b.srem(*map(self.expr, a))
        if op == "sequence":
            for stmt in node.body:
                self.stmt(stmt)
            return self.expr(a[0])
        if op == "select":
            return self.choose(b, self.expr(a[0]), lambda: self.expr(a[1]), lambda: self.expr(a[2]))
        if op == "call":
            return self.invoke(node)
        args = [self.expr(x) for x in a]
        if op == "builtin":
            if name == "nextFrame":
                return b.icmp_signed("!=", self.rt("next", i32), zero)
            if name in ("deltaTime", "seconds"):
                return self.rt("clock", fp, i32(int(name=="deltaTime")))
            if name == "exp" and self.nv:
                args[0] = b.fmul(args[0], fp(1.4426950408889634))
                return self.call("llvm.nvvm.ex2.approx.f", fp, *args)
            return self.call("llvm."+("fabs" if name=="abs" else name)+".f32", fp, *args)
        if op == "construct" and node.type.name in self.p.records:
            value = ty(None)
            for j, item in enumerate(args):
                value = b.insert_value(value, item, j)
            return value
        if op in ("cast", "construct"):
            return self.cast(args[0], ty)
        if op == "neg":
            return b.fneg(args[0]) if ty == fp else b.neg(args[0])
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
            flags = self.contract if ty == fp and op != "/" else ()
            return ops["+-*/".index(op)](*args, flags=flags)
        raise ValueError(diagnostic("E0102", f"Unsupported native operation {op}", node.site))

    def allocate(self, kind, n, bounded, site=null):
        return self.rt("alloc", ptr, n, i32(self.layout[kind.element].size), i32(int(bounded)), site)

    def external(self, name, fn, args):
        native = [self.rt("begin", ptr, self.string(name))]
        for actual, p, mode in zip(args, fn.params, fn.external):
            if mode:
                native += [self.rt("borrow", ptr, actual, i32(int(p.type.element==F32)),
                                   i32(int(mode!="write")), i32(int(mode!="read"))),
                           self.rt("length", i32, actual)]
            else:
                native.append(actual)
        if fn.result != VOID:
            dest = self.entry.alloca(self.type(fn.result))
            self.b.store(dest.type.pointee(None), dest)
            native.append(dest)
        status = self.call("vg_ext_"+name, i32, *native)
        text = fn.result == STRING
        result = self.rt("end", ptr, status, self.b.load(dest) if text else null, i32(int(text)))
        if fn.result != VOID:
            return result if text else self.b.load(dest)

    def invoke(self, node):
        name = node.name
        fn = self.p.functions.get(name)
        args = [self.address(x) if fn and not x.type.array and fn.params[i].name in fn.writable
                else self.expr(x) for i,x in enumerate(node.args)]
        if name == "print":
            kind = node.args[0].type
            if kind == BOOL:
                kind, args = I32, [self.cast(args[0], i32)]
            return self.rt("print_"+kind.name, void, *args)
        if self.kernel:
            # GPU helpers are inlined so their captured globals share the kernel ABI.
            outer = self.slots
            self.slots = outer.copy()
            for p, v in zip(fn.params, args):
                self.local(p.name, v)
            for stmt in fn.body[:-1]:
                self.stmt(stmt)
            result = self.expr(fn.body[-1].args[0])
            self.slots = outer
            return result
        if node.site:
            self.rt("enter", void, self.string(node.site.label()))
        if fn.external is not None:
            result = self.external(name, fn, args)
        else:
            result = self.b.call(self.module.globals["fn."+name], [self.ctx, *args])
        if node.site:
            self.rt("leave", void)
        return result

    def scope(self, body):
        # Locals declared inside an iteration die before the next iteration.
        saved = self.slots.copy()
        scoped = not self.kernel and any(n.op in ("allocate","share","slot") or n.type == STRING or
                                         (n.op == "call" and n.type.array) for s in body for n in s.walk())
        if scoped:
            mark = self.rt("mark", i32)
        for stmt in body:
            self.stmt(stmt)
            if self.b.block.is_terminated:
                break
        if scoped and not self.b.block.is_terminated:
            self.rt("release", void, mark, null)
        self.slots = saved

    def loop(self, test, body):
        b = self.b
        cond, work, done = (b.append_basic_block() for _ in range(3))
        b.branch(cond)
        b.position_at_end(cond)
        b.cbranch(test(), work, done)
        b.position_at_end(work)
        body()
        if not b.block.is_terminated:
            b.branch(cond)
        b.position_at_end(done)

    def stmt(self, s):
        b, op, args = self.b, s.op, s.args
        if op == "let":
            self.local(args[0].name, self.expr(args[1]), args[0].type)
        elif op == "assign" and args[0].type == STRING:
            self.call("vg_assign", void, self.var(args[0].name), self.expr(args[1]))
        elif op == "assign" and args[0].type.array:
            self.call("vg_rebind", void, self.expr(args[0]), self.expr(args[1]))
        elif op == "assign":
            b.store(self.expr(args[1]), self.address(args[0]))
        elif op == "block":
            self.scope(s.body)
        elif op == "if":
            with b.if_then(self.expr(args[0])):
                self.scope(s.body)
        elif op in ("for","while"):
            def iteration():
                self.scope(s.body)
                if op=="for" and not b.block.is_terminated:
                    self.stmt(args[2])
            if op=="for":
                self.stmt(args[0])
            test = args[1 if op=="for" else 0]
            def condition():
                if self.kernel or not any(x.op == "call" for x in test.walk()):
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
                raise ValueError(diagnostic("E0102", "Unsupported early return in GPU helper", s.site))
            self.rt("release", void, self.mark, value if value.type==ptr else null)
            b.ret(value)
        elif op == "publish":
            n = self.expr(args[-1])
            for arr in args[:-1]:
                b.store(n, b.bitcast(self.slices[arr.name][1], i32.as_pointer()))
        else:
            self.expr(s)

    def host(self, device):
        for name, (kind, _) in self.p.arrays.items():
            self.global_var(name, kind)
        for name, value in self.p.values.items():
            self.global_var(name, value.type)
        functions = {name: fn for name, fn in self.p.functions.items()
                     if (fn.entry or fn.stage=="cpu") and fn.external is None}
        for name, fn in functions.items():
            params = [self.type(p.type).as_pointer() if p.name in fn.writable and not p.type.array
                      else self.type(p.type) for p in fn.params]
            ty = ir.FunctionType(self.type(fn.result), [ptr, *params])
            ir.Function(self.module, ty, "fn."+name).linkage = "internal"
        for name, fn in functions.items():
            func = self.module.globals["fn."+name]
            self.start(func)
            if not fn.entry:
                self.mark = self.rt("mark", i32)
            for p, arg in zip(fn.params, func.args[1:]):
                if p.name in fn.writable and not p.type.array:
                    self.slots[p.name] = arg
                else:
                    self.local(p.name, arg, p.type)
            if fn.entry:
                for idx, batch in enumerate(self.p.plan):
                    if batch.function == name:
                        self.dispatch(device, idx, batch, fn)
            else:
                for stmt in fn.body:
                    self.stmt(stmt)
                    if self.b.block.is_terminated:
                        break
                if not self.b.block.is_terminated:
                    self.rt("release", void, self.mark, null)
            self.finish()

        self.start(ir.Function(self.module, ir.FunctionType(void,[ptr]), "vg_entry"))
        for name, value in self.p.values.items():
            self.b.store(self.expr(value), self.globals[name])
        for name, (kind, n) in self.p.arrays.items():
            handle = self.allocate(kind, i32(n), name in self.p.dynamic)
            self.b.store(handle, self.globals[name])
        if self.p.sites:
            rows = [self.string(s) for s in self.p.sites]
            table = constant(self.module, "sites", ir.Constant(ir.ArrayType(ptr,len(rows)), rows))
            self.rt("sites", void, table.gep([zero,zero]), i32(len(rows)),
                    self.var(self.p.fault.name) if self.p.fault else null)
        self.b.call(self.module.globals["fn.main"], [self.ctx])
        self.finish()

    def global_var(self, name, kind):
        g = ir.GlobalVariable(self.module, self.type(kind), "g."+name)
        g.linkage = "internal"
        g.initializer = g.type.pointee(None)
        self.globals[name] = g

    def dispatch(self, device, number, batch, fn):
        b = self.b
        loop, = batch.loops
        access, = batch.accesses
        site = self.origin(loop)
        warp = loop.name == "warp_sum"
        count, direct, checks, out = dispatch_shape(self.p, batch)
        n = self.expr(count) if count else zero
        lengths = {}
        if direct is not None:
            self.rt("range", void, n, i32(2147483647), zero, site)
            for key in direct:
                src = batch.versions[key][0] if key in batch.versions else key
                lengths[key] = self.rt("length", i32, self.var(src))
                self.rt("range", void, n, lengths[key], zero, site)
        if batch.versions or batch.owners:
            mark = self.rt("mark", i32)
        for key, kind, mode in batch.arrays:
            if key in batch.versions:
                prev, preserve = batch.versions[key]
                if preserve is None:
                    size = lengths.get(key) or self.call("vg_capacity", i32, self.var(prev))
                    copy = b.zext(b.icmp_signed("!=", n, size), i32)
                else:
                    copy = i32(int(preserve))
                self.local(key, self.rt("successor", ptr, self.var(prev), copy))
            elif key in batch.owners:
                capacity = self.call("vg_capacity", i32, self.var(batch.owners[key]))
                if key in batch.sparse_keys:
                    keys = self.call("vg_capacity", i32, self.var(batch.sparse_keys[key]))
                    capacity = b.select(b.icmp_unsigned("<=", keys, b.lshr(capacity, one)),
                                        b.add(keys, keys), capacity)
                self.local(key, self.allocate(kind, capacity, False))
        for key, kind, mode in batch.arrays:
            if "write" in mode and key not in batch.versions and key not in batch.owners:
                whole = (mode == "write" and key in access.writes_each and
                         not any(t == kind and "read" in other for _,t,other in batch.arrays))
                self.rt("edit", void, self.var(key), n if whole else i32(-1))
        for size in checks:
            self.rt("range", void, n, self.expr(size), one, site)
        if out is not None:
            self.rt("range", void, n, self.call("vg_capacity", i32, self.var(out.name)), zero, site)

        for (a, other), (limit, msg, origin) in access.conflicts.items():
            alias = b.icmp_unsigned("==", self.var(a), self.var(other))
            with b.if_then(b.and_(alias, b.icmp_signed(">=", n, i32(limit)))):
                self.rt("conflict", void, self.string("VG E0203  "+msg),
                        self.string(origin.show()) if origin else site)
        outputs = [self.var(k) for k, _, mode in batch.arrays if "write" in mode and k not in self.p.count_only]
        for j, dst in enumerate(outputs):
            for prev in outputs[:j]:
                with b.if_then(b.icmp_unsigned("==", dst, prev)):
                    self.rt("conflict", void, self.string("VG E0203  Array arguments have overlapping outputs"), site)

        _, scalars, checked = captures(self.p, fn, loop)
        actuals = [n]
        for key, _, mode in batch.arrays:
            handle = self.var(key)
            address = null if mode=="size" or key in self.p.count_only else self.rt("address",ptr,handle,zero)
            actuals.extend([address, self.rt("address", ptr, handle, one), self.call("vg_capacity",i32,handle)])
        actuals.extend(self.var(k) for k in scalars)
        if device.nv and checked:
            actuals.append(self.rt("ticket", i32))
        elif not device.nv:
            actuals.insert(0, self.ctx)
        func = device.body(number, loop, batch.arrays, scalars, checked, actuals)
        if device.nv:
            args = self.entry.alloca(ptr, size=i32(len(actuals)))
            for i, value in enumerate(actuals):
                slot = self.entry.alloca(value.type)
                b.store(value, slot)
                b.store(b.bitcast(slot, ptr), b.gep(args, [i32(i)]))
            lanes = n if loop.op=="parallel" else i32(32*warps(self.p,loop)) if warp else one
            self.rt("launch", void, i32(number), lanes, args)
        else:
            b.call(func, actuals)
        if out is not None:
            self.rt("publish", void, self.var(out.name), n)
        for key, (prev, _) in batch.versions.items():
            self.call("vg_commit", void, self.var(prev), self.var(key))
        if batch.versions or batch.owners:
            self.rt("release", void, mark, null)

    def body(self, number, loop, arrays, scalars, checked, actuals):
        func = ir.Function(self.module, ir.FunctionType(void, [v.type for v in actuals]), "kernel"+str(number))
        if self.nv:
            func.calling_convention = "ptx_kernel"
        else:
            func.linkage = "internal"
        self.start(func, True)
        # Only publish can change a live extent within a dispatch.
        self.stable_lengths = not any(n.op == "publish" for n in loop.walk())
        self.lengths = {}
        args = iter(func.args if self.nv else func.args[1:])
        n = next(args)
        for name, _, _ in arrays:
            self.slices[name] = next(args), next(args), next(args)
        for name in scalars:
            self.local(name, next(args))
        if checked and self.nv:
            self.ticket = next(args)

        b = self.b
        index = loop.args[0]
        warp = loop.name=="warp_sum"
        if self.nv and (loop.op=="parallel" or warp):
            def reg(name):
                return self.call("llvm.nvvm.read.ptx.sreg."+name+".x", i32)
            start = b.add(reg("tid"), b.mul(reg("ctaid"), reg("ntid")))
        else:
            start = zero
        cursor = self.local(index.name, start)
        if self.nv and loop.op=="parallel":
            with b.if_then(b.icmp_unsigned("<", start, n)):
                self.lane = start
                self.scope(loop.body)
        else:
            reduce = loop.op in ("reduce", "scan")
            if reduce:
                dst, _, term = loop.body[-1].args
                ty = self.type(term.type)
                acc = self.entry.alloca(ty)
                b.store(ty(None), acc)
                output = b.bitcast(self.slices[dst.name][0], ty.as_pointer())
            if warp:
                n = self.expr(loop.args[1])
            step = i32(32*warps(self.p, loop)) if warp else one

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
                        value = b.fadd(v, prev, flags=self.contract) if ty == fp else b.add(v, prev)
                    b.store(value, acc)
                    if loop.op=="scan":
                        b.store(value, b.gep(output,[self.lane]))
                else:
                    self.scope(loop.body)
                b.store(b.add(self.lane, step),cursor)

            self.loop(lambda: b.icmp_unsigned("<", b.load(cursor), n), iteration)
            if warp:
                v = b.load(acc)
                for delta in (16,8,4,2,1):
                    v = b.add(v,self.call("llvm.nvvm.shfl.sync.down.i32",i32,i32(-1),v,i32(delta),i32(31)))
                with b.if_then(b.icmp_signed("==",b.and_(start,i32(31)),zero)):
                    b.store(v, b.gep(output,[b.lshr(start,i32(5))]))
            elif loop.op=="reduce":
                b.store(b.load(acc), output)
        self.finish()
        return func


def compile_object(program, uses_args):
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    cuda = program.target == "cuda" and bool(program.plan)
    cpu = machine(False)
    gpu = machine(True) if cuda else cpu
    host, device = Code(program, cpu), Code(program, gpu)
    if not cuda:
        device.module = host.module
    host.host(device)
    constant(host.module, "usesArguments", i32(int(uses_args)), private=False)
    if cuda:
        ptx = emit(device.module, gpu, True)
        constant(host.module, "vg_ptx", data(ptx), private=False)
    return emit(host.module, cpu)
