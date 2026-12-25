"""Logical array slots, call-duration borrows and parallel versions."""
from dataclasses import dataclass, replace
from itertools import chain

from .ir import BOOL, I32, PARTS, VOID, Op, attachments, branches, diagnostic, inspect, step_first, updates
from .access import affine, fault_buffer, overwrites
from .disjoint import disjoint
from .shapes import axes, shape
from .streams import substitute


def borrow_error(message, site):
    raise ValueError(diagnostic("E0103", message, site))


def location(value):
    if value.op in ("var", "mesh"):
        return (value.name,)
    if value.op == "member" and (base := location(value.args[0])):
        return (*base, value.name)
    if value.op in PARTS:
        return location(value.args[0])
    return ()


def places(value):
    """Where an array or CPU record comes from if it is passed without a copy."""
    if value.op == "select":
        return places(value.args[1]) + places(value.args[2])
    return [key] if (key := location(value)) else []


def overlaps(a, b):
    return a and b and a[:len(b)] == b[:len(a)]


def together(a, b):
    """Do these places meet in any case? Parts of one image can differ in a layer or a level. The call compares
    the numbers that are not literals."""
    def numbers(value):
        found = {}
        while value.op in PARTS:
            found[value.op], value = value.args[::-1]
        return found
    a, b = numbers(a), numbers(b)
    return all(a[axis].op == b[axis].op == "literal" and a[axis].name == b[axis].name for axis in a.keys() & b.keys())


@dataclass(frozen=True, eq=False)
class Call:
    """A call in the source, with what the callee uses: names of global arrays and further calls."""
    name: str
    args: tuple
    site: object
    uses: list


def reached(uses):
    """The global arrays and calls that a body uses, directly or through its calls."""
    found = {}
    def visit(uses):
        for use in uses:
            if use not in found:
                found[use] = None
                if isinstance(use, Call):
                    visit(use.uses)
    visit(uses)
    return found


def check_recursion(parser):
    """Shaders have no stack."""
    for name, uses in parser.body_uses.items():
        for call in reached(uses) if parser.signatures[name][0] == "gpu" else ():
            if isinstance(call, Call) and call.uses is uses:
                raise ValueError(diagnostic("E0101", f"Recursive GPU helper {name}", call.site))


def check_borrows(parser, functions):
    """A call borrows its writable arguments while its body runs."""
    def writes(name, args):
        modes = parser.externals.get(name)
        for j, (p, a) in enumerate(zip(parser.signatures[name][1], args)):
            if p.name in parser.writable[name] or modes and "write" in modes[j]:
                yield a

    for call in reached(chain(*parser.body_uses.values())):
        if not isinstance(call, Call):
            continue
        name, args, site = call.name, call.args, call.site
        active = []
        for place in writes(name, args):
            if not (key := location(place)):
                borrow_error(f"{name}: expected a writable array variable or field", site)
            if name not in parser.externals:
                if any(overlaps(key, location(other)) and together(place, other) for other in active):
                    borrow_error(f"{name}: overlapping writable borrows of {'.'.join(key)}", site)
                if key[0] in reached(call.uses):
                    borrow_error(f"{name}: also accesses borrowed global {key[0]}", site)
            active.append(place)
        saved = []
        for p, a in zip(parser.signatures[name][1], args):
            if saved:
                for node in a.walk():
                    if node.op == "call" and node.name in parser.signatures:
                        modified = [*map(location, writes(node.name, node.args))]
                        modified.extend((g,) for g in changes(node.name, functions)
                                        if g in reached(parser.body_uses[node.name]))
                        if any(overlaps(x, y) for x in saved for y in modified):
                            borrow_error(f"{name}: later argument may modify an earlier array value, "
                                         "save the inner result first", site)
            if (p.type.value or p.type.name in parser.state) and p.name not in parser.writable[name]:
                saved.extend(places(a))
    for name, reader, written, site in parser.reads:
        fn = functions[reader]
        params = {p.name for p in fn.params}
        for key, mode in inspect(Op("call", args=fn.params, name=reader), functions).uses.items():
            if key in written and (mode != "size" or written[key]) and key not in params:
                borrow_error(f"{name}: writes {key} before its last call of {reader}, which reads it. "
                             "Pass an array with the results of the stream", site)


def bind_values(parser, functions):
    # CPU state records never become device layouts. Give each field its own slot.
    slots = {}
    def fields(kind, prefix):
        return tuple(parser.temporary(prefix + "_" + k, None, t)
                     for k, t in parser.state[kind.name].items())

    def variables(x):
        if x.type.name not in parser.state:
            return (x,)
        if x not in slots:
            slots[x] = fields(x.type, x.name)
        return slots[x]

    def parts(x, before):
        if x.type.name not in parser.state:
            return (rewrite(x),)
        if x.op == "var":
            return variables(x)
        if x.op == "sequence":
            before.extend(block(x.body))
            return parts(x.args[0], before)
        result = fields(x.type, "vgField")
        before.extend(initialize(result, x))
        return result

    def initialize(dst, src):
        # Output slots belong to the caller. A return assigns values to them
        # before leaving the callee, including on an early return.
        if src.op in ("call", "select"):
            for var in dst:
                yield Op("let", args=(var, Op("slot", var.type)))
            if src.op == "call":
                yield rewrite(src, dst)
            else:
                test, yes, no = src.args
                pred = parser.temporary("vgTest", None, BOOL)
                yield Op("let", args=(pred, rewrite(test)))
                other = Op("==", BOOL, (pred, Op("literal", BOOL, name="false")))
                for cond, arm in ((pred, yes), (other, no)):
                    yield Op("if", args=(cond,), body=tuple(assign(dst, arm)))
            return
        if src.op == "construct":
            values = map(rewrite, src.args)
        else:
            before = []
            values = parts(src, before)
            yield from before
        for pair in zip(dst, values):
            yield Op("let", args=pair, site=src.site)

    def assign(dst, src):
        # Materialize a constructor or call once, before replacing any field.
        before = []
        values = parts(src, before)
        yield from before
        for pair in zip(dst, values):
            yield Op("assign", args=pair, site=src.site)

    def rewrite(x, output=()):
        before = []
        if x.op == "member" and x.args[0].type.name in parser.state:
            base, = x.args
            value = parts(base, before)[list(parser.state[base.type.name]).index(x.name)]
        elif x.op == "call":
            args = tuple(y for a in x.args for y in parts(a, before))
            value = replace(x, args=args + output, type=VOID if output else x.type)
        elif x.args or x.body:
            value = replace(x, args=tuple(map(rewrite, x.args)), body=tuple(block(x.body)))
        else:
            return x
        return Op("sequence", value.type, (value,), body=tuple(before)) if before else value

    def block(body):
        for s in body:
            if s.op in ("let", "assign") and s.args[0].type.name in parser.state:
                dst, src = s.args
                yield from (initialize if s.op == "let" else assign)(variables(dst), src)
            elif s.op == "return" and outputs:
                src, = s.args
                # These private slots cannot be observed by the source expression.
                if src.op == "call":
                    yield rewrite(src, outputs)
                elif src.op == "construct":
                    for dst, arg in zip(outputs, src.args):
                        yield Op("assign", args=(dst, rewrite(arg)), site=s.site)
                else:
                    yield from assign(outputs, src)
                yield replace(s, args=())
            elif s.op == "for" and any(a.op in ("let", "assign") and a.args[0].type.name in parser.state
                                        for a in (s.args[0], s.args[2])):
                # A fieldwise binding needs multiple statements in the loop header.
                init, test, step = s.args
                loop = Op("while", args=(rewrite(test),), body=tuple(block((*step_first(s.body, step), step))),
                          site=s.site)
                yield Op("if", args=(Op("literal", BOOL, name="true"),), body=(*block((init,)), loop))
            elif s.type.name in parser.state:
                yield from initialize(fields(s.type, "vgUnused"), s)
            else:
                yield rewrite(s)

    state_params = set()
    for name, fn in functions.items():
        if parser.state and fn.stage == "cpu" and fn.external is None:
            outputs = fields(fn.result, "vgResult") if fn.result.name in parser.state else ()
            params = tuple(x for p in fn.params for x in variables(p))
            state_params.update(x for p in fn.params if p.type.name in parser.state for x in variables(p))
            writable = {x.name for p in fn.params if p.name in fn.writable for x in variables(p)}
            writable.update(x.name for x in outputs)
            functions[name] = replace(fn, params=params + outputs, writable=frozenset(writable),
                                      result=VOID if outputs else fn.result, body=tuple(block(fn.body)))
    for name, fn in functions.items():
        readonly = {p.name for p in fn.params if p.type.value or p in state_params} - fn.writable
        if not readonly:
            continue
        for stmt in fn.body:
            for x in stmt.walk():
                if x.op in ("store", "merge", "map", "scan", "filter", "assign", "clear"):
                    written = [x.args[0]]
                elif x.op == "vertices" and updates(x):
                    written = [x.args[1]]
                elif x.op == "coverage":
                    written = [t for t, use in zip(attachments(x), x.args[3:]) if use.op != "in"]
                elif x.op == "call" and x.name in functions:
                    callee = functions[x.name]
                    written = [a for i,(p,a) in enumerate(zip(callee.params,x.args))
                               if p.name in callee.writable or callee.external and "write" in callee.external[i]]
                else:
                    continue
                for a in written:
                    if (key := location(a)) and key[0] in readonly:
                        borrow_error(f"{name}: {key[-1]} is read-only, mark the parameter and argument with &",
                                     x.site or stmt.site)


def changes(name, functions):
    if name in functions:
        for stmt in functions[name].body:
            for key, mode in inspect(stmt, functions).uses.items():
                if "write" in mode:
                    yield key.removesuffix(".vertices")


def captured_reads(program, call):
    """Exclude the caller's own argument expressions, whose loads are already visible."""
    if call.op != "call" or call.name not in program.functions:
        return set()
    params = program.functions[call.name].params
    args = tuple(a if p.type.resource else p for p,a in zip(params, call.args))
    return {k for k,mode in program.effects(replace(call, args=args)).items() if "read" in mode}


def share_values(program):
    """Preserve earlier values only where a second observable binding is formed."""
    def pointwise(fn):
        # One image cannot be fetched and written in the same layout, so it always needs a second version.
        if (not fn.entry or len(fn.body) != 1 or fn.body[0].op != "parallel"
                or any(p.type.image for p in fn.params)):
            return False
        loop, = fn.body
        # The only store terminates the lane. Every source is read before it.
        return (bool(loop.body) and loop.body[-1].op == "store"
                and not any(n.op == "store" for s in loop.body[:-1] for n in s.walk())
                and not any(captured_reads(program,n) for n in loop.walk())
                and all(n.args[1] == loop.args[0] for n in loop.walk() if n.op in ("load", "store")))

    def share(x):
        if x.op == "select":
            test, yes, no = x.args
            return replace(x, args=(test, share(yes), share(no)))
        if x.op == "sequence":
            return replace(x, args=tuple(map(share, x.args)))
        if x.op in ("var", "mesh", *PARTS):
            return Op("share", x.type, (x,), site=x.site)
        return x

    def named(x, before):
        """A part points to the handle of its image, so both need a name."""
        if x.op == "var":
            return x
        if x.op in PARTS:
            x = replace(x, args=(named(x.args[0], before), x.args[1]))
        var = program.temporary("vgPart", None, x.type)
        before.append(Op("let", args=(var, x)))
        return var

    def place(x, changed):
        """Name the parts among the operands once all others are known. What a call reads must stay as it is."""
        if not any(a.op in PARTS for a in x.args):
            return x
        before, args = [], list(x.args)
        for i, a in enumerate(args):
            if a.op not in PARTS and any(n.op == "call" for n in a.walk()):
                args[i] = program.temporary("vgArg", None, a.type)
                before.append(Op("let", args=(args[i], a)))
        args = [named(a, before) if a.op in PARTS else a for a in args]
        for i, a in enumerate(x.args):
            others = [j for j in changed if a.op in PARTS and x.args[j].op in PARTS and location(a) == location(x.args[j])]
            if i not in changed:
                before += (Op("apart", args=(args[i], args[j])) for j in others)
            else:
                before += (Op("distinct", args=(args[i], args[j]), site=x.site) for j in others if j < i)
        return Op("sequence", x.type, (replace(x, args=tuple(args)),), body=tuple(before))

    def rewrite(x):
        if not (x.args or x.body):
            return x
        args = list(map(rewrite, x.args))
        if x.op in ("let", "assign", "return") and args[-1].type.value:
            copied = x.op == "assign" and args[0].op in PARTS
            if not copied and (x.op != "return" or args[-1].name not in allocated):
                args[-1] = share(args[-1])
        if x.op in ("reshape", "build"):
            # C++ copies the chosen handle, so the callee can only mark that copy.
            args = [share(a) if a.op == "select" and a.type.array else a for a in args]
        if x.op == "call" and x.name in program.functions:
            fn = program.functions[x.name]
            changed = [i for i, p in enumerate(fn.params) if p.name in fn.writable]
            if fn.external is None:
                borrowed = set() if pointwise(fn) else {location(args[i])[0] for i in changed if location(args[i])}
                parts = {location(args[i])[0] for i in changed if args[i].op in PARTS}
                for i, (p,a) in enumerate(zip(fn.params, args)):
                    # Two parts may meet. The launch compares their numbers.
                    kept = borrowed - parts if a.op in PARTS else borrowed
                    if p.type.value and p.name not in fn.writable and (fn.stage == "cpu" and a.op == "select" or any(
                            v.name in kept or v.name in globals_written[x.name] for v in a.walk() if v.type.value)):
                        args[i] = share(a)
        x = replace(x, args=tuple(args), body=tuple(map(rewrite, x.body)))
        if x.op == "call" and x.name in program.functions:
            return place(x, changed)
        return place(x, ()) if x.op in ("assign", "clear") else x

    def unshare(body):
        """Let a copy own the storage when the source is replaced before its next use."""
        for i, stmt in enumerate(body):
            yield replace(stmt, body=tuple(unshare(stmt.body)))
            if stmt.op not in ("let", "assign"):
                continue
            for v in dict.fromkeys(n.args[0] for n in stmt.walk() if n.op in ("share", "reshape")):
                use = next((s for s in body[i+1:] if any(
                    n == v or n.op in ("return", "break", "continue") for n in s.walk())), None)
                if (v.op == "var" and v.name not in program.arrays and use and use.op == "assign"
                        and use.args[0] == v and v not in use.args[1].walk()):
                    yield Op("unshare", args=(v,))

    globals_written = {k: set(changes(k, program.functions)) & (program.arrays.keys() | program.meshes) -
                       {p.name for p in f.params} for k,f in program.functions.items()}
    for name, fn in program.functions.items():
        if fn.stage == "cpu":
            allocated = {n.args[0].name for s in fn.body for n in s.walk()
                         if n.op == "let" and n.args[1].op in ("allocate", "build")}
            program.functions[name] = replace(fn, body=tuple(unshare(tuple(map(rewrite, fn.body)))))


def guarded_updates(stores, loads):
    """All reads occur after claiming their own store's destination."""
    return len(loads) == sum(n.op == "load" and n.args == s.args[:2]
                             for s in stores for n in s.args[-1].walk())


def reserve_writer(program, owner, index, sparse):
    if not sparse:
        return (), Op("reserve", I32, (owner, index))
    # One immutable key per lane. A slot stores lane+1, so a collision can
    # compare the actual key without publishing a second word. Either every
    # valid key fits directly or there are at least twice as many slots as lanes.
    keys = index.args[0]
    size = Op("length", I32, (owner,))
    slot = program.temporary("vgSlot", None, I32)
    old = program.temporary("vgWriter", None, I32)
    zero, one = (Op("literal", I32, name=s) for s in ("0", "1"))
    first = Op("select", I32, (Op("<", BOOL, (index, size)), index, Op("%", I32, (index, size), "natural")))
    reserve = Op("reserve", I32, (owner, slot))
    other = Op("load", I32, (keys, Op("-", I32, (old, one))))
    retry = Op("select", BOOL, (Op("==", BOOL, (old, zero)), Op("literal", BOOL, name="false"),
                                Op("!=", BOOL, (other, index))))
    step = Op("+", I32, (slot, one))
    advance = Op("select", I32, (Op("==", BOOL, (step, size)), zero, step))
    return (Op("let", args=(slot, first)), Op("let", args=(old, reserve)),
            Op("while", args=(retry,), body=(Op("assign", args=(slot, advance)),
                                             Op("assign", args=(old, reserve))))), old


def covers(program, name, count, a):
    """Does this range visit every element? None lets the host compare the sides before the launch."""
    if count.op in ("indirect", "device_length"):
        return count.op == "indirect" and count.name == a.name  # Never read back a count just for this.
    fixed = program.fixed(name)
    known = program.shapes.get(a.name, fixed[a.name][1:]) if a.name in fixed else ()
    sides = [n == side or (int(n.name) == known[k] if known and n.op == "literal" else None)
             for k, (n, side) in enumerate(zip(axes(count), axes(shape(a))))]
    return False if False in sides else None if None in sides else True


def version_loop(program, batch, loop, access, scope):
    """Read the entry version. Only cross-lane reads require a second buffer."""
    lane, count = loop.args[:2]
    if count.op == "literal" and int(count.name) <= 1 and not access.samples:
        return loop, access
    nodes = [x for s in loop.body for x in s.walk()]
    writes = {}
    reads = {}
    for x in nodes:
        if x.op in ("store", "merge"):
            writes.setdefault(x.args[0], []).append(x)
        elif x.op == "call":
            reads[x] = captured_reads(program, x)
    steady = {n.args[0] for n in nodes if n.op == "load" and access.uses.get(n.args[0].name) == "read"}
    outputs, owners, prefix = {}, {}, []
    for a, stores in writes.items():
        direct = all(affine(n.args[1],lane) == (1,0) for n in stores)
        loads = [n for n in nodes if n.op == "load" and n.args[0] == a]
        captured = a.name in access.samples or any(a.name in names for names in reads.values())
        # The library proves that a compaction gives every kept element a place of its own.
        separate = direct or loop.name == "compact" or disjoint(loop, a, steady, False)
        inplace = not captured and (not loads or guarded_updates(stores, loads)
                                    or separate and disjoint(loop, a, steady, True))
        if not direct and stores[0].op == "store":
            # A single final store cannot be read back in the same lane.
            readback = not inplace and not (len(stores) == 1 and stores[0] is loop.body[-1])
            checked = len(stores) == 1 and (a.name, a.name) in access.conflicts
            if readback or not checked and not separate:
                owner = owners[a] = program.temporary("vgWriter_" + a.name, None)
                scope[owner.name] = owner.type
                batch.owners[owner.name] = a.name
                key = stores[0].args[1]
                if (inplace and len(stores) == 1 and key.op == "load" and key.args[1] == lane
                        and key.args[0] not in writes and count == Op("length", I32, (key.args[0],))
                        and not any(n.op in ("for", "while") for n in nodes)):
                    batch.sparse_keys[owner.name] = key.args[0].name
        if inplace:
            continue
        output = outputs[a] = program.temporary("vgNext_" + a.name, None, a.type)
        scope[output.name] = a.type
        whole = overwrites(loop, a, [call for call, names in reads.items() if a.name in names])
        full = direct and covers(program, batch.function, count, a)
        if full is not False and not whole:
            # A conditional or field store needs the old element in this
            # lane. A guarded user loop may legally run past the array.
            seed = Op("store", args=(output,lane,Op("load",a.type.element,(a,lane))))
            if not full:
                # Vulkan length binding ran before version lowering.
                packet = program.packets(batch.function).get(a)
                size = Op("device_length", I32, (packet,)) if packet else shape(a)
                for i, n in zip(axes(lane), axes(size)):
                    seed = Op("if", args=(Op("<", BOOL, (i, n)),), body=(seed,))
            prefix.append(seed)
        batch.versions[output.name] = a.name, None if full is None else not full

    if not outputs and not owners:
        return loop, access
    # In a lane, subsequent reads must see its own writes. An owner query
    # distinguishes these from writes by other lanes at a computed subscript.
    seen = set()
    def transform(n):
        if n.op == "if" and (arms := branches(n))[1]:
            test, before = transform(n.args[0]), seen.copy()
            then = tuple(map(transform, arms[0]))
            stored = seen - before
            seen.difference_update(stored)  # Each arm starts with what is stored before both.
            other = tuple(map(transform, arms[1]))
            seen.update(stored)
            return replace(n, args=(test,), body=(*then, replace(n.body[-1], body=other)))
        if n.op in ("for", "while"):
            # Even the condition may observe stores from a previous pass.
            seen.update(x.args[0] for x in n.walk() if x.op == "store")
        if n.op == "call" and any(a.name in captured_reads(program,n) for a in seen & outputs.keys()):
            # A helper that reads a captured array must also see this lane's writes.
            fn = program.functions[n.name]
            if len(fn.body) != 1 or fn.body[0].op != "return":
                borrow_error("Read after a parallel store in a helper: pass the element as a value", n.site)
            values, before = {}, []
            for p, arg in zip(fn.params, map(transform, n.args)):
                values[p] = program.temporary("vgArg", None, p.type) if arg.args else arg
                if arg.args:
                    before.append(Op("let", args=(values[p], arg)))
            value = transform(substitute(fn.body[0].args[0], values))
            return Op("sequence", n.type, (value,), body=tuple(before)) if before else value
        if not (n.args or n.body):
            return n
        args = tuple(map(transform, n.args))
        n = replace(n, args=args, body=tuple(map(transform, n.body)))
        if n.op not in ("load", "store", "merge"):
            return n
        a, index = args[:2]
        if n.op == "load":
            if a not in seen or a not in outputs:
                return n
            if a in owners:
                mine = Op("owned", BOOL, (owners[a], index))
            elif index == lane:
                return replace(n,args=(outputs[a],index))
            else:
                mine, *others = (Op("==", BOOL, pair) for pair in zip(axes(lane), axes(index)))
                for same in others:
                    mine = Op("select", BOOL, (mine, same, Op("literal", BOOL, name="false")))
            return Op("select", n.type, (mine,replace(n,args=(outputs[a],index)),n))
        seen.add(a)
        if a in outputs:
            n = replace(n, args=(outputs[a], *args[1:]))
        if a in owners:
            site = n.site or loop.site
            ticket = str(len(program.sites))
            program.sites += (site.show() if site else "parallel store",)
            owner = owners[a]
            probe, old = reserve_writer(program, owner, index, owner.name in batch.sparse_keys)
            args = (old, index)
            if program.target == "vulkan":
                fault = fault_buffer(program,program.temporary)
                args = (fault, *args)
            n = Op("if",args=(Op("claim", BOOL, args, ticket, site=site),),body=(n,))
            if probe:
                n = Op("block", body=(*probe, n))
        return n

    loop = replace(loop, body=(*prefix,*map(transform,loop.body)))
    result = inspect(loop, program.functions)
    result.conflicts = access.conflicts
    result.writes_each = {outputs[a].name if a in outputs else a.name for a in writes
                          if a.name in access.writes_each}
    result.writes_each.update(s.args[0].name for s in prefix if s.op == "store")
    return loop, result
