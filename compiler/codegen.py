"""C++ expressions for cpu-ref, plus the Vulkan plan writer."""
from dataclasses import replace
import itertools
import json

from .access import dispatch_arrays
from .host import continuous
from .ir import (BOOL, I32, I64, NUMERIC, STRING, Op, attachments, branches, colors, helpers, step_first)
from .instructions import instruction
from .layout import PUSH_BYTES, globals_data, layouts, mesh_data
from .collectives import GROUP_SIZE, TILE
from .spirv import BUFFER, PUSH, compute_shader, fragment_shader, load_shaders, vertex_shader

HOST, KERNEL = "host", "kernel"
NAMES = {kind.name: name for name, kind in NUMERIC.items()} | {
    "bool": "bool", "string": "std::string", "void": "void", "@index": "Index"}
ACCESS = {"read": "Read", "write": "Write", "read_write": "ReadWrite", "size": "Size"}


def typename(kind):
    if kind.array:
        return f"Array<{typename(kind.element)}>"
    return NAMES.get(kind.name, "T_" + kind.name)


def function_name(name):
    return name if name in ("main", "print") else "fn_" + name


def origin(node):
    return json.dumps(node.site.show()) if node.site else "nullptr"


def site_table(program, fields, init):
    if program.sites:
        rows = ",\n".join(map(json.dumps, program.sites))
        fields.append("inline static constexpr const char* vgSites[] = {\n" + rows + "};")
        init.append("vg.diag.sites = vgSites;")


def host_access(node):
    # Only the VG type determines the bytes accessed, even if a host math function returns a wider scalar.
    base, fields = node, []
    while base.op == "member":
        fields.append(base.name)
        base = base.args[0]
    if base.op not in ("load", "store"):
        return None
    kind = base.args[0].type.element
    args = [emit(arg, HOST) for arg in base.args]
    write = base.op == "store"
    method = f"write<{typename(base.args[2].type)}>" if write else "read"
    field = base.name if write else ".".join(reversed(fields))
    if field:
        if not write:
            method = f"read<{typename(node.type)}>"
        args.append(f"offsetOf<{typename(kind)}>([](auto& v) -> auto& {{ return v.m_{field}; }})")
    if base.site:
        if not field:
            if not write:
                method = f"read<{typename(node.type)}>"
            args.append("0")
        args.append(origin(base))
    return f"vg.{method}({', '.join(args)})"


def emit(node, language):
    op = node.op
    if language == HOST and op == "for" and (span := continuous(node)):
        array, index, start, end, write, body = span
        limit = "{}" if end.op == "length" else emit(end, HOST)
        access = next(n for n in node.body[0].walk() if n.op == "load")
        source = emit(array, HOST)
        if write:
            source = f"vg.detach({source})"
        return (f"vg.each({source}, {emit(start, HOST)}, {limit}, {str(write).lower()}, "
                f"[&]([[maybe_unused]] int {emit(index, HOST)}, auto& vgItem) {{ {emit(body, HOST)}; }}, {origin(access)});")
    if language == HOST and op in ("member", "load", "store"):
        access = host_access(node)
        if access:
            return access
    args = [emit(a, language) for a in node.args]
    if op == "slot":
        return "{}"
    if op == "allocate":
        t = typename(node.type.element)
        rank = node.type.rank
        size, hint = args[0], f", ArrayRole::Data, {args[rank]}" if len(args) > rank else ""
        if rank > 1:
            size = f"Index{{{', '.join(args[:rank])}}}, {origin(node)}"
        elif node.site and node.args[0].op != "literal":
            size = f"vg.capacity({size}, {origin(node)})"
        return f"vg.array<{t}, sizeof({t}), sizeof({t})>({size}{hint})"
    if op == "counted":
        return f"{typename(node.type)}{{ArrayView{{{{}}, {args[0]}, 0, {{}}}}}}"
    if op in ("var", "global"):
        return "v_" + node.name
    if op in ("builtin_var", "break", "continue"):
        return node.name or op
    if op == "literal":
        if node.type == BOOL:
            return node.name
        if node.type == STRING:
            # Encode the actual UTF-8 bytes regardless of the C++ execution charset.
            text = "".join(f"\\{b:03o}" for b in node.name.encode())
            return f'std::string("{text}")'
        if node.type in (I32, I64):
            value = str(int(node.name)) + ("LL" if node.type == I64 else "")
            if value == str(-2**31):
                value = "-2147483647 - 1"  # C++ reads a sign as an operator, and 2147483648 is no int.
        else:
            value = node.name.rstrip("fF")
            value = (value if any(c in value for c in ".eE") else value + ".0") + "f"
        return f"({value})" if value[0] == "-" else value
    if op == "index":
        return f"Index{{{', '.join(args)}}}"
    if op == "range":
        return f"vg.range(Index{{{', '.join(args)}}}, {origin(node)})"
    if op == "reshape":
        view = f", Index{{{', '.join(args[1:])}}}, {origin(node)}" if args[1:] else ""
        return f"vg.reshape({args[0]}{view})"
    if op == "length":
        return f"vg.length({args[0]})" if language == HOST else args[0] + ".length()"
    if op == "axis":
        return f"{args[0]}.length({node.name})"
    if op == "capacity":
        return args[0] + ".length()"
    if op == "packet":
        return f"vg.domain({args[0]})"
    if op == "grow":
        return f"Array<int>{{vg.grow({args[0]}.view)}}"
    if op == "fits":
        limit = args[1] if node.name == "equal" else f"{{{args[1]}}}"
        return f"vg.{'mapSize' if node.name == 'equal' else 'range'}({args[0]}, {limit}, {origin(node)})"
    if op == "snapshot" and len(args) == 2:
        args.append(origin(node))
    if op in ("pack", "snapshot", "share"):
        return f"vg.{op == 'share' and node.name or op}({', '.join(args)})"
    if op == "unshare":
        return f"{args[0]}.view.version.reset()"
    if op == "word":
        return f"vg.word({args[0]})"
    if op == "valid":
        _, size = node.args
        extent = args[1] if size.op != "range" else emit(replace(size, op="index"), KERNEL)
        return f"vgValid({args[0]}, {extent}, {node.name}, vgIteration, vgFrames)"
    if op in ("reserve", "owned"):
        return f"vg{op.capitalize()}({args[0]}, {args[1]}, vgIteration)"
    if op == "claim":
        return f"vgClaim({', '.join(args)}, {node.name}, vgIteration, vgFrames)"
    if op == "publish":
        *packets, n = args
        return "; ".join(f"{a}.publish({n})" for a in packets)
    if op == "member":
        return f"{args[0]}.m_{node.name}"
    if op in ("cast", "construct"):
        if node.type.name not in NAMES:
            return f"{typename(node.type)}{{{', '.join(args)}}}"
        return f"{typename(node.type)}({', '.join(args)})"
    if op in ("!", "~"):
        return f"({op}{args[0]})"
    if op == "neg":
        return f"(-{args[0]})"
    if op == "select":
        return f"({args[0]} ? {args[1]} : {args[2]})"
    if op == "sequence":
        return f"([&]() {{ {block(node.body, language)} return {args[0]}; }}())"
    if op == "builtin" and node.name == "textLength":
        return f"int({args[0]}.size())"
    if op == "builtin" and node.name == "textAt":
        return f"vg.textAt({', '.join(args)}, {origin(node)})"
    if op in ("call", "builtin"):
        name = function_name(node.name) if op == "call" else node.name
        if op == "builtin" and (entry := instruction(node)):
            name = entry.cpp
        call = f"{name}({', '.join(args)})"
        if language == HOST and op == "call" and name != "print" and node.site:
            return f"vg.diag.call({json.dumps(node.site.label())}, [&]() {{ return {call}; }})"
        return call
    if op == "return":
        return "return " + args[0] if args else "return"
    if op == "merge":
        return f"{args[0]}[{args[1]}] += {args[2]}"
    if op in ("load", "store"):
        element = f"{args[0]}[{args[1]}]" + (".m_" + node.name if node.name else "")
        return element if op == "load" else f"{element} = {args[2]}"
    if op in ("let", "assign"):
        prefix = typename(node.args[0].type) + " " if op == "let" else ""
        return f"{prefix}{args[0]} = {args[1]}"
    if op == "for" and node.args[2].op in ("if", "block"):
        # Guards turn a step into a statement, which runs after the body's scope ends.
        body = block(step_first(node.body, node.args[2]), language)
        return f"for ({args[0]}; {args[1]};) {{\n{{\n{body}\n}}\n{args[2]}\n}}"
    if op == "if" and branches(node)[1]:
        yes, no = (block(body, language) for body in branches(node))
        return f"if ({args[0]}) {{\n{yes}\n}} else {{\n{no}\n}}"
    if op in ("for", "if", "while"):
        return f"{op} ({'; '.join(args)}) {{\n{block(node.body, language)}\n}}"
    if op == "block":
        return block(node.body, language)
    return f"({args[0]} {op} {args[1]})"


def block(body, language):
    return "\n".join(emit(s, language) + ("" if s.op in ("for", "if", "while") else ";") for s in body)


def records(program, abi):
    lines = []
    for name, fields in program.records.items():
        lines.append(f"struct T_{name} {{")
        for field, kind in fields.items():
            lines.append(f"    alignas({abi[kind].alignment}) {typename(kind)} m_{field};")
        lines.append("};")
    return "\n".join(lines)


def extents(program, name):
    size = program.shapes.get(name)
    return f"Index{{{', '.join(map(str, size))}}}, nullptr" if size else str(program.arrays[name][1])


def signature(name, fn):
    unused = set()
    if fn.stage == "cpu" and fn.external is None:
        unused = set(fn.params).difference(n for s in fn.body for n in s.walk())
    def param(p, i):
        mutable = p.name in fn.writable or fn.external and "write" in fn.external[i]
        ty = typename(p.type)
        if mutable:
            ty += "&"
        elif p.type.value and fn.stage == "cpu":
            ty = f"const {ty}&"
        return ("[[maybe_unused]] " if p in unused else "") + f"{ty} v_{p.name}"
    params = ", ".join(param(p, i) for i,p in enumerate(fn.params))
    return f"{typename(fn.result)} {function_name(name)}({params})"


def complete(loop):
    """The loop runs over complete arrays, which must have equal lengths."""
    return loop.name in ("map", "serial") or loop.op in ("reduce", "scan") or len(loop.args) > 2


def launch_size(program, batch, loop):
    """The count of a launch, the arrays that must hold it (True asks for a fixed length) and its upper limit."""
    count = loop.args[1]
    formals = {p.name for p in program.functions[batch.function].params if p.type.array}
    indexed = [batch.origin(n) for n in dispatch_arrays(program, batch, loop)]
    if count.op == "device_length":
        # The host knows the capacity. The shader reads the actual length,
        # so groups with no live elements still store the identity.
        return count, (), GROUP_SIZE * GROUP_SIZE
    if count.op == "indirect":
        return count, (), None  # Every result has room for the capacity, and other accesses are checked one by one.
    if complete(loop):
        if loop.name == "serial":
            return count, (), 1
        if loop.op != "reduce":
            return count, (), None
        name = loop.body[-1].args[0].name
        _, groups = program.fixed(batch.function).get(name, (None, 1))
        return count, (), groups * GROUP_SIZE
    return count, [(n, n in formals) for n in indexed], None


def same_size(loop, size, length, value):
    a, b = loop.args[1].args[0], length.args[0]
    if a.type.rank == 1:
        return f"vg.mapSize({size}, {value}, {origin(loop)})"
    return f"(vg.sameShape({emit(a, HOST)}.view, {emit(b, HOST)}.view, {origin(loop)}), {size})"


def range_size(count, sizes, loop):
    if count.op == "range":
        return emit(count, HOST)
    return f"vg.range({emit(count, HOST)}, {{{', '.join(sizes)}}}, {origin(loop)})"


def conflict_checks(access, count):
    for (a, b), (minimum, message, site) in access.conflicts.items():
        alias = "" if a == b else f" && v_{a}.view.storage == v_{b}.view.storage"
        detail = json.dumps(site.show()) if site else "nullptr"
        yield f'if ({count} >= {minimum}{alias}) vg.fail("VG E0203  {message}", {detail});'


def prepare_versions(batch, count, lengths):
    for n, t, mode in batch.arrays:
        if n in batch.versions:
            a, preserve = batch.versions[n]
            if preserve is None:
                length = lengths.get(n, f"v_{a}.length()")
                sides = batch.loops[0].args[1]
                test = (f"{count} != {length}" if sides.op != "range" else
                        " || ".join(f"{emit(x, HOST)} != v_{a}.length({k})" for k, x in enumerate(sides.args)))
            else:
                test = str(preserve).lower()
            yield f"{typename(t)} v_{n}{{vg.successor(v_{a}.view, {test})}};"
        elif n in batch.owners:
            size = f"v_{batch.owners[n]}.length()"
            if n in batch.sparse_keys:
                keys = f"v_{batch.sparse_keys[n]}.length()"
                size = f"({keys} <= {size}/2 ? 2*{keys} : {size})"
            yield f"auto v_{n} = vg.array<int,4,4>({size}, ArrayRole::Data, ArrayUse::Gpu);"
        elif "write" in mode:
            yield f"vg.detach(v_{n}.view, {discard_test(batch, n, mode, count)});"


def discard_test(batch, name, mode, total):
    if mode != "write" or name not in batch.accesses[0].writes_each:
        return "false"
    loop = batch.loops[0]
    count = loop.args[1]
    if count.op not in ("length", "literal", "range"):
        return "false"
    extent = (f"v_{count.args[0].name}.length()" if count.op == "length" else
              total if count.op == "range" else emit(count, HOST))
    full = f"!v_{count.args[0].name}.view.length && " if count.op == "length" else ""
    return f"{full}{extent} == v_{name}.length()"


def commit_versions(batch):
    for n, (a, _) in batch.versions.items():
        yield f"vg.assign(v_{a}.view, v_{n}.view);"


def fetched(batch):
    """Images only read come from a sampler. The others are storage images."""
    return [n for n, kind, mode in batch.arrays if kind.image and mode == "read"]


def named(batch, access):
    """Undeclared targets, and a depth that the same draw tests, are found by name. Cubes are found by slot."""
    return ([n for n in access.samples if n in batch.resources]
            + [f"#{i}" for i, (n, *_) in enumerate(batch.arrays) if n in access.cubes])


def loaded(loop):
    """A smooth draw first loads its samples from the pixels of its targets."""
    return attachments(loop) if loop.op == "coverage" and loop.args[3].op == "smooth" else ()


def tiled(batch, sampled):
    """Neighbouring pixels are close in memory along both axes, neighbouring array elements only along rows."""
    loop = batch.loops[0]
    count = loop.args[1]
    return (loop.op == "parallel" and not complete(loop) and count.op == "range" and len(count.args) == 2
            and (bool(sampled) or any(kind.image for _, kind, _ in batch.arrays)))


def places(program, base):
    """Number the bindings of each batch: storage buffers, then sampled images, then storage images."""
    slots = max((sum(not kind.image for _, kind, _ in b.arrays) for b in program.plan), default=0)
    samplers = max((len(fetched(b)) + max(len(named(b, a)) for a in b.accesses) + len(loaded(b.loops[0]))
                    for b in program.plan), default=0)
    images = max(base + slots, 1)  # The runtime always has one storage buffer.
    result = []
    for batch in program.plan:
        free = [itertools.count(n) for n in (base, images, images + samplers)]
        result.append([(name, kind, mode, next(free[kind.image and 1 + (mode != "read")]))
                       for name, kind, mode in batch.arrays])
    stores = max((sum(kind.image and mode != "read" for _, kind, mode in b.arrays) for b in program.plan), default=0)
    return result, slots, images, samplers, stores


def drawn_targets(batch):
    """The declared images a batch writes."""
    loop = batch.loops[0]
    return [t for t, use in zip(attachments(loop), loop.args[3:]) if t.op == "var" and use.op != "in"]


def draw_row(loop, reads):
    """One row of plan.txt: how colors blend, then the mesh, the targets and the images sampled."""
    names = [t.name if use is t else f"{use.op}:{t.name}" for t, use in zip(attachments(loop), loop.args[3:])]
    count = len(colors(loop))
    blend = next(n.name for s in loop.body for n in s.walk() if n.op == "emit") or "color"
    targets = [",".join(names[:count]), *(names[count:] or "-")] if count else names
    shaded = len(loop.args[2].args) > 1
    return [blend if count else "discard" if shaded else "depth", loop.args[1].name, *targets, *reads]


def shader_code(program, batch, loop, push, index, shaders, images, rows, access, abi):
    source = loop.args[1]
    sampled = {name: i for i, name in enumerate(named(batch, access), images + len(fetched(batch)))}
    if loop.op != "coverage":
        tile = tiled(batch, sampled)
        shaders[f"{index}.comp"] = compute_shader(program, rows, loop, push, access, sampled, abi, tile)
        place = "compute " + source.name if loop.op == "vertices" else "kernel " + (batch.function or "<static>")
        return " ".join([place, *["/{}x{}".format(*TILE)]*tile, *sampled])
    instances = next((n.args[0] for n in loop.args[2].walk() if n.op == "instance"), None)
    domain = ""
    if instances:
        slot = next(i for i, (n, _, _) in enumerate(batch.arrays) if n == instances.name)
        domain = f" @{slot}"
    _, *payload = loop.args[2].args
    if loop.args[2].name:
        domain += " !" + loop.args[2].name
    shaders[f"{index}.vert"] = vertex_shader(program, rows, loop, push, sampled, abi)
    if payload:
        shaders[f"{index}.frag"] = fragment_shader(program, rows, loop, push, sampled, abi)
    if loaded(loop) and loop is batch.loops[0]:
        first = images + len(fetched(batch)) + len(sampled)
        shaders[f"{index}.load.vert"], shaders[f"{index}.load.frag"] = load_shaders(program, loop, first, abi)
    return " ".join(draw_row(loop, sampled)) + domain


def hidden_axes(program, loops):
    """Extents read by these loops or by the helpers they call."""
    bodies = [s for fn in helpers(program, *loops).values() for s in fn.body]
    used = {n.name for s in (*loops, *bodies) for n in s.walk() if n.op == "global"}
    return {name: length for name, length in program.axes.items() if name in used}


def used_meshes(program):
    used = {n.name for fn in program.functions.values() for stmt in fn.body for n in stmt.walk()
            if n.op == "mesh" and n not in fn.params}
    return [n for n in program.meshes if n in used]


def control_arrays(program):
    """Arrays that hold dispatch packets."""
    return {a.name for fn in program.functions.values() for step in fn.body
            for n in step.walk() if n.op == "publish" for a in n.args[:-1]}


class Layout:
    """Where a launch finds its values: globals, then the scalar parameters and hidden axes of its entry, then a ticket."""
    def __init__(self, program):
        self.types = layouts(program.records)
        data, offsets = globals_data(program, self.types, None)
        self.globals = {n: (*offsets[n], v.type) for n, v in program.values.items()}
        self.hidden, self.entries, ends = {}, {}, {}
        for name, fn in program.functions.items():
            if not fn.entry:
                continue
            hidden = hidden_axes(program, [loop for b in program.plan if b.function == name for loop in b.loops])
            places, end = self.globals.copy(), len(data)
            for param in (*fn.params, *(Op("var", I32, name=n) for n in hidden)):
                if param.type.resource:
                    continue
                layout = self.types[param.type]
                end = layout.align(end)
                places[param.name] = (end, layout.size, param.type)
                end += layout.size
            self.hidden[name], self.entries[name], ends[name] = hidden, places, end
        # One extra word identifies this launch, even if the same inlined access runs repeatedly before the next observation.
        # A launch that only reads the record cannot fail.
        self.tickets = [ends[b.function] if program.fault and any(
            n == program.fault.name and mode != "read" for n, _, mode in b.arrays) else None for b in program.plan]
        self.size = max([len(data), *ends.values(), *(at + 4 for at in self.tickets if at is not None)])


def assets(program, overrides=None):
    """The plan, shaders, meshes and first values that the runtime loads."""
    layout, abi = program.layout, program.layout.types
    base = int(any(batch.loops[0].op in ("vertices", "coverage") for batch in program.plan))
    bindings, slots, images, samplers, stores = places(program, base)
    plan, shaders, index = [], {}, itertools.count()
    if slots:
        plan.append(f"arrays {slots}")
    if any(kind.image for rows in bindings for _, kind, *_ in rows) or any(loaded(b.loops[0]) for b in program.plan):
        plan.append(f"images {samplers} {stores}")
    storage = PUSH if layout.size <= PUSH_BYTES else BUFFER
    for batch, rows, ticket in zip(program.plan, bindings, layout.tickets):
        push = [("v_" + n, t, at) for n, (at, _, t) in layout.entries[batch.function].items()]
        if ticket is not None:
            push.append(("vgTicket", I32, ticket))
        for loop, access in zip(batch.loops, batch.accesses):
            plan.append(shader_code(program, batch, loop, (storage, push), next(index), shaders, images, rows, access, abi))
    meshes = {n: mesh_data(program.meshes[n], abi) for n in used_meshes(program)}
    data, _ = globals_data(program, abi, overrides)
    return plan, shaders, meshes, bytes(data).ljust(layout.size, b"\0")


def lower(program, overrides=None):
    """All output of a program: its assets, then its CPU functions."""
    if not program.target:
        raise ValueError("Select a target before generating code")
    if program.target == "cpu-ref":
        from .compute import host_code
        return [], {}, {}, b"", host_code(program, overrides)
    from .aot import host_module
    return *assets(program, overrides), str(host_module(program))
