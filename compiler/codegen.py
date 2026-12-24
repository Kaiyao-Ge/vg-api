"""C++ expressions and host code, plus the Vulkan plan writer."""
from dataclasses import replace
import itertools
import json

from .access import dispatch_arrays
from .host import array_uses, continuous, local_uses
from .ir import (BOOL, DEPTH, F32, I32, I64, NUMERIC, STRING, VEC3, Op, attachments, branches, colors, diagnostic,
                 helpers, resource_name, step_first)
from .layout import PUSH_BYTES, globals_data, layouts, mesh_data
from .collectives import GROUP_SIZE, TILE
from .native import wrapper
from .spirv import BUFFER, PUSH, compute_shader, fragment_shader, load_shaders, vertex_shader
from .vgtypes import WIDTH, surface

HOST, KERNEL = "host", "kernel"
NAMES = {kind.name: name for name, kind in NUMERIC.items()} | {
    "bool": "bool", "string": "std::string",
    "mat4": "mat4", "void": "void", "@index": "Index"}
FLOAT_NAMES = {"exp": "expf", "sqrt": "sqrtf", "abs": "fabsf", "floor": "floorf", "tan": "tanf", "log": "logf",
               "pow": "powf", "clamp": "std::clamp<float>", "min": "std::min<float>", "max": "std::max<float>",
               **{name: "glm::" + name for name in ("fract", "mix", "mod", "step", "smoothstep", "radians")}}
INTEGER_NAMES = {"abs": "std::abs", "min": "std::min<int>", "max": "std::max<int>", "clamp": "std::clamp<int>"}
ACCESS = {"read": "Read", "write": "Write", "read_write": "ReadWrite", "size": "Size"}


def typename(kind):
    if kind.name == "Mesh":
        return "ArrayView"
    if kind.resource and not kind.array:
        return "Ref"
    if kind.array:
        return f"Array<{typename(kind.element)}>"
    return NAMES.get(kind.name, "T_" + kind.name)


def function_name(name):
    return name if name in ("main", "print") else "fn_" + name


def handle(node):
    """The storage a draw or a presentation names."""
    return emit(node, HOST) + (".view.storage" if node.type.array else "")


def origin(node):
    return json.dumps(node.site.show()) if node.site else "nullptr"


def site_table(program, fields, init):
    if program.sites:
        rows = ",\n".join(map(json.dumps, program.sites))
        fields.append("inline static constexpr const char* vgSites[] = {\n" + rows + "};")
        init.append("vg.diag.sites = vgSites;")


def host_access(node):
    # Only the VG type determines the bytes accessed, even if a host math
    # function returns a wider scalar. Struct members can end in a vector lane.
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
        path = ("" if kind in WIDTH else "m_") + field
        args.append(f"offsetof({typename(kind)}, {path})")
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
    if op in ("allocate", "shadow"):
        if node.type.image and len(args) > 1:
            *shape, form = args
            return (f'vg.image<{typename(node.type.element)}>("{node.name}", {form}, {{{", ".join(shape)}}}, '
                    f"{origin(node)})")
        if node.type.name == "Array":
            t = typename(node.type.element)
            stride = "16" if node.type.element == VEC3 else f"sizeof({t})"
            rank = node.type.rank
            size, hint = args[0], f", ArrayRole::Data, {args[rank]}" if len(args) > rank else ""
            if rank > 1:
                size = f"Index{{{', '.join(args[:rank])}}}, {origin(node)}"
            elif node.site and node.args[0].op != "literal":
                size = f"vg.capacity({size}, {origin(node)})"
            return f"vg.array<{t}, sizeof({t}), {stride}>({size}{hint})"
        kind = "Shadow" if op == "shadow" else "Depth" if node.type == DEPTH else "Color"
        return f'vg.makeImage("{node.name}", Surface::{kind}, {args[0]})'
    if op in ("clear", "present"):
        if op == "clear":
            return f"vg.clear({args[0]}.view, {args[1]}, {'false' if node.name else 'true'})"
        return f"vg.present({handle(node.args[0])})"
    if op in ("var", "global", "image", "mesh", "partials"):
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
            return str(int(node.name)) + ("LL" if node.type == I64 else "")
        value = node.name.rstrip("fF")
        return (value if any(c in value for c in ".eE") else value + ".0") + "f"
    if op == "index":
        return f"Index{{{', '.join(args)}}}"
    if op == "range":
        return f"vg.range(Index{{{', '.join(args)}}}, {origin(node)})"
    if op == "reshape":
        view = f", Index{{{', '.join(args[1:])}}}, {origin(node)}" if args[1:] else ""
        return f"vg.reshape({args[0]}{view})"
    if op == "build":
        views = [a + ".view" for a in args] + ["ArrayView{}"] * (2 - len(args))
        return f"vg.mesh({', '.join(views)}, {origin(node)})"
    if op == "length":
        return f"vg.length({args[0]})" if language == HOST else args[0] + ".length()"
    if op == "axis":
        return f"{args[0]}.length({node.name})"
    if op == "capacity":
        return args[0] + ".length()"
    if op == "bounded":
        return f"vg.bounded({args[0]})"
    if op == "packet":
        return f"vg.domain({args[0]})"
    if op == "insert" or op == "snapshot" and len(args) == 2:
        args.append(origin(node))
    if op in ("pack", "snapshot", "share", "insert", "mipmaps"):
        return f"vg.{op}({', '.join(args)})"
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
    if op == "indirect":
        return f"DeviceRange{{{args[0]}.view.storage->slot, {args[1]}.view.storage->slot}}"
    if op == "member":
        prefix = "" if node.args[0].type in WIDTH else "m_"
        return f"{args[0]}.{prefix}{node.name}"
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
        return f"([&]() {{ {block(node.body, HOST)} return {args[0]}; }}())"
    if op == "builtin" and node.name == "textLength":
        return f"int({args[0]}.size())"
    if op == "builtin" and node.name == "textAt":
        return f"vg.textAt({', '.join(args)}, {origin(node)})"
    if op in ("call", "builtin"):
        name = function_name(node.name) if op == "call" else node.name
        if op == "builtin" and node.type == F32:
            name = ("atan2f" if args[1:] else "atanf") if name == "atan" else FLOAT_NAMES.get(name, name)
        elif op == "builtin" and node.type == I32:
            name = INTEGER_NAMES.get(name, name)
        call = f"{name}({', '.join(args)})"
        if language == HOST and op == "call" and name != "print" and node.site:
            return f"vg.diag.call({json.dumps(node.site.label())}, [&]() {{ return {call}; }})"
        return call
    if op == "return":
        return "return " + args[0] if args else "return"
    if op == "merge":
        return f"{args[0]}[{args[1]}] += {args[2]}"
    if op in ("load", "store"):
        kind = node.args[0].type.element
        field = ("" if kind in WIDTH else "m_") + node.name if node.name else ""
        element = f"{args[0]}[{args[1]}]" + ("." + field if field else "")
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
    indexed = [batch.versions[n][0] if n in batch.versions else n
               for n in dispatch_arrays(program, batch, loop)]
    if count.op == "device_length":
        # The host knows the capacity. The shader reads the actual length,
        # so groups with no live elements still store the identity.
        return count, (), GROUP_SIZE * GROUP_SIZE
    if count.op == "indirect":
        if not count.name:
            return count, (), None  # The original range has per-access checks.
        source = program.domains.get(batch.function, {}).get(count.args[0].name)
        if loop.name in ("map", "serial", "compact") or loop.op == "scan":
            # The shape pass checked every declared capacity. A rebound source may exceed its own.
            if source not in program.rebound:
                return count, (), None
            indexed = {n.args[0].name for s in loop.body for n in s.walk() if n.op == "store"}
            indexed = sorted(batch.versions[n][0] if n in batch.versions else n for n in indexed)
            formals = ()  # A result only needs the capacity.
        # A captured variable-length source may only address a parameter
        # if its full capacity fits. The actual count stays on the device.
        return count, [(n, n in formals) for n in indexed if (n != source if source else n in formals)], None
    if complete(loop):
        if loop.name == "serial":
            return count, (), 1
        if loop.op != "reduce":
            return count, (), None
        name = loop.body[-1].args[0].name
        groups = program.arrays[name][1] if name in program.arrays and name not in program.rebound else 1
        return count, (), groups * GROUP_SIZE
    return count, [(n, n in formals) for n in indexed], None


def extent(program, batch, loop):
    count, limits, most = launch_size(program, batch, loop)
    sizes = {n: f"vg.fixedLength(v_{n})" if fixed else f"v_{n}.length()" for n, fixed in limits}
    if count.op == "device_length":
        size = f"v_{count.name}.length()"
    elif count.op == "indirect":
        command = emit(count, HOST)
        if not limits:
            return command
        source = program.domains.get(batch.function, {}).get(count.args[0].name, count.name)
        return f"(vg.range(v_{source}.length(), {{{', '.join(sizes.values())}}}, {origin(loop)}), {command})"
    elif complete(loop):
        def fixed_length(node):
            if node.op == "length":
                return f"vg.fixedLength({emit(node.args[0], HOST)})"
            return emit(node, HOST)

        size = fixed_length(count)
        for length in loop.args[2:]:
            size = same_size(loop, size, length, fixed_length(length))
    else:
        arrays = {k: v for k, v in program.arrays.items() if k not in program.rebound}
        return range_size(count, sizes, program.functions[batch.function].params, arrays, sizes.get, loop)
    return size if most is None else f"std::min({size}, {most})"


def same_size(loop, size, length, value):
    a, b = loop.args[1].args[0], length.args[0]
    if a.type.rank == 1:
        return f"vg.mapSize({size}, {value}, {origin(loop)})"
    return f"(vg.sameShape({emit(a, HOST)}.view, {emit(b, HOST)}.view, {origin(loop)}), {size})"


def range_size(count, indexed, params, arrays, checked_size, loop):
    if count.op == "range":
        return emit(count, HOST)
    fixed = {name: length for name, (_, length) in arrays.items()}
    for param in params:
        fixed.pop(param.name, None)
    n = int(count.name) if count.op == "literal" else None
    if count.op == "length":
        n = fixed.get(count.args[0].name)
    for name in indexed:
        if n is not None and name in fixed and n > fixed[name]:
            raise ValueError(diagnostic("E0202", f"range({n}) exceeds {name} length {fixed[name]}", loop.site))
    sizes = ", ".join(checked_size(name) for name in indexed)
    return f"vg.range({emit(count, HOST)}, {{{sizes}}}, {origin(loop)})"


def conflict_checks(access, count):
    for (a, b), (minimum, message, site) in access.conflicts.items():
        alias = "" if a == b else f" && v_{a}.view.storage == v_{b}.view.storage"
        detail = json.dumps(site.show()) if site else "nullptr"
        yield f'if ({count} >= {minimum}{alias}) vg.fail("VG E0203  {message}", {detail});'


def prepare_versions(batch, count, lengths=None):
    for n, t, mode in batch.arrays:
        if n in batch.versions:
            a, preserve = batch.versions[n]
            if preserve is None:
                length = lengths[n] if lengths and n in lengths else f"v_{a}.length()"
                test = f"{count} != {length}"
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
    for n, mode in batch.resources.items():
        if n.endswith(".vertices") and "write" in mode:
            yield f"vg.detach(v_{n.removesuffix('.vertices')});"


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


def level_loop(loop, dst):
    """Climb until one block remains, or descend adding the carries of each level."""
    store = next(n for s in loop.body for n in s.walk() if n.op == "store")
    if loop.op == "scan":
        upper, _, last = store.args
        lower, kind = last.args[0], typename(last.type)
        return ("{", f"std::vector vgLevels{{{emit(dst, HOST)}}};",
                # Levels cover the capacity. Only the first pass stops at the live length.
                "vgLevels[0].view.length.reset();",
                f"while (vgLevels.back().length() > {GROUP_SIZE}) {{",
                f"auto {emit(lower, HOST)} = vgLevels.back();",
                f"auto {emit(upper, HOST)} = vgLevels.emplace_back(vg.array<{kind}, 4, 4>("
                f"({emit(lower, HOST)}.length() - 1) / {GROUP_SIZE}, ArrayRole::Data, ArrayUse::Overwrite));")
    lower, _, value = store.args
    return ("while (vgLevels.size() > 1) {",
            f"auto {emit(value.args[1].args[0], HOST)} = vgLevels.back();", "vgLevels.pop_back();",
            f"auto {emit(lower, HOST)} = vgLevels.back();")


def commit_versions(batch):
    for n, (a, _) in batch.versions.items():
        yield f"vg.commit(v_{a}.view, v_{n}.view);"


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


def drawn_targets(program, batch):
    """The declared images a batch writes. A parameter without & may only stand for a fixed one."""
    fn, loop = program.functions[batch.function], batch.loops[0]
    readonly = {p.name for p in fn.params} - fn.writable
    return [(t, t.name not in readonly) for t, use in zip(attachments(loop), loop.args[3:])
            if t.op == "var" and use.op != "in"]


def draw_row(loop, reads):
    """One row of plan.txt: how colors blend, then the mesh, the targets and the images sampled."""
    names = [t.name if use is t else f"{use.op}:{t.name}" for t, use in zip(attachments(loop), loop.args[3:])]
    count = len(colors(loop))
    blend = next(n.name for s in loop.body for n in s.walk() if n.op == "emit") or "color"
    targets = [",".join(names[:count]), *(names[count:] or "-")] if count else names
    return [blend if count else "depth", loop.args[1].name, *targets, *reads]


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
    """Arrays that hold live lengths and dispatch packets."""
    return set(program.counts.values()) | {
        a.name for fn in program.functions.values() for step in fn.body
        for n in step.walk() if n.op == "publish" for a in n.args[:-1]}


def value_places(program, name, abi, offsets, end):
    """Values of one entry: globals, scalar parameters, then hidden axes."""
    hidden = hidden_axes(program, [loop for b in program.plan if b.function == name for loop in b.loops])
    places = offsets.copy()
    for param in (*program.functions[name].params, *(Op("var", I32, name=n) for n in hidden)):
        if param.type.resource:
            continue
        layout = abi[param.type]
        end = layout.align(end)
        places[param.name] = (end, layout.size, param.type)
        end += layout.size
    return hidden, places, end


def reports(program, batch):
    """Such a batch has one more word for the ticket of its launch."""
    return bool(program.fault) and any(n == program.fault.name for n, _, _ in batch.arrays)


def block_size(program, abi, offsets, end):
    """Bytes of the values that the largest entry needs."""
    sizes = [end]
    for name, fn in program.functions.items():
        if fn.entry:
            ticket = any(reports(program, batch) for batch in program.plan if batch.function == name)
            sizes.append(value_places(program, name, abi, offsets, end)[2] + 4*ticket)
    return max(sizes)


def lower(program, overrides=None):
    if program.target == "cpu-ref":
        from .compute import lower_compute
        return lower_compute(program, overrides)
    if program.target != "vulkan":
        raise ValueError("Select a target before generating code")
    abi = layouts(program.records)
    data, offsets = globals_data(program, abi, overrides)
    fields, init, methods = [records(program, abi)], [], []
    site_table(program, fields, init)
    use, written = array_uses(program)
    controls = control_arrays(program)
    for name, (kind, length) in program.arrays.items():
        layout = abi[kind.element]
        fields.append(f"{typename(kind)} v_{name}{{}};")
        if kind.image:
            init.append(f'v_{name} = vg.image<{typename(kind.element)}>("{name}", '
                        f"{surface(kind, program.formats[name])}, {extents(program, name)});")
            continue
        role = "Control" if name in controls else "Data"
        if program.fault and name == program.fault.name:
            role = "Diagnostic"
        init.append(f"v_{name} = vg.array<{typename(kind.element)}, {layout.size}, {layout.align(layout.size)}>"
                    f"({extents(program, name)}, ArrayRole::{role}, ArrayUse::{use(None, name)});")
    if program.fault:
        init.append(f"vg.fault = v_{program.fault.name};")
        init.append("vg.write(vg.fault, 1, vg.maxItems);")
    for name, value in program.values.items():
        offset, size = offsets[name]
        fields.append(f"{typename(value.type)} v_{name}{{}};")
        init.append(f"vg.load<{offset}, {size}>(v_{name});")

    batches = program.plan
    base = int(any(batch.loops[0].op in ("vertices", "coverage") for batch in batches))
    bindings, slots, images, samplers, stores = places(program, base)
    plan, shaders = [], {}
    meshes = {n: mesh_data(program.meshes[n], abi) for n in used_meshes(program)}
    for n in meshes:
        fields.append(f"ArrayView v_{n}{{}};")
        init.append(f'v_{n} = vg.lookup("{n}");')
    for n, value in program.initializers.items():
        fields.append(f"{typename(value.type)} v_{n}{{}};")
        init.append(f"v_{n} = {emit(value, HOST)};")
    for n, counter in program.counts.items():
        if n in program.eliminated:
            # Range checks against formal parameters still use the upper bound.
            kind, capacity = program.eliminated[n]
            fields.append(f"{typename(kind)} v_{n}{{}};")
            init.append(f"v_{n}.view.count = {capacity};")
        init.append(f"v_{n}.view.length = std::make_shared<ArrayView>(v_{counter}.view);")
    one_frame = program.graphics and not program.interactive
    if slots:
        plan.append(f"arrays {slots}")
    if any(kind.image for rows in bindings for _, kind, *_ in rows) or any(loaded(b.loops[0]) for b in batches):
        plan.append(f"images {samplers} {stores}")
    captured = {n: (*offsets[n], v.type) for n, v in program.values.items()}
    size, index = block_size(program, abi, captured, len(data)), 0
    storage = PUSH if size <= PUSH_BYTES else BUFFER
    variants = []
    for name, fn in program.functions.items():
        if not fn.entry:
            if fn.external is not None:
                methods.append(f"{signature(name, fn)} {{\n{wrapper(name, fn)}\n}}")
            elif fn.stage == "cpu":
                start = "if (!nextFrame()) return;\n" if name == "main" and one_frame else ""
                body = (local_uses(stmt, name, use) for stmt in fn.body)
                methods.append(f"{signature(name, fn)} {{\n{start}{block(body, HOST)}\n}}")
            continue
        methods.append(signature(name, fn) + " {")
        hidden, params, end = value_places(program, name, abi, captured, len(data))
        for n, length in hidden.items():
            methods.append(f"const int v_{n} = {emit(length, HOST)};")
        for n, (off, length, _) in params.items():
            methods.append(f"vg.store<{off}, {length}>(v_{n});")
        for symbol, source in program.domains.get(name, {}).items():
            methods.append(f"auto v_{symbol} = vg.domain(v_{source});")
        for batch_id, batch in enumerate(batches):
            if batch.function != name or batch.tests:
                continue
            args = []
            for n, _, access, _ in bindings[batch_id]:
                whole = ", true" if n in batch.accesses[0].writes_each else ""
                args.append(f"{{v_{n}.view, AccessMode::{ACCESS[access]}{whole}}}")
            push = [("v_" + n, t, off) for n, (off, _, t) in params.items()]
            if reports(program, batch):
                # One extra word identifies this invocation even if the same
                # inlined access runs repeatedly before the next observation.
                push.append(("vgTicket", I32, end))
                count = batch.loops[0].args[1]
                place = emit(replace(count, op="index"), HOST) if count.op == "range" else ""
                methods.append(f"vg.store<{end}, 4>(vg.ticket({place}));")
            count = "0"
            for loop, access in zip(batch.loops, batch.accesses):
                if loop.op in ("parallel", "reduce", "scan"):
                    count = extent(program, batch, loop)
                if (access.conflicts or loop.args[1].op == "range"
                        or any(preserve is None for _, preserve in batch.versions.values())):
                    methods.append(f"const int vgCount{batch_id} = {count};")
                    count = f"vgCount{batch_id}"
                    methods.extend(conflict_checks(access, count))
                plan.append(shader_code(program, batch, loop, (storage, push), index, shaders, images,
                                        bindings[batch_id], access, abi))
                index += 1
            # Bind only the active prefix for both launches, without changing
            # the shared scratch array. Schedule sees the actual storage used.
            finish = loop.op == "reduce" and loop.args[1].args[0].op == "partials"
            if finish:
                methods.append(f"if ({emit(loop.args[1].args[0], HOST)}.length() > 1) {{")
            level = loop.args[1].args[0].name if loop.args[1].args else None
            if level in program.levels:
                methods.extend(level_loop(loop, program.levels[level]))
            methods.extend(prepare_versions(batch, count))
            if loop.op == "reduce" and loop.body[-1].args[0].op == "partials":
                scratch = loop.body[-1].args[0]
                result = emit(scratch.args[0], HOST)
                tmp = emit(scratch, HOST)
                methods.extend(["{", f"const int vgItems = {count};",
                                f"auto {tmp} = vgItems <= {GROUP_SIZE} ? vg.detach({result}) : this->{tmp};",
                                f"{tmp}.view.count = 1 + (vgItems - 1) / {GROUP_SIZE};"])
                count = "vgItems"
            kernel = str(batch_id)
            if batch.fast:
                quick = batches[batch.fast]
                kernel = f"{' && '.join(emit(t, HOST) for t in quick.tests)} ? {batch.fast} : {kernel}"
                variants.append((quick, push, bindings[batch_id]))
            refs = {n: handle(Op("var", v.type, name=n)) for n, v in program.initializers.items()}
            refs.update((n, handle(Op("var", kind, name=n))) for n, (kind, _) in program.arrays.items() if kind.image)
            refs.update((p.name, handle(p)) for p in fn.params if p.type.image)
            drawn = ", ".join([f'{{"{n}", {refs[n]}}}' for n in batch.resources if n in refs]
                              + [f'{{"{n}", v_{m}.storage, v_{m}}}' for n in batch.resources
                                 if (m := n.removesuffix(".vertices")) != n])
            methods.extend(f"vg.own(v_{t.name}.view, {str(borrowed).lower()});"
                           for t, borrowed in drawn_targets(program, batch))
            methods.extend(f"vg.cube(v_{n}.view, {json.dumps(place.show())});"
                           for access in batch.accesses for n, place in access.cubes.items())
            methods.append(f'vg.launch({kernel}, {count}, {{{", ".join(args)}}}, '
                           f'{{{drawn}}}, "{name}");')
            methods.extend(commit_versions(batch))
            if level in program.levels:
                methods.append("}" if loop.op == "scan" else "}}")
            if finish:
                methods.append("}}")
        methods.append("}")
    for index, (batch, push, rows) in enumerate(variants, index):
        plan.append(shader_code(program, batch, batch.loops[0], (storage, push), index, shaders, images, rows,
                                batch.accesses[0], abi))
    host = None
    if program.exports or "main" in program.functions or program.arrays or program.initializers:
        init.extend(emit(stmt, HOST) + ";" for stmt in program.startup)
        if "" in program.functions:
            methods.append("void main() { if (nextFrame()) fn_(); }")
        host = "\n".join([*fields, "void vgInit() {", f"vg.checkSize({size});",
                          *init, "}", *methods]) + "\n"
    if program.exports:
        host = module_header(program, host, written)
    return plan, shaders, meshes, bytes(data).ljust(size, b"\0"), host


def module_header(program, host, written):
    """The public C++ signature is independent of the selected GPU storage policy."""
    methods = []
    for name, location in program.exports.items():
        fn = program.functions[name]
        params, args, bindings = [], [], []
        for i, p in enumerate(fn.params):
            arg = "v_" + p.name
            if p.type.array:
                const = "" if p.name in fn.writable else "const "
                params.append("auto&& " + arg)
                arg = f"call.bind<{const}{typename(p.type.element)}>({arg})"
                bindings.append(f"auto arg{i} = {arg};")
                arg = f"arg{i}"
            else:
                params.append(f"{typename(p.type)} {arg}")
            args.append(arg)
        outputs = [i for i,p in enumerate(fn.params) if p.name in fn.writable]
        for i in outputs:
            bindings.append(f"call.output(arg{i});")
            for j, p in enumerate(fn.params):
                if j not in outputs and p.type == fn.params[i].type:
                    bindings.append(f"if (arg{j}.view.storage == arg{i}.view.storage) arg{j} = frames.share(arg{i});")
        call = f"impl.{function_name(name)}({', '.join(args)})"
        if outputs:
            call = f"call.run([&]() {{ return {call}; }}, " + ", ".join(f"arg{i}" for i in outputs) + ")"
        origin = json.dumps(f"{location} {name}")
        methods.append(f"""
  {typename(fn.result)} {name}({', '.join(params)}) {{
    return invoke({origin}, [&]([[maybe_unused]] Call& call) {{
      {' '.join(bindings)}
      return {call};
    }});
  }}""")
    includes = ""
    if any(fn.external is not None for fn in program.functions.values()):
        includes = '#include "native.hpp"\n#include "vg_native.h"\n'
        host = "vg_context native{};\n" + host
    return f"""#pragma once
{includes}#include "host.hpp"
#include "session.hpp"
namespace vg {{
class Module : public Session {{
  struct Program : Host {{
{host}
  }} impl;
public:
  explicit Module(Frames& f) : Session(f), impl{{{{f}}}} {{ impl.vgInit(); }}
{''.join(methods)}
}};
inline void run(const Options& options, auto body) {{
  execute(std::filesystem::path(__FILE__).parent_path(), options, [&](Frames& f) {{
    Module module(f);
    body(module);
  }});
}}
}} // namespace vg
"""
