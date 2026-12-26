"""The plan, shaders and data of a Vulkan program."""
import itertools

from .access import dispatch_arrays
from .ir import I32, Op, attachments, colors, helpers
from .layout import PUSH_BYTES, globals_data, layouts, mesh_data
from .collectives import GROUP_SIZE, TILE
from .spirv import BUFFER, PUSH, compute_shader, fragment_shader, load_shaders, vertex_shader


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
    """All output of a program: what only the GPU needs, then its CPU functions."""
    from .aot import host_module
    files = assets(program, overrides) if program.target == "vulkan" else ([], {}, {}, b"")
    return *files, str(host_module(program))
