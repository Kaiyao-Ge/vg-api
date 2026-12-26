"""Typed VG computation. No target language, resource slots or device handles."""
from dataclasses import dataclass, field, replace
from functools import wraps


@dataclass(frozen=True)
class Type:
    name: str
    element: "Type | None" = None
    rank: int = 1

    def __str__(self):
        rank = f",{self.rank}" if self.rank > 1 and not self.image else ""
        return f"{self.name}<{self.element}{rank}>" if self.element and self.name != "Depth" else self.name

    @property
    def array(self):
        """A value with a shape. An image is one with two axes and its own storage. Images add a layer axis."""
        return self.name in ("Array", "Image", "Images", "Depth")

    @property
    def image(self):
        return self.name in ("Image", "Images", "Depth")

    @property
    def value(self):
        """Copied on assignment, but lazily: only when one side changes."""
        return self.array or self.name == "Mesh"

    @property
    def resource(self):
        return self.value


I32, F32, BOOL, VOID = map(Type, ("i32", "f32", "bool", "void"))
I64 = Type("@i64")  # Host comparisons only. No record can have this name.
STRING = Type("string")
DEPTH = Type("Depth", F32, 2)
VEC2, VEC3, VEC4, MAT4 = map(Type, ("vec2", "vec3", "vec4", "mat4"))
COLOR = Type("Image", VEC4, 2)
VECTORS = {2: VEC2, 3: VEC3, 4: VEC4}
SCALARS = {"int": I32, "float": F32}
NUMERIC = SCALARS | {v.name: v for v in VECTORS.values()}


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    column: int
    text: str
    function: str = ""
    expanded: tuple[str, ...] = ()
    inside: str = ""  # The place in the library that this call reached.

    def label(self):
        owner = f" in {self.function}()" if self.function else ""
        return f"{self.file}:{self.line}:{self.column}{owner}"

    def show(self, reason=""):
        # Keep diagnostics short even for generated one-line programs.
        text = self.text.expandtabs(4)
        column = len(self.text[:self.column - 1].expandtabs(4))
        start = max(0, column - 64)
        code = text[start:start+128]
        detail = f"{self.label()}{reason}\n    {code}\n    {' ' * (column-start)}^"
        reached = f"\n  inside {self.inside}" if self.inside else ""
        return detail + reached + "".join(f"\n  expanded from {s}" for s in reversed(self.expanded))


def diagnostic(code, message, site):
    return f"VG {code}  " + (site.show("  " + message) if site else message)


@dataclass(frozen=True)
class Op:
    """A typed expression or statement. Regions own their statements in source order."""
    op: str
    type: Type = VOID
    args: tuple["Op", ...] = ()
    name: str = ""
    body: tuple["Op", ...] = ()
    # Source origin is metadata. It must never change substitution or CSE.
    site: Site | None = field(default=None, compare=False, repr=False)

    def walk(self):
        yield self
        for child in self.args + self.body:
            yield from child.walk()

    def effects(self):
        return effects(self, {})

    def dump(self, indent="", functions=None):
        if self.op in ("var", "literal", "global", "mesh", "image", "builtin_var"):
            name = repr(self.name) if self.op == "literal" and self.type == STRING else self.name
            return f"{name}:{self.type}"
        args = ", ".join(arg.dump() for arg in self.args)
        text = f"{indent}{self.op}{' ' + self.name if self.name else ''}({args})"
        if self.type != VOID:
            text += f" -> {self.type}"
        if self.op in ("parallel", "reduce", "scan", "vertices", "coverage", "call"):
            access = inspect(self, functions or {})
            if access.ordered:
                text += " [ordered]"
            uses = access.uses
            if uses:
                text += " [" + ", ".join(f"{mode} {name}" for name, mode in uses.items()) + "]"
        return "\n".join([text, *(stmt.dump(indent + "  ", functions) for stmt in self.body)])


def limited(compile):
    """A function that starts a part of the compiler. An expression can be too long for the recursion of its passes."""
    @wraps(compile)
    def checked(*args, **options):
        try:
            return compile(*args, **options)
        except RecursionError as error:
            site, trace = None, error.__traceback__
            while trace:  # The innermost place in the source that the passes had reached.
                for value in trace.tb_frame.f_locals.values():
                    value = value.site if isinstance(value, Op) else value
                    site = value if isinstance(value, Site) else site
                trace = trace.tb_next
        raise ValueError(diagnostic("E0101", "This expression is too long, save a part of it in a variable", site))
    return checked


@dataclass(frozen=True)
class Function:
    stage: str
    params: tuple[Op, ...]
    body: tuple[Op, ...]
    result: Type = VOID
    external: tuple[str, ...] | None = None  # One access mode per parameter, empty for values.
    writable: frozenset[str] = frozenset()
    provided: str = ""  # The name of an external function declared in lib/, which VG itself defines.
    owner: str = ""  # The GPU entry whose arrays this helper reads.

    @property
    def entry(self):
        return self.stage == "gpu" and self.result == VOID


@dataclass
class Mesh:
    vertex: Type
    vertices: tuple[Op, ...] = ()
    path: str = ""


PARTS = "layer", "level"  # Both name a place inside an image.


def resource_name(value):
    if value.op in ("share", *PARTS):
        return resource_name(value.args[0])
    return value.name + (".vertices" if value.type.name == "Mesh" else "")


def arguments(params, args, scope):
    """Resolve all reference parameters in the caller's scope before entering the callee."""
    return {resource_name(p): scope.get(resource_name(a), resource_name(a))
            for p, a in zip(params, args) if p.type.resource}


def helpers(program, *roots):
    """Every helper that these statements call, callees first."""
    result = {}

    def visit(stmt):
        for node in stmt.walk():
            if node.op == "call" and node.name not in result:
                fn = program.functions[node.name]
                for child in fn.body:
                    visit(child)
                result[node.name] = fn

    for root in roots:
        visit(root)
    return result


def branches(node):
    """Both bodies of an if. An else is its last statement."""
    if node.body and node.body[-1].op == "else":
        return node.body[:-1], node.body[-1].body
    return node.body, ()


def endings(body):
    """The last statement of every path, None where a path has none."""
    if body and body[-1].op == "if":
        return [s for branch in branches(body[-1]) for s in endings(branch)]
    return [body[-1] if body else None]


def ends(body, *ops):
    """Every path ends in one of these statements."""
    return all(s and s.op in ops for s in endings(body))


def step_first(body, step):
    """Run the step of the enclosing loop before each continue that belongs to it."""
    for s in body:
        if s.op == "continue":
            yield Op("block", body=(step, s))
        else:
            yield s if s.op in ("for", "while") else replace(s, body=tuple(step_first(s.body, step)))


def assigned_variable(node):
    """The variable that an assignment changes, perhaps only in one field or one part."""
    target = node.args[0]
    while target.op in ("member", *PARTS):
        target = target.args[0]
    return target


def updates(loop):
    """Does a loop over vertices change them?"""
    return any(n.op == "assign" and assigned_variable(n) == loop.args[0] for n in loop.walk())


def merge(uses, name, mode):
    if mode == "size":
        uses.setdefault(name, mode)
    else:
        uses[name] = mode if uses.get(name) in (None, "size", mode) else "read_write"


@dataclass
class Access:
    uses: dict = field(default_factory=dict)
    samples: dict[str, Site | None] = field(default_factory=dict)
    pixels: dict[str, Site | None] = field(default_factory=dict)  # Images sampled or read by subscript.
    cubes: dict[str, Site | None] = field(default_factory=dict)
    lengths: dict = field(default_factory=dict)
    ordered: bool = False
    writes_each: set = field(default_factory=set)
    conflicts: dict = field(default_factory=dict)


def effects(root, functions):
    return inspect(root, functions).uses


def inspect(root, functions):
    """One traversal for bindings, sampler order and stage legality."""
    access, visited = Access(), set()
    sampled = access.samples

    def mark(name, mode):
        merge(access.uses, name, mode)

    def visit(node, bindings):
        args = node.args
        if node.op in ("load", "sample") and args[0].type.image:
            image = resource_name(args[0])
            access.pixels.setdefault(bindings.get(image, image), node.site)
        if node.op == "load" and (args[0].type == DEPTH or args[0].op == "image"):
            node = replace(node, op="sample")  # These images are always bound whole.
        if node.op in ("instance", "load", "store", "length"):
            key = args[0].name
            access.lengths[bindings.get(key, key)] = None
        if node.op == "axis":
            args = args[1:]  # One axis reaches a kernel as an integer.
        if node.op in ("clear", "present"):
            name = resource_name(args[0])
            mark(bindings.get(name, name), "write" if node.op == "clear" else "read")
        elif node.op == "filter" and node.type != VOID:
            src = args[0].name
            mark(bindings.get(src, src), "read")
        elif node.op in ("map", "filter", "reduce", "scan") and not node.body:
            dst, *sources, expr = args
            mark(bindings.get(dst.name, dst.name), "write")
            for src in sources:
                if src.op != "filter":
                    mark(bindings.get(src.name, src.name), "read")
                    access.lengths[bindings.get(src.name, src.name)] = None
            args = tuple(src for src in sources if src.op == "filter") + (expr,)
        elif node.op in ("instance", "word", "reshape"):
            name = args[0].name
            mark(bindings.get(name, name), "read")
        elif node.op == "build":
            for src in args:
                mark(bindings.get(src.name, src.name), "read")
                access.lengths[bindings.get(src.name, src.name)] = None
        elif node.op == "length":
            name = args[0].name
            mark(bindings.get(name, name), "size")
        elif node.op == "checked_count" or (node.op == "valid" and args[0].type.array):
            mark(args[0].name, "read_write")
        elif node.op in ("reserve", "owned", "merge") or (node.op == "claim" and len(args) == 3):
            mark(args[0].name, "read_write")
        elif node.op == "publish":
            for dst in args[:-1]:
                mark(dst.name, "write")
        elif node.op in ("device_length", "intact"):
            mark(args[0].name, "read")
        elif node.op == "indirect":
            src, dst = args
            mark(src.name, "read")
            if src != dst:
                mark(dst.name, "write")
        elif node.op in ("load", "store"):
            name = args[0].name
            mark(bindings.get(name, name), "read" if node.op == "load" else
                 "read_write" if node.name else "write")
        elif node.op == "global":
            mark(node.name, "read")
        elif node.op == "assign":
            dest = assigned_variable(node)
            if dest.op == "global" or dest.type.array:
                mark(bindings.get(dest.name,dest.name), "read_write" if node.args[0].op in PARTS else "write")
            args = args[1:]
        elif node.op in ("vertices", "coverage"):
            mesh = resource_name(args[1])
            mark(bindings.get(mesh, mesh), "read_write" if node.op == "vertices" and updates(node) else "read")
            for target, tested in zip(attachments(node), args[3:]):
                mark(bindings.get(target.name, target.name),
                     "read" if tested.op == "in" else "write" if node.name == "clear" else "read_write")
        elif node.op == "sample":
            image = resource_name(args[0])
            sampled.setdefault(bindings.get(image, image), node.site)
            if node.name == "cube":
                access.cubes.setdefault(bindings.get(image, image), node.site)
            mark(bindings.get(image, image), "read")
        elif node.op == "call" and node.name in functions:
            for arg in args:
                visit(arg, bindings)
            fn = functions[node.name]
            actual = arguments(fn.params, args, bindings)
            if fn.external is not None:
                access.ordered = True
                for param, mode in zip(fn.params, fn.external):
                    if mode:
                        key = actual[param.name]
                        mark(key, mode)
                        access.lengths[key] = None
                return
            key = node.name, tuple(actual.values())
            if key not in visited:
                visited.add(key)
                for stmt in fn.body:
                    visit(stmt, actual)
            return
        for child in args:
            visit(child, bindings)
        for child in node.body:
            visit(child, bindings)

    visit(root, {})
    return access


def attachments(loop):
    """The images a draw uses as its target, without how it uses them."""
    targets = loop.args[3:] if loop.op == "coverage" else ()
    return tuple(t.args[0] if t.op in ("in", "smooth") else t for t in targets)


def colors(loop):
    return tuple(t for t in attachments(loop) if t.type.name not in ("Depth", "camera-depth"))


def legacy_targets(body):
    """Expand undeclared targets using only the original, adjacent-draw convention."""
    previous = ()
    for step in body:
        targets = step.args[3:] if step.op == "coverage" else ()
        if targets and targets[0].op == "image":
            step = replace(step, name="preserve" if targets == previous else "clear")
        previous = targets
        yield step


@dataclass
class Batch:
    function: str
    loops: list[Op] = field(default_factory=list)
    resources: dict[str, str] = field(default_factory=dict)
    arrays: list[tuple[str, Type, str]] = field(default_factory=list)
    output: str = ""  # The image to show if nothing is presented.
    accesses: list[Access] = field(default_factory=list)
    # output -> (input, copy old contents). None compares extents at dispatch.
    versions: dict[str, tuple[str, bool | None]] = field(default_factory=dict)
    owners: dict = field(default_factory=dict)    # per-dispatch write ownership
    sparse_keys: dict[str, str] = field(default_factory=dict)  # owner -> immutable keys
    fast: int | None = None       # The variant to launch when all of its tests hold.
    tests: tuple[Op, ...] = ()

    def origin(self, name):
        """The array that this name stands for before the launch."""
        return self.versions[name][0] if name in self.versions else name

    def storage_plan(self):
        for dst, (src, preserve) in self.versions.items():
            if preserve is None:
                action = f"dynamic overwrite if the range covers {src}, otherwise preserve by copy"
            elif preserve:
                action = "preserve by copy (full coverage not proven)"
            else:
                action = "overwrite (full coverage)"
            yield f"version {src} -> {dst} {action}, separate buffer for cross-lane reads"
        for helper, name in self.owners.items():
            keys = self.sparse_keys.get(helper)
            why = f"at most 2 slots per {keys} element" if keys else "computed index may need lane ownership"
            yield f"check writers {name} with {helper} ({why})"
        for access in self.accesses:
            for a, b in access.conflicts:
                yield f"check writers {a} / {b} (possible conflict at dispatch)"

    def row(self):
        modes = {"read": "r", "write": "w", "read_write": "rw"}
        return " ".join(["batch", str(len(self.loops)), self.output or "-",
                         *(f"{modes[mode]}:{name}" for name, mode in self.resources.items())])


def only(sizes):
    """The one number in this set of sizes. None is a size that only the run knows."""
    return next(iter(sizes)) if len(sizes) == 1 else None


def temporary(reserved, arrays, name, capacity, kind):
    """Reserve a fresh typed name, optionally backed by an array."""
    base, suffix = name, 0
    while name in reserved:
        suffix += 1
        name = f"{base}_{suffix}"
    reserved.add(name)
    if capacity is not None:
        arrays[name] = kind, capacity
    return Op("var", kind, name=name)


@dataclass
class Program:
    arrays: dict[str, tuple[Type, object]]  # The capacity is a number or, for a temporary, an expression of the CPU.
    values: dict[str, Op]
    functions: dict[str, Function]
    records: dict[str, dict[str, Type]] = field(default_factory=dict)
    meshes: dict[str, Mesh] = field(default_factory=dict)
    images: dict[str, str] = field(default_factory=dict)
    merge: bool = True
    eliminated: dict = field(default_factory=dict)
    # Both name an array by its function, or None if it is global.
    lengths: set[tuple] = field(default_factory=set)  # A launch may have written the length.
    capacities: dict[tuple, set] = field(default_factory=dict)  # Parameters and globals that are assigned another array.
    plan: list[Batch] = field(default_factory=list, init=False, repr=False)
    source: dict[str, Function] = field(default_factory=dict)
    fault: Op | None = None
    entering: dict[str, tuple[Op, ...]] = field(default_factory=dict)  # What a function does before its launches.
    exports: dict[str, str] = field(default_factory=dict)
    files: set = field(default_factory=set)
    startup: tuple[Op, ...] = ()
    levels: dict[str, Op] = field(default_factory=dict)  # scan level -> scanned array
    count_only: set[str] = field(default_factory=set)
    reserved: set[str] = field(default_factory=set)
    names: dict[str, str] = field(default_factory=dict)  # A temporary -> what a message calls it.
    sequential: dict[str, tuple[Op, Op, Op]] = field(default_factory=dict)
    target: str = ""
    sites: tuple[str, ...] = ()
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)  # Global arrays with several axes.
    formats: dict[str, str] = field(default_factory=dict)  # The Surface of each global image.
    axes: dict[str, Op] = field(default_factory=dict)  # Hidden kernel integer -> axis at entry.
    layout: object = None  # See codegen.Layout.

    def temporary(self, name, capacity, kind=Type("Array", I32)):
        return temporary(self.reserved, self.arrays, name, capacity, kind)

    def room(self, name, a):
        """The capacity of an array in this function, as a number or as an expression that each call evaluates."""
        sizes = self.capacities.get((name if a in self.functions[name].params else None, a.name))
        if sizes is None:
            return self.arrays[a.name][1]
        return only(sizes) or Op("capacity", I32, (a,))

    def steps(self, name):
        """All that a function does, with what the CPU prepares for its launches."""
        return *self.entering.get(name, ()), *self.functions[name].body

    def live(self, name):
        """Arrays of this function whose length may exist only on the device."""
        params = {p.name for p in self.functions[name].params}
        return {a for owner, a in self.lengths if owner == name or owner is None and a not in params}

    def changing(self, name):
        """Arrays of this function whose length can differ between two launches."""
        params = {p.name for p in self.functions[name].params}
        others = {a for owner, a in self.capacities if owner is None}
        return self.live(name) | others - params | {a for a, (_, n) in self.arrays.items() if isinstance(n, Op)}

    def fixed(self, name):
        """Global arrays that always have their declared length in this function."""
        other = self.changing(name) | {p.name for p in self.functions[name].params}
        return {a: info for a, info in self.arrays.items() if a not in other}

    def packets(self, name):
        """The length on the device of each array of a function that uses it."""
        return {s.args[1].args[0]: s.args[0] for s in self.entering.get(name, ())
                if s.op == "let" and s.args[1].op in ("grow", "packet")}

    @property
    def graphics(self):
        return bool(self.images) or any(
            n.op in ("coverage", "present") for fn in self.functions.values()
            for s in fn.body for n in s.walk())

    @property
    def interactive(self):
        return any(n.op == "builtin" and n.name == "nextFrame"
                   for fn in self.functions.values() for stmt in fn.body for n in stmt.walk())

    def effects(self, node):
        return effects(node, self.functions)

    def scalar_outputs(self):
        # Bounds checking may have wrapped the final store in a guard.
        return dict.fromkeys(write.args[0] for f in self.functions.values() for s in f.body
                             if s.op == "reduce" or (s.op == "parallel" and s.name == "scalar")
                             for write in s.body[-1].walk() if write.op in ("store", "assign"))

    def samples(self, loop):
        return list(inspect(loop, self.functions).samples)

    def batches(self):
        return self.plan

    def finalize(self, sequential=False):
        """Plan once, after all rewrites. Draws may share identical attachments."""
        from .access import check_parallel, stop_loops, unchecked
        from .collectives import integer_sum, serial
        from .shapes import flatten
        from .versions import version_loop
        batches = []
        for name, fn in self.functions.items():
            if not fn.entry:
                continue
            previous = ()
            for loop in fn.body:
                targets = loop.args[3:] if loop.op == "coverage" else ()
                # Draws that share samples are one pass by definition.
                if not targets or targets != previous or not self.merge and targets[0].op != "smooth":
                    batches.append(Batch(name))
                previous = targets
                batch = batches[-1]
                batch.loops.append(loop)
                if colors(loop) and (not name or targets[0].op == "image"):
                    batch.output = colors(loop)[0].name
        scopes = []
        for batch in batches:
            # Capture values by copy, but resolve array identities at the call site.
            params = self.functions[batch.function].params
            scope = {n: t for n, (t, _) in self.arrays.items()}
            scope.update((p.name, p.type) for p in params if p.type.array)
            scope.update((n.name, n.type) for n in self.packets(batch.function).values())
            scope.update((n, dst.type) for n, dst in self.levels.items())
            scopes.append(scope)
            for j, loop in enumerate(batch.loops):
                access = inspect(loop, self.functions)
                if loop.op == "parallel":
                    check_parallel(self, loop, access, batch.function)
                if loop.op in ("parallel", "scan"):
                    loop, access = version_loop(self, batch, loop, access, scope)
                if sequential and integer_sum(loop):
                    loop = serial(self, loop)
                    access = inspect(loop, self.functions)
                sources = {n: a for n, (a, _) in batch.versions.items()} | batch.owners
                sources = {n: Op("var", scope[a], name=a) for n, a in sources.items()}
                batch.loops[j] = flatten(self, loop, params, sources)
                batch.accesses.append(access)
        fault = self.fault  # Now every check is known.
        for name, fn in self.functions.items():
            if fn.stage == "gpu" and not fn.entry:
                body = Op("block", body=tuple(flatten(self, s) for s in fn.body))
                self.functions[name] = replace(fn, body=stop_loops(body, fault).body)
        for batch, scope in zip(batches, scopes):
            uses = {}
            params = {p for p in self.functions[batch.function].params if not p.type.resource}
            batch.loops = [stop_loops(loop, fault, params) for loop in batch.loops]
            for loop, access in zip(batch.loops, batch.accesses):
                if fault and fault.name in self.effects(loop):
                    scope[fault.name] = fault.type
                    merge(access.uses, fault.name, "read")
                for resource, mode in access.uses.items():
                    merge(uses, resource, mode)
            drawn = {n.name for loop in batch.loops for n in attachments(loop)}
            for resource, mode in uses.items():
                kind = scope.get(resource)
                if mode == "size" and (resource in self.images or kind and kind.image):
                    continue  # The size of an image reaches the shader as integers.
                if kind and resource not in drawn:
                    batch.arrays.append((resource, kind, mode))
                    continue
                if resource.endswith(".vertices") or resource in self.images or resource in scope:
                    batch.resources[resource] = mode
            first = batch.loops[0]
            if first.name == "clear":
                for target in attachments(first):
                    batch.resources[target.name] = "write"
        for batch in batches[:]:
            loop, tests = unchecked(batch.loops[0])
            if tests:
                batch.fast = len(batches)
                batches.append(replace(batch, loops=[loop], fast=None, tests=tests))
        self.plan = batches

    def dump(self, *, locations=False):
        lines = []
        if locations:
            lines.extend(f"site {i} {s.splitlines()[0]}" for i, s in enumerate(self.sites))
        for name, fields in self.records.items():
            lines.append(f"struct {name} " + ", ".join(f"{n}:{t}" for n, t in fields.items()))
        for name, mesh in self.meshes.items():
            lines.append(f"storage {name}: Mesh<{mesh.vertex}>({mesh.path or len(mesh.vertices)})")
        lines.extend(f"storage {name}: {kind}({count.dump() if isinstance(count, Op) else count})"
                     for name, (kind, count) in self.arrays.items())
        lines.extend(f"global {name} = {init.dump()}" for name, init in self.values.items())
        for name, fn in self.functions.items():
            params = ", ".join(("&" if p.name in fn.writable else "") + p.dump() for p in fn.params)
            prefix = ""
            if fn.external is not None:
                prefix = "extern "
                params = ", ".join((mode + " " if mode else "") + p.dump()
                                   for mode, p in zip(fn.external, fn.params))
            lines.append(f"{prefix}{fn.stage} @{name or '<static>'}({params}) -> {fn.result}")
            lines.extend(stmt.dump("  ", self.functions) for stmt in fn.body)
        from .flow import trace
        lines.extend(trace(self))
        for batch in self.plan:
            lines.extend(batch.storage_plan())
            lines.append(batch.row())
        return "\n".join(lines)
