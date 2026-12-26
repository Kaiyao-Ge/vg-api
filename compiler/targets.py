"""Turn one analyzed VG program into a plan for the selected execution target."""
from dataclasses import replace

from .access import fault_buffer
from .codegen import Layout
from .collectives import split_collectives
from .domains import bind_lengths, bind_scalars
from .values import forward_values
from .ir import MAT4, VECTORS, diagnostic
from .streams import substitute

TARGETS = ("vulkan", "native")


def reachable(program):
    """The functions that can run, each with the entry that needs it first. A caller comes before what it calls."""
    found = {}

    def visit(name, entry):
        if name not in found:
            found[name] = entry
            for n in (n for stmt in program.steps(name) for n in stmt.walk()):
                if n.op == "call" and n.name in program.functions:
                    visit(n.name, entry)

    for entry in program.exports or ["main" if "main" in program.functions else ""]:
        visit(entry, entry)
    return found


def graphical(node):
    return (node.op in ("coverage", "vertices", "sample", "present", "clear")
            or node.type.image or node.type.name == "Mesh")


def needs_gpu(program):
    return any(program.functions[name].entry or any(graphical(n) for s in program.steps(name) for n in s.walk())
               for name in reachable(program))


def check_compute(program):
    """Report what only a GPU can do, and drop what no entry needs."""
    objects, found = set(), reachable(program)
    for name, entry in found.items():
        gpu = program.functions[name].stage == "gpu"
        for stmt in program.steps(name):
            for n in stmt.walk():
                if n.op in ("var", "global"):
                    objects.add(n.name)
                kind = n.type.element if n.type.array else n.type
                fields = program.records.get(kind.name, {}).values()
                problem = ""
                if graphical(n):
                    problem = "requires graphics"
                elif gpu and any(t in (*VECTORS.values(), MAT4) for t in (kind, *fields)):
                    problem = f"uses unsupported type {kind} in a GPU function"
                if problem:
                    message = f"{program.target}: {entry} {problem} ({name})"
                    raise ValueError(diagnostic("E0102", message, n.site or stmt.site))
    program.functions = {n: f for n, f in program.functions.items() if n in found}
    program.arrays = {n: a for n, a in program.arrays.items() if n in objects}
    program.values = {n: v for n, v in program.values.items() if n in objects}
    program.meshes = {}
    program.startup = tuple(s for s in program.startup if s.args[0].name in objects)


def place_arrays(program):
    """A shader cannot pass arrays or images. A helper gets a copy for every set of them that an entry gives it."""
    copies = {}

    def place(node, owner):
        if not (node.args or node.body):
            return node
        args, body = (tuple(place(x, owner) for x in xs) for xs in (node.args, node.body))
        node = replace(node, args=args, body=body)
        fn = helpers.get(node.name) if node.op == "call" else None
        arrays = {p: a for p, a in zip(fn.params, args) if p.type.resource} if fn else {}
        if not arrays:
            return node
        key = owner, node.name, *arrays.values()
        if key not in copies:
            free = node.name not in program.functions
            name = copies[key] = node.name if free else program.temporary(node.name, None).name
            # The helper may use the name of such an array for a value of its own.
            taken = {a.name for a in arrays.values()}
            values = [*fn.params, *(n.args[0] for s in fn.body for n in s.walk() if n.op == "let")]
            names = {v: program.temporary(v.name, None, v.type) for v in values if v.name in taken} | arrays
            program.functions[name] = replace(
                fn, owner=owner, params=tuple(names.get(p, p) for p in fn.params if p not in arrays),
                body=tuple(place(substitute(s, names), owner) for s in fn.body))
        return replace(node, args=tuple(a for a in args if not a.type.resource), name=copies[key])

    helpers = {name: fn for name, fn in program.functions.items()
               if fn.stage == "gpu" and not fn.entry and any(p.type.resource for p in fn.params)}
    program.functions = {name: fn for name, fn in program.functions.items() if name not in helpers}
    for name, fn in list(program.functions.items()):
        if fn.stage == "gpu":
            program.functions[name] = replace(fn, body=tuple(place(s, name if fn.entry else "") for s in fn.body))


def adapt(ir, target, reference):
    if ir.target or target not in TARGETS:
        raise ValueError(f"Expected a logical program and a supported target, got {target}")
    if not (ir.exports or needs_gpu(ir)):
        target = "native"  # Without Vulkan. The runtime of a module was chosen with its C++ project.
    # Operations and functions are immutable. Only the rewritten tables need copying.
    program = replace(ir, target=target, functions=ir.functions.copy(), values=ir.values.copy(),
                      arrays=ir.arrays.copy(), files=ir.files.copy(), reserved=ir.reserved.copy(),
                      entering=ir.entering.copy(), levels={}, axes={})
    # The host keeps a capacity and a length for these, without elements.
    counted = {n: ir.eliminated[n] for n in sorted(ir.count_only)}
    if target == "native":
        check_compute(program)

        def unchecked(n):
            if n.op == "select" and n.args[0].op == "valid":
                n = n.args[1]
            return replace(n, args=tuple(map(unchecked, n.args)), body=tuple(map(unchecked, n.body)))

        # The host reads the extents of a launch and checks every subscript itself.
        for name, fn in program.functions.items():
            if fn.entry:
                program.functions[name] = replace(fn, body=tuple(
                    replace(s, args=tuple(map(unchecked, s.args))) for s in fn.body))
    else:
        def check(n):
            if not (n.args or n.body):
                return n
            args = tuple(map(check, n.args))
            if n.op == "valid":
                # Serial definitions also keep every check in the shader.
                args = (fault_buffer(program, program.temporary), *args[:2 if reference else None])
            return replace(n, args=args, body=tuple(map(check, n.body)))

        for name, fn in program.functions.items():
            if fn.stage == "gpu" and any(n.op == "valid" for s in fn.body for n in s.walk()):
                program.functions[name] = replace(fn, body=tuple(map(check, fn.body)))
    place_arrays(program)
    program.arrays.update(counted)
    bind_scalars(program)
    bind_lengths(program, program.temporary)
    if target == "vulkan":
        forward_values(program, program.temporary)
        split_collectives(program, reference)
    # Number checks after rewriting, including generated gather and range kernels.
    sites = {}

    def locate(n):
        if not (n.args or n.body):
            return n
        if n.op in ("valid", "checked_count"):
            text = n.site.show() if n.site else "generated check"
            n = replace(n, name=str(sites.setdefault(text, len(sites))))
        return replace(n, args=tuple(map(locate, n.args)), body=tuple(map(locate, n.body)))

    for name, fn in program.functions.items():
        if fn.stage == "gpu" and any(n.op in ("valid", "checked_count") for s in fn.body for n in s.walk()):
            program.functions[name] = replace(fn, body=tuple(map(locate, fn.body)))
    program.sites = tuple(sites)
    return program


def plan(program, reference):
    program.finalize(reference and program.target == "vulkan")
    program.layout = Layout(program)
    return program
