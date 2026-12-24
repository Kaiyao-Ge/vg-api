"""Turn one analyzed VG program into a plan for the selected execution target."""
from dataclasses import replace

from .access import fault_buffer
from .codegen import Layout
from .collectives import serial, split_collectives
from .domains import bind_lengths, bind_scalars
from .values import forward_values
from .ir import diagnostic

TARGETS = ("vulkan", "cpu-ref")


def check_compute(program):
    """Report the selected entry that needs unavailable hardware."""
    seen, objects, types = set(), set(), set()

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        fn = program.functions[name]
        for stmt in fn.body:
            for n in stmt.walk():
                if n.op in ("var", "global"):
                    objects.add(n.name)
                kind = n.type.element if n.type.array else n.type
                types.add(kind.name)
                if n.op == "call" and n.name in program.functions:
                    visit(n.name)
                if n.op in ("coverage", "vertices", "sample", "present", "clear", "insert") or n.type.image:
                    message = f"{program.target}: {entry} requires graphics ({name})"
                    raise ValueError(diagnostic("E0102", message, n.site or stmt.site))
                if n.op == "builtin" and n.name not in (
                        "seconds", "deltaTime", "nextFrame", "exp", "abs", "sqrt", "floor", "sin", "cos", "tan",
                        "atan", "log", "pow", "clamp", "min", "max", "textLength", "textAt"):
                    message = f"{program.target}: {entry} uses unsupported builtin {n.name}"
                    raise ValueError(diagnostic("E0102", message, n.site or stmt.site))
                fields = program.records.get(kind.name, {})
                if any(t.name in ("vec2", "vec3", "vec4", "mat4", "Mesh") for t in (kind, *fields.values())):
                    message = f"{program.target}: {entry} uses unsupported type {kind}"
                    raise ValueError(diagnostic("E0102", message, n.site or stmt.site))

    for entry in program.exports or ["main" if "main" in program.functions else ""]:
        visit(entry)
    program.functions = {n: f for n, f in program.functions.items() if n in seen}
    program.records = {n: r for n, r in program.records.items() if n in types}
    program.arrays = {n: a for n, a in program.arrays.items() if n in objects}
    program.values = {n: v for n, v in program.values.items() if n in objects}
    program.images, program.meshes, program.initializers = {}, {}, {}
    program.startup = tuple(s for s in program.startup if s.args[0].name in objects)


def specialize(ir, target="vulkan", reference=False):
    if ir.target or target not in TARGETS:
        raise ValueError(f"Expected a logical program and a supported target, got {target}")
    # Operations and functions are immutable. Only the rewritten tables need copying.
    program = replace(ir, target=target, functions=ir.functions.copy(), values=ir.values.copy(),
                      arrays=ir.arrays.copy(), files=ir.files.copy(), reserved=ir.reserved.copy(),
                      entering=ir.entering.copy(), levels={}, axes={})
    # The host keeps a capacity and a length for these, without elements.
    counted = {n: ir.eliminated[n] for n in sorted(ir.count_only)}
    if target == "cpu-ref":
        check_compute(program)

        def unchecked(n):
            if n.op == "select" and n.args[0].op == "valid":
                n = n.args[1]
            return replace(n, args=tuple(map(unchecked, n.args)))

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
    program.arrays.update(counted)
    bind_scalars(program)
    bind_lengths(program, program.temporary)
    if target == "vulkan":
        forward_values(program, program.temporary)
        split_collectives(program, (lambda loop: serial(program, loop)) if reference else None)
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
    program.finalize()
    program.layout = Layout(program)
    return program
