"""Decisions about host access are made after scalar forwarding and GPU fusion."""
from dataclasses import replace

from .flow import walk_calls
from .ir import F32, I32, Op
from .streams import substitute


def continuous(loop, fills=False):
    """Recognize one array traversed by a CPU loop, with no intervening observers. A fill only writes it."""
    init, test, step = loop.args
    if init.op != "let" or test.op != "<" or step.op != "assign" or len(loop.body) != 1:
        return
    i, start = init.args
    end = test.args[1]
    if (i.type != I32 or test.args[0] != i or step.args[0] != i or end == i
            or step.args[1] != Op("+", I32, (i, Op("literal", I32, name="1")))
            or start.op not in ("var", "literal", "global")
            or end.op not in ("var", "literal", "global", "length")):
        return

    stmt = loop.body[0]
    # A compound assignment binds its index once before reading the old value.
    if stmt.op == "sequence" and len(stmt.body) == 1 and stmt.body[0].op == "let":
        temp, value = stmt.body[0].args
        if value == i:
            stmt = substitute(stmt.args[0], {temp: i})
    if stmt.op not in ("assign", "let", "store", "call"):
        return
    if stmt.op in ("assign", "let") and (stmt.args[0] in (i, end) or stmt.args[0].type.resource):
        return
    loads = {}
    item = Op("builtin_var", name="vgItem")
    for node in stmt.walk():
        if (node.op == "call" and node.name != "print") or node.name == "nextFrame":
            return
        if node.op in ("sequence", "select", "word", "snapshot", "length", "allocate", "pack"):
            return
        if node.op == "load":
            a, index = node.args
            if index != i or a.op != "var" or a.type.element not in (I32, F32):
                return
            loads[node] = replace(item, type=node.type)
    if fills and not loads and stmt.op == "store" and stmt.args[1] == i:
        array = stmt.args[0]
        if array.op == "var" and array.type.element in (I32, F32):
            loads[Op("load", array.type.element, stmt.args[:2])] = replace(item, type=array.type.element)
    # Unconditional writes already coalesce in ArrayStore.
    if len(loads) != 1:
        return
    load, item = next(iter(loads.items()))
    array = load.args[0]
    if end.op == "length" and end.args[0] != array:
        return
    body = substitute(stmt, loads)
    if stmt.op == "store":
        if stmt.name or stmt.args[:2] != load.args:
            return
        body = Op("assign", args=(item, body.args[2]))
    return array, i, start, end, stmt.op == "store", body


def array_uses(program):
    """Summarize actual objects, including aliases and arguments across calls."""
    actuals = {}
    walk_calls(program, actuals=actuals)

    def keys(fn, name):
        return actuals.get((fn, name), {name})

    gpu, host, traversed, written, merged = (set() for _ in range(5))
    for batch in program.plan:
        for name, _, mode in batch.arrays:
            if mode != "size":
                gpu.update(keys(batch.function, name))
            if "write" in mode:
                written.update(keys(batch.function, name))
        for node in batch.loops[0].walk():
            if node.op == "merge":
                merged.update(keys(batch.function, node.args[0].name))
    for fn, function in program.functions.items():
        if function.stage != "cpu":
            continue
        if function.external is not None:
            for param, mode in zip(function.params, function.external):
                if mode:
                    objects = keys(fn, param.name)
                    host.update(objects)
                    host.update(program.counts[k] for k in objects if k in program.counts)
                    if "write" in mode:
                        written.update(objects)
        for step in function.body:
            for node in step.walk():
                if node.op in ("load", "store", "word"):
                    host.update(keys(fn, node.args[0].name))
                if node.op == "reshape":
                    gpu.update(keys(fn, node.args[0].name))  # Its elements continue under another shape.
                if node.op == "build":
                    gpu.update(*(keys(fn, a.name) for a in node.args))
                    host.update(*(keys(fn, a.name) for a in node.args[1:]))  # The indices are checked once.
                if node.op == "store":
                    written.update(keys(fn, node.args[0].name))
                if node.op == "for" and (span := continuous(node)):
                    traversed.update(keys(fn, span[0].name))
                if node.op in ("length", "load", "store"):
                    for obj in keys(fn, node.args[0].name):
                        if obj in program.counts:
                            host.add(program.counts[obj])

    def use(fn, name):
        objects = keys(fn, name)
        if objects & merged:
            return "Gpu"  # Every atomic on mapped memory would cross the bus.
        if not objects <= gpu or objects & traversed:
            return "Host"
        return "Shared" if objects & host else "Gpu"

    return use, written


def local_uses(node, function, use):
    """Attach the allocation site's hint only to the temporary host expression."""
    if node.op == "let" and node.args[0].type.name == "Array":
        var, value = node.args
        alloc = value.args[0] if value.op == "bounded" else value
        if alloc.op == "allocate":
            hint = Op("builtin_var", name="ArrayUse::" + use(function, var.name))
            alloc = replace(alloc, args=(*alloc.args, hint))
            value = replace(value, args=(alloc,)) if value.op == "bounded" else alloc
            return replace(node, args=(var, value))
    if node.body:
        return replace(node, body=tuple(local_uses(s, function, use) for s in node.body))
    return node
