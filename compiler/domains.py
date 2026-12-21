"""Logical lengths are inferred before fusion. Only the last pass assigns storage."""
from dataclasses import replace

from .flow import walk_calls
from .ir import I32, Op, Type


def infer_lengths(program):
    """A filter defines a new length. A map copies it, even across GPU calls."""
    arrays = program.arrays
    steps = [(fn, s) for fn in program.functions.values() if fn.entry for s in fn.body]
    dynamic = program.dynamic

    def define(fn, dst, src):
        if src in fn.params or dst in fn.params or not arrays[src.name][1]:
            raise ValueError("filter and its maps need top-level arrays with a known capacity")
        size = arrays[src.name][1]
        capacity = arrays[dst.name][1]
        if capacity is None:
            arrays[dst.name] = dst.type, size
        elif capacity < size:
            raise ValueError(f"{dst.name} capacity must be at least {size}")
        dynamic.add(dst.name)

    for fn, s in steps:
        if s.op == "filter":
            dst, src, _ = s.args
            if src == dst:
                raise ValueError("filter cannot compact in-place")
            define(fn, dst, src)

    if dynamic:
        # Declaration order need not match execution order.
        previous = 0
        while previous != len(dynamic):
            previous = len(dynamic)
            for fn, s in steps:
                if s.op == "map" and any(a.name in dynamic and a not in fn.params for a in s.args[1:-1]):
                    if len(s.args) != 3:
                        raise ValueError("A variable-length map needs a single input stream")
                    define(fn, s.args[0], s.args[1])
        for fn, s in steps:
            def variable(a):
                return a.name in dynamic and a not in fn.params
            if s.op == "filter" and variable(s.args[1]):
                raise ValueError("filter requires a fixed-length input")
            if s.op == "map" and variable(s.args[0]) and not variable(s.args[1]):
                raise ValueError("Cannot mix fixed and variable-length assignments")
            if s.op in ("scan", "reduce") and any(map(variable, s.args[:-1])):
                raise ValueError(f"{s.op} requires fixed-length arrays")
        program.dynamic_params = walk_calls(program)[1]
    for name, (_, capacity) in arrays.items():
        if capacity is None:
            raise ValueError(f"Cannot infer capacity for {name}: expected filter or map")


def bind_storage(program, temporary):
    """Bind both scalar results and length metadata in one late traversal."""
    targets = dict.fromkeys(s.body[-1].args[0] for fn in program.functions.values()
                            for s in fn.body if s.op == "reduce")
    if not (targets or program.dynamic):
        return
    zero = Op("literal", I32, name="0")
    scalars, initial = {}, []
    for target in targets:
        array = Op("var", Type("Array", target.type), name=target.name)
        scalars[target] = array
        program.arrays[array.name] = array.type, 1
        initial.append(Op("store", args=(array, zero, program.values.pop(target.name))))

    packets = {}
    for name, (kind, _) in list(program.arrays.items()):
        if name in program.dynamic:
            packet = temporary("vgCount_" + name, 4)
            packets[Op("var", kind, name=name)] = packet
            program.counts[name] = packet.name

    def bind(node):
        if node.op == "global" and node in scalars:
            return Op("load", node.type, (scalars[node], zero))
        if node.op in ("assign", "store") and node.args[0] in scalars:
            index = zero if node.op == "assign" else node.args[1]
            return Op("store", args=(scalars[node.args[0]], index, bind(node.args[-1])))
        if node.op == "publish":
            dst, n = node.args
            return replace(node, args=(commands[dst], bind(n)))
        if node.op == "length" and node.args[0] in commands:
            return Op("device_length", I32, (commands[node.args[0]],))
        if not node.args and not node.body:
            return node
        return replace(node, args=tuple(map(bind, node.args)), body=tuple(map(bind, node.body)))

    def lower(loop):
        if not commands:
            return bind(loop)
        if loop.op in ("scan", "reduce"):
            # Unresolved array parameters must pass fixedLength at the call site.
            return replace(loop, body=tuple(map(bind, loop.body)))
        if loop.op != "parallel":
            return bind(loop)
        index, count = loop.args[:2]
        src = count.args[0] if count.op == "length" else None
        dst = src
        if loop.name == "map" and src in commands:
            dst = loop.body[-1].args[0]
            if dst not in commands or (src in fn.params and dst != src):
                return replace(loop, body=tuple(map(bind, loop.body)))
        else:
            for node in loop.walk():
                if node.op not in ("load", "store") or node.args[1] != index:
                    continue
                a = node.args[0]
                if a in commands and a not in fn.params and a != src:
                    raise ValueError(f"Use range({a.name}.length()) to traverse {a.name}")
                if src in commands and src not in fn.params and a not in fn.params:
                    if program.arrays[a.name][1] < program.arrays[src.name][1]:
                        raise ValueError(f"Cannot prove range fits {a.name} capacity")
        if src in commands:
            size = Op("indirect", I32, (commands[src], commands[dst]), src.name)
            return replace(loop, args=(index, size), body=tuple(map(bind, loop.body)))
        return bind(loop)

    for name, fn in program.functions.items():
        if fn.stage == "cpu":
            commands = {}  # CPU length() observes the actual array handle.
            if scalars:
                prefix = tuple(initial) if name == "main" else ()
                program.functions[name] = replace(fn, body=prefix + tuple(map(bind, fn.body)))
            continue
        commands = {a: packet for a, packet in packets.items() if a not in fn.params}
        for p in fn.params:
            if p.name not in program.dynamic_params.get(name, ()):
                continue
            if not any(n.op == "length" and n.args[0] == p for s in fn.body for n in s.walk()):
                continue
            command = temporary("vgDomain_" + p.name, None)
            program.domains.setdefault(name, {})[command.name] = p.name
            commands[p] = command
        program.functions[name] = replace(fn, body=tuple(map(lower, fn.body)))
