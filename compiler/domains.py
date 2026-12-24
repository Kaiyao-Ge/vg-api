"""Logical lengths are inferred before fusion. Only the last pass assigns storage."""
from dataclasses import replace

from .access import any_layer, direct_accesses
from .flow import walk_calls
from .ir import F32, I32, Op, Type, diagnostic


def infer_lengths(program, pending, declarations):
    """Solve capacity bounds without equating a bound with a live element count."""
    arrays, dynamic = program.arrays, program.dynamic
    entries = [(name, fn) for name, fn in program.functions.items() if fn.entry]
    actuals, local_sizes, allocations = {}, {}, {}
    _, calls = walk_calls(program, actuals=actuals, local_sizes=local_sizes, allocations=allocations)
    # A formal sizing temporary storage may receive different fixed capacities.
    for name, fn in entries:
        for step in fn.body:
            if step.op in ("map", "filter", "scan"):
                dst, src = step.args[:2]
                if src in fn.params and (step.op == "filter" or arrays.get(dst.name, (None, 1))[1] is None):
                    program.dynamic_params.setdefault(name, set()).add(src.name)
    inferred = {a for a, (_, size) in arrays.items() if size is None}

    def origins(a):
        if a in fn.params:
            return actuals.get((name, a.name), ())
        return (a.name,)

    def variable(a):
        return ((a in fn.params and a.name in program.dynamic_params.get(name, ()))
                or any(key in dynamic for key in origins(a)))

    def capacity(key):
        while isinstance(local_sizes.get(key), str):
            key = local_sizes[key]
        return arrays[key][1] if key in arrays else local_sizes.get(key)

    def bound(a):
        sizes = [capacity(key) for key in origins(a)]
        return max(sizes) if sizes and all(sizes) else None

    def assign(dst, src):
        size = bound(src)
        if size and size > (capacity(dst) or 0):
            if dst not in inferred:
                raise ValueError(diagnostic("E0202", f"{dst} capacity must be at least {size}", step.site))
            arrays[dst] = arrays[dst][0], size

    # Definitions may appear after consumers. Each bound grows only to an
    # existing source capacity. A selection creates a fresh extent.
    previous = None
    while previous != (len(dynamic), arrays):
        previous = len(dynamic), arrays.copy()
        for name, fn in entries:
            for step in fn.body:
                if step.op not in ("map", "filter", "scan"):
                    continue
                dst, src = step.args[:2]
                if step.op == "filter":
                    if src == dst:
                        raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
                    if not origins(dst):
                        raise ValueError(diagnostic("E0202", "filter requires a distinct bounded output", step.site))
                if dst == src:
                    continue
                if step.op == "filter" or variable(src):
                    dynamic.update(origins(dst))
                for obj in origins(dst):
                    if obj in inferred or (obj in dynamic and dst not in fn.params):
                        assign(obj, src)
                if dst.name in pending:
                    assign(dst.name, pending[dst.name])

    for key, (_, size) in arrays.items():
        if not size:
            message = f"Cannot infer capacity for {key}: expected a bounded input"
            if key.startswith("vgInput_"):
                message = f"Unknown capacity: save the input of {key[8:]} in CPU scope first"
            raise ValueError(diagnostic("E0202", message, declarations.get(key)))
    # The unnamed result in sum(filter(a,p)) may hold any array bound to a. Only the sum reads it.
    for _, fn in entries:
        for step, use in zip(fn.body, fn.body[1:]):
            dst = step.args[0].name if step.op == "filter" and use.op == "reduce" else None
            if dst and dst not in declarations and step.args[0] in use.args:
                sizes = map(capacity, actuals.get((None, step.args[1].name), ()))
                arrays[dst] = arrays[dst][0], max([arrays[dst][1], *filter(None, sizes)])
    for (entry, param), args in actuals.items():
        if dynamic.intersection(args):
            program.dynamic_params.setdefault(entry, set()).add(param)
        if entry is not None and not program.functions[entry].entry:
            continue
        sizes = [capacity(k) for k in args]
        if entry is None or sizes and all(sizes):
            program.capacities[entry, param] = max(filter(None, sizes))

    # Attach the result length to each allocation, so aliases and returns
    # share it, while two calls to the same function get distinct storage.
    bounded = {allocations[k] for k in dynamic if k in allocations}
    def attach(s):
        if s.op == "let" and (name, s.args[0]) in bounded and s.args[1].op == "allocate":
            var, init = s.args
            return replace(s, args=(var, Op("bounded", var.type, (init,))))
        return replace(s, body=tuple(map(attach, s.body))) if s.body else s

    for name in {owner for owner, _ in bounded}:
        fn = program.functions[name]
        program.functions[name] = replace(fn, body=tuple(map(attach, fn.body)))

    # Track the identity of the length value, including across entry calls.
    # Joins break the proof. Two independent selections get distinct tokens.
    lengths = {}
    seen = {call[0] for call in calls if call}
    for name, _ in entries:
        if name not in seen:
            calls.extend((None, (name, {})))
    for call in calls:
        if call is None:
            lengths.clear()
            continue
        name, scope = call
        fn = program.functions[name]
        limits = {}

        def key(a):
            return scope.get(a.name, a.name)

        def objects(a):
            # A join may stand for several objects. Use only this call's
            # argument when its identity is known.
            obj = key(a)
            return {obj} if obj in origins(a) else set(origins(a))

        def token(a):
            obj = key(a)
            if obj not in dynamic and capacity(obj):
                return ("fixed", capacity(obj))
            return lengths.get(obj, obj)

        def equal(sources):
            if any(map(variable, sources)) and any(token(a) != token(sources[0]) for a in sources[1:]):
                raise ValueError(diagnostic("E0202", "Cannot prove equal lengths for " + ", ".join(a.name for a in sources), step.site))

        for step in fn.body:
            if step.op == "parallel" and len(step.args) > 2:
                equal([n.args[0] for n in step.args[1:]])
            if step.op not in ("map", "filter", "scan", "reduce"):
                continue
            dst, *sources, _ = step.args
            if step.op == "filter" and objects(dst) & objects(sources[0]):
                raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
            if step.op != "reduce" and (step.op == "filter" or variable(sources[0])):
                # Scratch storage may serve several calls. The result of this
                # call is bounded by its own input, not the largest allocation.
                src, out = key(sources[0]), key(dst)
                limit = limits.get(src, capacity(src)) or bound(sources[0])
                if dst in fn.params and limit and limit > (capacity(out) or 0):
                    raise ValueError(diagnostic("E0202", f"{dst.name} capacity must be at least {limit}", step.site))
                limits[out] = limit
            if (step.op != "reduce" and dst != sources[0] and variable(sources[0])
                    and not bound(sources[0])):
                raise ValueError(diagnostic("E0202", f"Cannot prove input capacity for {dst.name}", step.site))
            if step.op == "filter":
                lengths[key(dst)] = object()
            elif any(map(variable, sources)):
                equal(sources)
                if step.op == "reduce" and step.name != "sum":
                    raise ValueError(diagnostic("E0202", f"{step.name} requires fixed-length arrays", step.site))
                if step.op != "reduce":
                    lengths[key(dst)] = token(sources[0])
            elif step.op != "reduce" and variable(dst):
                raise ValueError(diagnostic("E0202", "Cannot mix fixed and variable-length assignments", step.site))


def inline_scalars(program):
    """Keep immutable expressions over parameters and fixed extents as values."""
    from .streams import substitute

    for name, fn in program.functions.items():
        if not fn.entry:
            continue
        live = program.dynamic | program.dynamic_params.get(name, set())

        def stable(x):
            if x.op in ("length", "axis"):
                return x.args[0].name not in live
            if x.op in ("+", "-", "*", "/", "neg", "cast"):
                return all(map(stable, x.args))
            return x.type in (I32, F32) and (x.op == "literal" or x in fn.params)

        values, body = {}, []
        for step in fn.body:
            step = substitute(step, values) if values else step
            if step.name == "scalar" and step.body[0].op == "store":
                dst, index, expr = step.body[0].args
                # Bound substitution growth for chains such as x = y+y.
                size = any_layer(expr)
                if dst not in fn.params and dst.name in program.arrays and stable(size) and sum(
                        1 for _ in size.walk()) <= 64:
                    values[Op("load", expr.type, (dst, index))] = size
                    if size == expr:
                        del program.arrays[dst.name]
                        continue
            body.append(step)
        if values:
            program.functions[name] = replace(fn, body=tuple(body))
            program.source[name] = program.functions[name]


def bind_scalars(program):
    """An addressable scalar result uses one element, independently of its location."""
    targets = [v for v in program.scalar_outputs() if not v.type.array]
    if not targets:
        return
    zero = Op("literal", I32, name="0")
    scalars, initial = {}, []
    for target in targets:
        array = Op("var", Type("Array", target.type), name=target.name)
        scalars[target] = array
        program.arrays[array.name] = array.type, 1
        initial.append(Op("store", args=(array, zero, program.values.pop(target.name))))

    if program.exports:
        program.startup += tuple(initial)

    def bind(node):
        if node.op == "global" and node in scalars:
            return Op("load", node.type, (scalars[node], zero))
        if node.op in ("assign", "store") and node.args[0] in scalars:
            index = zero if node.op == "assign" else node.args[1]
            return Op("store", args=(scalars[node.args[0]], index, bind(node.args[-1])))
        if not node.args and not node.body:
            return node
        return replace(node, args=tuple(map(bind, node.args)), body=tuple(map(bind, node.body)))

    for name, fn in program.functions.items():
        prefix = tuple(initial) if name == "main" else ()
        program.functions[name] = replace(fn, body=prefix + tuple(map(bind, fn.body)))


def bind_storage(program, temporary):
    """Vulkan consumes logical lengths as indirect dispatch commands."""
    if not program.dynamic and not program.rebound:
        return
    packets = {}
    arrays = program.arrays | {k: program.eliminated[k] for k in sorted(program.count_only)}
    for name, (kind, _) in arrays.items():
        if name in program.dynamic:
            packet = temporary("vgCount_" + name, 4)
            packets[Op("var", kind, name=name)] = packet
            program.counts[name] = packet.name

    def bind(node):
        if node.op == "publish":
            *outputs, n = node.args
            return replace(node, args=(*(commands[dst] for dst in outputs), bind(n)))
        if node.op == "length" and node.args[0] in commands:
            return Op("device_length", I32, (commands[node.args[0]],))
        if not node.args and not node.body:
            return node
        return replace(node, args=tuple(map(bind, node.args)), body=tuple(map(bind, node.body)))

    def lower(loop):
        if not commands or loop.op not in ("parallel", "scan", "reduce"):
            return bind(loop)
        index, count, *checks = loop.args
        src = count.args[0] if count.op == "length" else None
        dst = src
        if checks or loop.name == "map" or loop.op in ("scan", "reduce"):
            if loop.name == "map" or loop.op == "scan":
                dst = loop.body[-1].args[0]
            # Equal lengths are proven only for filter results. Otherwise the host requires fixed shapes.
            operands = {src, dst, *(n.args[0] for n in checks)} - ({dst} if dst.name in proven else set())
            if not {src, dst} <= commands.keys() or src.name not in proven and operands - {src}:
                return replace(loop, body=tuple(map(bind, loop.body)))
        elif src in commands and src not in fn.params and src.name not in program.rebound:
            for node in direct_accesses(loop):
                a = node.args[0]
                if a not in fn.params and a.name not in live and arrays[a.name][1] < arrays[src.name][1]:
                    raise ValueError(diagnostic("E0202", f"Cannot prove range fits {a.name} capacity", loop.site))
        if src in commands:
            packets = (commands[src], commands[dst])
            if loop.op == "reduce":
                # The host chooses groups from the capacity. The shader stops at the exact count.
                size = Op("device_length", I32, packets[:1], src.name)
            else:
                size = Op("indirect", I32, packets, src.name)
            return replace(loop, args=(index, size), body=tuple(map(bind, loop.body)))
        if count.op == "range" and not any(n.op == "var" and n.name in proven | reached for n in count.walk()):
            return replace(loop, body=tuple(map(bind, loop.body)))
        return bind(loop)

    for name, fn in program.functions.items():
        if fn.stage == "cpu":
            continue
        commands = {a: packet for a, packet in packets.items() if a not in fn.params}
        proven = program.dynamic - {p.name for p in fn.params} | program.dynamic_params.get(name, set())
        live = proven | program.rebound
        reached = program.dynamic_params.get(None, set())
        # The ranks of a filter take their length from its source.
        ranked = {s.args[1].args[0].name for s in fn.body if s.op == "scan" and s.body[-1].args[0].name in proven}
        rebound = [Op("var", arrays[k][0], name=k) for k in sorted(reached | ranked & program.rebound)
                   if k in arrays and not any(p.name == k for p in fn.params)]
        for p in (*fn.params, *rebound):
            if p not in rebound and p.name not in program.dynamic_params.get(name, ()):
                continue
            if not any(n.op in ("length", "publish", "store") and n.args[0] == p
                       for s in fn.body for n in s.walk()):
                continue
            command = temporary("vgDomain_" + p.name, None)
            program.domains.setdefault(name, {})[command.name] = p.name
            commands[p] = command
        program.functions[name] = replace(fn, body=tuple(map(lower, fn.body)))
