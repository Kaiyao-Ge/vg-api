"""Logical lengths are inferred before fusion. Only the last pass assigns storage."""
from dataclasses import replace

from .access import any_layer
from .flow import walk_calls
from .ir import F32, I32, Op, Type, diagnostic


def infer_lengths(program, pending, declarations):
    """Solve capacity bounds without equating a bound with a live element count."""
    arrays, live = program.arrays, program.lengths
    entries = [(name, fn) for name, fn in program.functions.items() if fn.entry]
    origins, slots, local_sizes = {}, {}, {}
    _, calls = walk_calls(program, origins=origins, slots=slots, local_sizes=local_sizes)
    assigned = {a for owner, a in origins if owner is None}
    inferred = {a for a, (_, size) in arrays.items() if size is None}

    def owner(a):
        return name if a in fn.params else None

    def written(a):
        """The variables that a result with this name goes to."""
        return slots.get((name, a.name), ()) if a in fn.params else (a.name,)

    def variable(a):
        return any((None, k) in live for k in origins.get((owner(a), a.name), (a.name,)))

    def declared(key):
        return arrays[key][1] if key in arrays else local_sizes.get(key)

    def capacity(key):
        while isinstance(size := declared(key), str):
            key = size
        return size

    def bound(a):
        """The most elements an argument can have, if every caller tells. An assigned global checks at run time."""
        sizes = [capacity(k) for k in origins.get((owner(a), a.name), (a.name,))]
        return max(filter(None, sizes), default=None) if a not in fn.params or all(sizes) else None

    # Definitions may appear after consumers. Each bound grows only to an
    # existing source capacity. A selection creates a fresh extent.
    previous = None
    while previous != (len(live), arrays):
        previous = len(live), arrays.copy()
        for name, fn in entries:
            for step in fn.body:
                if step.op not in ("map", "filter", "scan"):
                    continue
                dst, src = step.args[:2]
                if step.op == "filter" and dst == src:
                    raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
                if step.op == "filter" and not written(dst):
                    raise ValueError(diagnostic("E0202", "filter requires a distinct bounded output", step.site))
                if dst == src:
                    continue
                sizes = {capacity(k) for k in origins.get((owner(src), src.name), (src.name,))}
                for a in (src, pending[dst.name]) if dst.name in pending else (src,):
                    size = bound(a) or 0
                    for k in written(dst):
                        most = declared(k)
                        if k in inferred:
                            arrays[k] = arrays[k][0], max(size, most or 0) or None
                        elif (None, k) in live and k not in assigned and isinstance(most, int) and size > most:
                            raise ValueError(diagnostic("E0202", f"{k} capacity must be at least {size}", step.site))
                # An array without a declared length also takes the length of each result.
                live.update((None, k) for k in written(dst) if step.op == "filter" or variable(src)
                            or k in inferred and (k in assigned or sizes - {None, arrays[k][1]}))

    for key, (_, size) in arrays.items():
        if not size:
            message = f"Cannot infer capacity for {key}: expected a bounded input"
            if key.startswith("vgInput_"):
                message = f"Unknown capacity: save the input of {key[8:]} in CPU scope first"
            raise ValueError(diagnostic("E0202", message, declarations.get(key)))
    for (function, a), keys in origins.items():
        if any((None, k) in live for k in keys):
            live.add((function, a))
        sizes = [capacity(k) for k in keys]
        if a in arrays if function is None else program.functions[function].entry and all(sizes):
            program.capacities[function, a] = max(filter(None, sizes))
    program.lengths = {(function, a) for function, a in live if function is not None or a in arrays}

    # Track the identity of the length value, including across entry calls.
    # Joins break the proof. Two independent selections get distinct tokens.
    lengths = {}
    seen = {call[0] for call in calls if call}
    for name, _ in entries:
        if name not in seen:
            calls.extend((None, (name, {})))

    def token(key):
        size = key
        while isinstance(size, str) and size not in assigned and (None, size) not in live:
            size = declared(size)
        return lengths.get(key, ("fixed", size) if isinstance(size, int) else key)

    for call in calls:
        if call is None:
            lengths.clear()
            continue
        name, scope = call
        if isinstance(scope, str):
            lengths[name] = token(scope)
            continue
        fn = program.functions[name]

        def key(a):
            return scope.get(a.name, a.name)

        def objects(a):
            # A join may stand for several variables. Use only this call's
            # argument when its identity is known.
            return {key(a)} if key(a) in written(a) else set(written(a))

        def equal(sources):
            if any(map(variable, sources)) and len({token(key(a)) for a in sources}) > 1:
                raise ValueError(diagnostic("E0202", "Cannot prove equal lengths for " + ", ".join(a.name for a in sources), step.site))

        for step in fn.body:
            if step.op == "parallel" and len(step.args) > 2:
                equal([n.args[0] for n in step.args[1:]])
            if step.op not in ("map", "filter", "scan", "reduce"):
                continue
            dst, *sources, _ = step.args
            if step.op == "filter":
                if objects(dst) & objects(sources[0]):
                    raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
                if not bound(sources[0]):
                    raise ValueError(diagnostic("E0202", f"Cannot prove input capacity for {dst.name}", step.site))
                lengths[key(dst)] = object()
                continue
            equal(sources)
            if step.op != "reduce":
                lengths[key(dst)] = token(key(sources[0]))
            elif step.name != "sum" and variable(sources[0]):
                raise ValueError(diagnostic("E0202", f"{step.name} requires fixed-length arrays", step.site))


def inline_scalars(program):
    """Keep immutable expressions over parameters and fixed extents as values."""
    from .streams import substitute

    for name, fn in program.functions.items():
        if not fn.entry:
            continue
        live = program.live(name)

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


def bind_lengths(program, temporary):
    """Before its launches, a function checks the capacity of each result and gives it a length to write."""
    vulkan, packets = program.target == "vulkan", {}

    def packet(a):
        key = owner if a in program.functions[owner].params else None, a
        if key not in packets:
            packets[key] = temporary("vgLength_" + a.name, None)
        return packets[key]

    def bind(node):
        if node.op == "publish":
            *outputs, n = node.args
            return replace(node, args=(*map(packet, outputs), bind(n)))
        if node.op == "length" and node.args[0].name in live:
            return Op("device_length", I32, (packet(node.args[0]),))
        if node.op == "store" and node.args[0].name in live:
            packet(node.args[0])  # A new version may need it.
        if not node.args and not node.body:
            return node
        return replace(node, args=tuple(map(bind, node.args)), body=tuple(map(bind, node.body)))

    def lower(loop):
        """The device takes a live count from its packet. The host knows the others."""
        if loop.op not in ("parallel", "scan", "reduce") or loop.args[1].op != "length":
            return bind(loop)
        index, *sizes = loop.args
        dst = loop.body[-1].args[0] if loop.name == "map" or loop.op == "scan" else None
        sources = [n.args[0] for n in sizes if n.args[0] != dst] or [dst]
        # The lengths are proven equal if one of them is live.
        src = next((a for a in sources if a.name in live), None)
        if not src and (dst is None or dst.name not in live):
            return replace(loop, body=tuple(map(bind, loop.body)))
        if not src:
            src = sources[0]
            for a in sources[1:]:
                before.extend(Op("fits", args=pair, site=loop.site) for pair in ((src, a), (a, src)))
        if loop.op == "reduce":
            # The host chooses groups from the capacity. The shader stops at the exact count.
            size = Op("device_length", I32, (packet(src),), src.name)
        else:
            size = Op("indirect", I32, (packet(src), packet(dst if dst and dst.name in live else src)), src.name)
        return replace(loop, args=(index, size), body=tuple(map(bind, loop.body)))

    # Helpers come first, so that a launch sees which lengths they read.
    for name, fn in sorted(program.functions.items(), key=lambda item: item[1].entry):
        if fn.stage != "gpu":
            continue
        owner = fn.owner or name
        live, before, bounds, results = program.live(owner), [], {}, []
        for step in program.source[name].body if fn.entry and name in program.source else ():
            if step.op in ("map", "filter", "scan"):
                dst, src = step.args[:2]
                bounds[dst] = bounds.get(src, src)  # Scratch storage may exceed what this call needs.
                if dst.name in live and dst != src and (dst in fn.params or dst.name in program.arrays):
                    before.append(Op("fits", args=(bounds[dst], dst), site=step.site))
                    results.append(dst)
        if vulkan:
            fn = program.functions[name] = replace(fn, body=tuple(map(lower, fn.body)))
        if not fn.entry:
            continue
        uses = {(k, "write" in mode) for s in fn.body for k, mode in program.effects(s).items()}
        before += (Op("let", args=(packet(a), Op("grow", packet(a).type, (a,)))) for a in dict.fromkeys(results))
        before += (Op("let", args=(p, Op("packet", p.type, (a,)))) for (owner, a), p in packets.items()
                   if owner in (None, name) and a not in results
                   and not uses.isdisjoint(((p.name, False), (p.name, True), (a.name, True))))
        program.entering[name] = (*program.entering.get(name, ()), *before)
