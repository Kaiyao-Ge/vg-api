"""Logical lengths are inferred before fusion. Only the last pass assigns storage."""
from dataclasses import replace

from .access import any_layer
from .flow import reach, walk_calls
from .ir import I32, Op, Type, diagnostic
from .streams import ZERO, defines, overwritten, substitute


def infer_lengths(program, declared, declarations, reached, used):
    """Solve capacity bounds without equating a bound with a live element count.

    Entries that nobody calls still define arrays. Only what the program reaches and uses is checked.
    """
    arrays, live = program.arrays, program.lengths
    entries = [(name, fn) for name, fn in program.functions.items() if fn.entry]
    _, calls, flow = walk_calls(program)
    inferred = {a for a, (_, size) in arrays.items() if size is None}
    lengths = {k: (size,) for k, size in flow.sizes.items() if isinstance(size, str)}
    extents = {k: {*flow.sources.get(k, ()), *lengths.get(k, ())} for k in flow.sources | lengths}

    def variables(function, a):
        """What an argument may stand for. Nobody may have called this function."""
        return flow.variables(function, a.name) if a not in program.functions[function].params else (
            flow.names.get((function, a.name), ()))

    def variable(keys):
        return any((None, k) in live for k in reach(flow.sources, keys))

    def capacities(keys, edges=extents):
        """All capacities that these values may have. None is one that only the run knows."""
        found = set()
        for k in reach(edges, keys):
            if k in arrays:
                found.update({arrays[k][1]} - {None})  # Still to be inferred.
            elif k in flow.sizes or k not in flow.sources:
                size = flow.sizes.get(k)
                if edges is flow.sources or not isinstance(size, str):
                    found.add(size if isinstance(size, int) else None)
        return found

    def bound(function, a):
        """The most elements an argument can have, if every caller tells. An assigned global checks at run time."""
        sizes = capacities(variables(function, a))
        known = sizes - {None}
        return max(known, default=None) if a not in program.functions[function].params or known == sizes else None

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
                if step.op == "filter" and dst == src and name in reached:
                    raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
                if dst == src:
                    continue
                keys = variables(name, src)
                for k in variables(name, dst):
                    if k in inferred:
                        arrays[k] = arrays[k][0], max(bound(name, src) or 0, arrays[k][1] or 0) or None
                    # An array without a declared length also takes the length of each result.
                    if step.op == "filter" or variable(keys) or k in inferred and (
                            k in flow.sources or capacities(keys) - {arrays[k][1]}):
                        live.add((None, k))

    for key, (_, size) in arrays.items():
        if not size and key in used:
            message = f"Cannot infer capacity for {key}: expected a bounded input"
            if key.startswith("vgInput_"):
                message = f"Unknown capacity: save the input of {key[8:]} in CPU scope first"
            raise ValueError(diagnostic("E0202", message, declarations.get(key)))
    assigned = {(None, k): {k} for k in flow.sources if k in arrays}
    for (function, a), keys in (flow.names | assigned).items():
        if variable(keys):
            live.add((function, a))
        sizes = capacities(keys)
        if function is None or program.functions[function].entry and None not in sizes:
            program.capacities[function, a] = max(sizes - {None}, default=0)
    program.lengths = {(function, a) for function, a in live if function is not None or a in arrays}

    # A temporary starts with zeros in every call. Its declaration is a launch only if its length varies.
    for name, fn in entries:
        body = tuple(s for s in fn.body if s.name != "declared" or (None, s.args[0].name) in live)
        program.functions[name] = program.source[name] = replace(fn, body=body)
        temporaries = dict.fromkeys(a for s in body for a in s.walk() if a.op == "var" and a.name in declared)
        for a in temporaries:
            if not defines(body, a):
                size = Op("literal", I32, name=str(arrays[a.name][1])), Op("builtin_var", name="ArrayUse::Gpu")
                fresh = Op("assign", args=(a, Op("allocate", a.type, size, a.name)))
                program.entering[name] = *program.entering.get(name, ()), fresh
    entries = [(name, program.functions[name]) for name, _ in entries]

    # Track the identity of the length value, including across entry calls.
    # Joins break the proof. Two independent selections get distinct tokens.
    known, exits = {}, []
    choices = {k: flow.sources[k] for k in flow.choices}
    seen = {call[0] for call in calls if isinstance(call, tuple)}
    for name, _ in entries:
        if name not in seen and name in reached:
            calls.extend((None, (name, {})))

    def token(key, known):
        if key in known:
            return known[key]
        sizes = capacities([key])
        fixed = len(sizes) == 1 and None not in sizes and not any((None, k) in live for k in reach(extents, [key]))
        return ("fixed", *sizes) if fixed else key

    for call in calls:
        if call is None:
            known = {}
            continue
        if call == "enter":
            exits.append([])
            continue
        if call == "return":
            exits[-1].append(known)
            known = known.copy()
            continue
        if call == "leave":
            # Two lengths are equal if they are equal on every way out.
            ways, known = exits.pop(), {}
            for key in {k for way in ways for k in way}:
                tokens = tuple(token(key, way) for way in ways)
                known[key] = tokens[0] if len(set(tokens)) == 1 else tokens
            continue
        name, scope = call
        if isinstance(scope, str):
            known[name] = token(scope, known)
            continue
        fn = program.functions[name]

        def key(a):
            return scope.get(a.name, a.name)

        def objects(a):
            """A value that is no variable of its own may be any of its sources."""
            return set(reach(choices, [key(a)]))

        # A read-only parameter keeps its value, even if a result goes to the same array.
        before = {p.name: token(key(p), known) for p in fn.params if p.type.array and p.name not in fn.writable}

        def length(a):
            return before[a.name] if a.name in before else token(key(a), known)

        def equal(sources):
            if any(variable([key(a)]) for a in sources) and len(set(map(length, sources))) > 1:
                raise ValueError(diagnostic("E0202", "Cannot prove equal lengths for " + ", ".join(a.name for a in sources), step.site))

        origin = {}  # A temporary has room for every caller. This call needs only what its own input holds.
        for step in fn.body:
            if step.op == "parallel" and len(step.args) > 2:
                equal([n.args[0] for n in step.args[1:]])
            if step.op not in ("map", "filter", "scan", "reduce"):
                continue
            dst, *sources, _ = step.args
            if step.op == "filter" and objects(dst) & objects(sources[0]):
                raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
            if step.op == "filter" and not bound(name, sources[0]):
                raise ValueError(diagnostic("E0202", f"Cannot prove input capacity for {dst.name}", step.site))
            if step.op != "reduce" and dst != sources[0] and variable([key(dst)]):
                # The entry compares the capacities that are not certain here.
                origin[dst] = origin.get(sources[0], sources[0])
                needed, room = capacities([key(origin[dst])], flow.sources), capacities([key(dst)])
                if None not in needed | room and min(needed, default=0) > max(room, default=0):
                    message = f"{key(dst)} capacity must be at least {min(needed)}"
                    raise ValueError(diagnostic("E0202", message, step.site))
            if step.op == "filter":
                known[key(dst)] = object()
                continue
            equal(sources)
            if step.op != "reduce":
                known[key(dst)] = length(sources[0])
            elif step.name != "sum" and variable([key(sources[0])]):
                raise ValueError(diagnostic("E0202", f"{step.name} requires fixed-length arrays", step.site))


def inline_scalars(program):
    """A value needs no storage if nothing that it reads changes before its last use."""
    for name, fn in program.functions.items():
        if not fn.entry:
            continue
        live, slots = program.live(name), set()  # Each of these scalar results is written once.
        counts = {n for s in fn.body if s.op == "parallel" for n in s.args[1].walk()}

        def stable(x, dst, later):
            reads = {n.args[0].name: "size" for n in x.walk() if n.op == "axis"} | program.effects(x)
            sizes = {k for k, mode in reads.items() if mode == "size"}
            read = reads.keys() - sizes
            return (sizes.isdisjoint(live) and read <= program.values.keys() | slots
                    and read.isdisjoint(overwritten(later, dst.name)))

        values, body = {}, []
        for i, step in enumerate(fn.body):
            step = substitute(step, values) if values else step
            dst = step.args[0] if step.op == "reduce" else step.body[0].args[0] if step.name == "scalar" else None
            if dst and dst.type.array and dst not in fn.params and dst.name in program.arrays:
                slots.add(dst.name)
                if step.op != "reduce":
                    *_, expr = step.body[0].args
                    value, size = Op("load", expr.type, (dst, ZERO)), any_layer(expr)
                    # Bound substitution growth for chains such as x = y+y. No launch size can call a function.
                    if (sum(1 for _ in size.walk()) <= 64 and stable(size, dst, fn.body[i+1:])
                            and not (value in counts and any(n.op == "call" for n in size.walk()))):
                        values[value] = size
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
