"""Logical lengths are inferred before fusion. Only the last pass assigns storage."""
from dataclasses import replace

from .access import any_layer, fault_buffer, publish_count
from .flow import follow, reach
from .ir import BOOL, I32, Op, Type, diagnostic, only
from .streams import ZERO, allocation, defines, expression, overwritten, substitute


def largest(sizes):
    """The largest of these numbers and expressions of the CPU."""
    known = [n for n in sizes if not isinstance(n, Op)]
    result = max(known) if known else None
    for n in sizes:
        if isinstance(n, Op):
            other = expression(result) if result else n
            result = n if other == n else Op("select", I32, (Op(">", BOOL, (n, other)), n, other))
    return result


def known_before(size, steps, program, name, capacity):
    """This length as an expression of the CPU at the call. None if the GPU computes a part of it."""
    values, written = {}, set()  # The numbers that the CPU can compute, and what the steps so far write.

    def known(x):
        return not any(n.op in ("call", "sequence") or n.op == "load" and n not in values
                       or n.op == "global" and n.name in written for n in x.walk())

    for s in steps:
        if s.name == "scalar" and s.body[-1].op == "store":
            slot, at, value = s.body[-1].args
            if known(value):
                values[Op("load", value.type, (slot, at))] = substitute(value, values)
        written.update(k for k, mode in program.effects(s).items() if "write" in mode)
    if not known(size):
        return None
    size = substitute(size, values)
    lengths = {n: expression(capacity(name, n.args[0])) for n in size.walk() if n.op == "length"}
    if any(n.args[0].name in program.live(name) for n in lengths):
        return None
    return substitute(size, lengths)


def infer_lengths(program, declared, declarations, reached, used, visible):
    """Solve capacity bounds without equating a bound with a live element count.

    A temporary has the capacity of what it is made from: a number if every call gives the same one, otherwise an
    expression that each call evaluates. A global array outlives the calls, so it needs a bound for all of them.
    Entries that nobody calls still define arrays. Only what the program reaches and uses is checked.
    `declared` names the temporaries that start with zeros, `visible` all that is not a temporary.
    """
    arrays, live, names = program.arrays, program.lengths, program.names
    entries, sized = [], {}  # A temporary -> the array whose length it was declared with.
    computed = {}  # A temporary -> the declaration that computes its length and the steps before.
    for name, fn in program.functions.items():
        if fn.entry:
            body = []
            for i, s in reversed([*enumerate(fn.body)]):
                # A declaration that the next use replaces, or that nobody uses, costs nothing.
                if s.op == "declared":
                    computed[s.args[0].name] = s, fn.body[:i]
                elif s.name != "declared" or not defines(body[::-1], s.args[0]):
                    body.append(s)
            entries.append((name, replace(fn, body=tuple(body[::-1]))))
            for s in fn.body:
                if s.name == "declared":
                    if s.op == "map":
                        sized[s.args[0]] = sized.get(s.args[1], s.args[1])
                    if not any(s.args[0] in x.walk() for x in body):
                        used.discard(s.args[0].name)
    flow = follow({name: fn for name, fn in program.source.items() if name in reached}, program.exports)
    flow.own.update((name, p.name) for name, fn in entries for p in fn.params)
    inferred = {(None, a) for a, (_, size) in arrays.items() if size is None and a not in computed}
    limits = {k: flow.sources.get(k, set()) | flow.limits.get(k, set()) for k in flow.sources | flow.limits}
    assigned = {k for k in limits | flow.sizes if k[0] is None and k[1] in arrays}
    temporaries = {a for _, a in inferred if a not in visible}
    made = {}  # Such a temporary -> what it is made from.
    for name, fn in entries:
        for step in fn.body:
            if step.op in ("map", "filter", "scan") and step.args[0].name in temporaries:
                dst, src = step.args[:2]
                src = sized.get(dst, src)
                made.setdefault(dst, {})[src] = None
                limits.setdefault((None, dst.name), set()).add(flow.variable(name, src.name))

    def variable(function, a, edges=flow.sources):
        return any(k in live for k in reach(edges, flow.variables(function, a)))

    def bounds(function, a):
        """Bounds of all values that a variable may have. None is one that only the run knows."""
        found = set()
        for owner, name in reach(limits, flow.variables(function, a)):
            found |= flow.sizes.get((owner, name), set())
            if owner is None and name in arrays:
                found |= {None} if name in computed else {arrays[name][1]} - {None}  # Still to be inferred.
        return found

    def capacities(function, a):
        """As above, but an array as long as another one has no known capacity if the length of that one varies."""
        shorter = any(k in live for _, x in reach(limits, flow.variables(function, a)) if isinstance(x, Op)
                      and (x.op == "reshape" or x.args[0].op == "length") for k in reach(flow.sources, [(_, x)]))
        return bounds(function, a) | ({None} if shorter else set())

    def origins(a):
        """The arrays that decide the capacity of a: parameters, global arrays and those with a length of their own."""
        return [x for x in reach(made, [a]) if x not in made]

    def rooms(function, a):
        return {x: only(capacities(function, x.name)) or Op("capacity", I32, (x,)) for x in origins(a)}

    def capacity(function, a):
        """Give a temporary its capacity as soon as the length of another one or a launch needs it."""
        if (a in made or a.name in computed) and not arrays[a.name][1]:
            if a in made:
                size = largest(dict.fromkeys(capacity(function, x) if x.name in computed else n
                                             for x, n in rooms(function, a).items()))
            else:
                step, before = computed[a.name]
                size = known_before(step.args[1], before, program, function, capacity)
                if not size:
                    message = (f"The length of {names[a.name]} must be known before the GPU starts. It can use "
                               "parameters, global values and lengths, but nothing that the GPU computes. Pass it as a "
                               "parameter, then the CPU waits for it")
                    raise ValueError(diagnostic("E0202", message, step.site))
            arrays[a.name] = a.type, size
        return program.room(function, a)

    def bound(function, a):
        """The most elements an argument can have, if every caller tells. An assigned global checks at run time."""
        sizes = bounds(function, a.name)
        known = sizes - {None}
        given = any(x in program.functions[function].params for x in origins(a))
        return max(known, default=None) if known == sizes or not given else None

    # Definitions may appear after consumers. Each bound grows only to an
    # existing source capacity. A selection creates a fresh extent.
    previous = None
    while previous != (len(live), arrays):
        previous = len(live), arrays.copy()
        for name, fn in entries:
            for step in fn.body:
                if step.op not in ("map", "filter", "scan"):
                    continue
                dst, src, *others = step.args[:-1]
                if step.op == "filter" and dst == src and name in reached:
                    raise ValueError(diagnostic("E0203", "filter cannot compact in-place", step.site))
                # A parameter gives every array that it may stand for the length of the result.
                varies = step.op == "filter" or any(variable(name, a.name) for a in (dst, src, *others))
                if dst in made:
                    if varies or len(set(rooms(name, dst).values())) > 1:
                        live.add((None, dst.name))
                    continue
                for k in flow.variables(name, dst.name):
                    new = k in inferred and dst != src
                    if new:
                        size = bound(name, src)
                        arrays[k[1]] = arrays[k[1]][0], max(size or 0, arrays[k[1]][1] or 0) or None
                    # An array without a declared length also takes the length of each result.
                    if varies or new and (k in assigned or variable(name, src.name, limits)
                                          or bounds(name, src.name) - {arrays[k[1]][1]}):
                        live.add(k)

    for function, a in flow.own | assigned:
        if variable(function, a):
            live.add((function, a))
        if function is None or program.functions[function].entry:
            program.capacities[function, a] = capacities(function, a)
    program.lengths = {(function, a) for function, a in live if function is not None or a in arrays}
    for name, fn in entries:
        for a in {a: None for s in fn.body for a in s.walk() if a.op == "var" and a.name in used}:
            if a in made or a.name in computed:
                capacity(name, a)
    for key, (_, size) in arrays.items():
        if not size and key in used:
            message = (f"Cannot infer capacity for {names.get(key, key)}: a global array needs an input whose length the "
                       f"compiler knows, or a number, as in {names.get(key, key)}(16)")
            raise ValueError(diagnostic("E0202", message, declarations.get(key)))
    # The CPU allocates a result before it calls the entry with the temporary that decides the capacity.
    sizes = {Op("capacity", I32, (Op("var", kind, name=a),)): expression(size)
             for a, (kind, size) in arrays.items() if size and a not in visible}
    for name, fn in program.functions.items():
        if fn.stage == "cpu":
            fn = replace(fn, body=tuple(substitute(s, sizes) for s in fn.body))
            program.functions[name] = program.source[name] = fn

    for name, fn in entries:
        # A temporary starts with zeros in every call. Its declaration is a launch only if its length varies.
        body = tuple(s for s in fn.body if s.name != "declared" or (None, s.args[0].name) in live)
        program.functions[name] = program.source[name] = replace(fn, body=body)
        fresh = {}
        for a in dict.fromkeys(a for s in body for a in s.walk() if a.op == "var" and a.name in declared | temporaries):
            size, zeros = arrays[a.name][1], not defines(body, a)
            if zeros or isinstance(size, Op):
                fresh[a] = allocation(a, size, zeros, declarations.get(a.name))

        checks, origin = {}, {}
        for step in body:
            if step.op == "reduce" and name in reached and step.name != "sum" and any(
                    variable(name, a.name) for a in step.args[1:-1]):
                raise ValueError(diagnostic("E0202", f"{step.name} requires fixed-length arrays", step.site))
            if step.op not in ("map", "filter", "scan"):
                continue
            dst, src = step.args[:2]
            origin[dst] = origin.get(src, src)  # Scratch storage may exceed what this call needs.
            if dst != src and (dst not in made or dst in sized) and variable(name, dst.name):
                pair = tuple(Op("capacity", I32, (a,)) for a in (origin[dst], dst))
                if pair[0] != pair[1]:
                    checks.setdefault(pair, Op("fits", args=pair, site=step.site))
        program.entering[name] = *program.entering.get(name, ()), *fresh.values(), *checks.values()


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
    program.entering = {name: tuple(map(bind, steps)) for name, steps in program.entering.items()}


def bind_lengths(program, temporary):
    """Before its launches, a function gives each result a length to write. Vulkan compares the lengths of a launch.

    Only the device knows some of them, so a launch of its own compares these and leaves the common count, or zero.
    """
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

    def extent(a):
        """Arrays share this object if one length was given to them, or if they were compared. Then it has a count."""
        return extents.setdefault(a, object())

    def lower(loop):
        """The device takes a live count from its packet. The host knows the others."""
        published = [a for n in loop.walk() if n.op == "publish" for a in n.args[:-1]]
        if loop.op not in ("parallel", "scan", "reduce") or loop.args[1].op != "length":
            yield bind(loop)
            extents.update(dict.fromkeys(published, object()))
            return
        index, *sizes = loop.args
        sources, body = {}, tuple(map(bind, loop.body))
        dst = loop.body[-1].args[0] if loop.name == "map" or loop.op == "scan" else None
        for size in sizes:
            sources.setdefault(extent(size.args[0]), size)
        common = next(iter(sources))
        src = next((n.args[0] for n in sizes if n.args[0].name in live), None)
        hosted = not src and (dst is None or dst.name not in live)
        if len(sources) > 1 and not hosted:
            if src or counts.keys() & sources.keys():
                n, *others = (Op("device_length", I32, (counts[e],)) if e in counts else bind(size)
                              for e, size in sources.items())
                for other in others:
                    n = Op("checked_count", I32, (fault_buffer(program, temporary), n, other), site=loop.site)
                common = object()
                counts[common], check = publish_count(temporary, n)
                extents.update({a: common for a, e in extents.items() if e in sources})
                yield check
            else:
                room, *others = (Op("capacity", I32, n.args) for n in sources.values())
                before.extend(Op("fits", args=(room, n), name="equal", site=loop.site) for n in others)
        extents.update(dict.fromkeys(published, object()))
        if dst:
            extents[dst] = common
        if hosted:
            yield replace(loop, body=body)
            return
        src = src or sizes[0].args[0]
        # After a difference the checked count is zero, while each array still has a length.
        count = counts.get(common) or packet(src)
        if loop.op == "reduce":
            # The host chooses groups from the capacity. The shader stops at the exact count.
            size = Op("device_length", I32, (count,), src.name)
        else:
            size = Op("indirect", I32, (count, packet(dst) if dst and dst.name in live else count), src.name)
        yield replace(loop, args=(index, size), body=body)

    # Helpers come first, so that a launch sees which lengths they read.
    for name, fn in sorted(program.functions.items(), key=lambda item: item[1].entry):
        if fn.stage != "gpu":
            continue
        owner = fn.owner or name
        live, before, extents, counts = program.live(owner), [], {}, {}
        steps = program.source[name].body if fn.entry and name in program.source else ()
        results = dict.fromkeys(s.args[0] for s in steps if s.op in ("map", "filter", "scan")
                                and s.args[0] != s.args[1] and s.args[0].name in live
                                and (s.args[0] in fn.params or s.args[0].name in program.arrays))
        if vulkan:
            fn = program.functions[name] = replace(fn, body=tuple(s for loop in fn.body for s in lower(loop)))
        if not fn.entry:
            continue
        uses = {(k, "write" in mode) for s in fn.body for k, mode in program.effects(s).items()}
        grown = {a: Op("grow", Type("Array", I32), (a,)) for a in results}
        # Only shaders read lengths from packets.
        before += (Op("let", args=(packet(a), grow)) if vulkan else grow for a, grow in grown.items())
        before += (Op("let", args=(p, Op("packet", p.type, (a,)))) for (owner, a), p in packets.items()
                   if owner in (None, name) and a not in results
                   and not uses.isdisjoint(((p.name, False), (p.name, True), (a.name, True))))
        program.entering[name] = (*program.entering.get(name, ()), *before)
