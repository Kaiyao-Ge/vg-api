"""A stream operation holds (destination, *sources, element expression)."""
from collections import Counter
from dataclasses import replace

from .flow import stream_edges
from .ir import I32, VOID, Function, Op, Type, diagnostic, inspect

STREAM_OPS = ("map", "reduce", "scan")
ZERO, ONE = (Op("literal", I32, name=name) for name in "01")


def expression(n):
    return n if isinstance(n, Op) else Op("literal", I32, name=str(n))


def allocation(a, size, zeros=False, site=None):
    """A size that the compiler knows needs new zeros only. Any other temporary lives as long as the call."""
    use = Op("builtin_var", name="ArrayUse::Gpu" if zeros else "ArrayUse::Overwrite")
    fresh = Op("allocate", a.type, (expression(size), use), a.name, site=site)
    return Op("let" if isinstance(size, Op) else "assign", args=(a, fresh))


def single(*statements, name=""):
    return Op("parallel", args=(Op("builtin_var", I32, name="vgIndex"), ONE),
              body=statements, name=name)


def element(origin):
    # Equal element types do not imply equal inputs. Vertices share one mesh origin.
    return Op("input", origin.type.element, () if origin.type.name == "Mesh" else (origin,))


def stream(origin):
    return Op("stream", Type("Stream", origin.type.element), (origin, element(origin)))


def defines(steps, array):
    """Is every element new after the first of these steps that uses the array? An unused one needs no value."""
    step = next((s for s in steps if array in s.walk()), None)
    return not step or (step.op in ("map", "filter", "scan") and step.args[0] == array
                        and not any(array in x.walk() for x in step.args[1:]))


def substitute(expr, bindings):
    if expr in bindings or not (expr.args or expr.body):
        return bindings.get(expr, expr)
    return replace(expr, args=tuple(substitute(a, bindings) for a in expr.args),
                   body=tuple(substitute(s, bindings) for s in expr.body))


def rename(node, names):
    if node.name in names and node.op in ("var", "mesh", "global", "call"):
        node = replace(node, name=names[node.name])
    if not (node.args or node.body):
        return node
    return replace(node, args=tuple(rename(a, names) for a in node.args),
                   body=tuple(rename(s, names) for s in node.body))


def expanded(program, name, site):
    """A function of the library as if this place had expanded it, with temporaries of its own."""
    fn = program.library[name]
    own = [n.args[0].name for s in fn.body for n in s.walk() if n.op in ("let", "scan")]
    names = {name: program.temporary(name, None).name for name in own}

    def place(node):
        return replace(node, args=tuple(map(place, node.args)), body=tuple(map(place, node.body)),
                       site=replace(site, inside=node.site.inside) if site and node.site else node.site)

    return replace(fn, body=tuple(place(rename(s, names)) for s in fn.body))


def overwritten(steps, name):
    """All that these steps write before their last use of this name, and whether that can change a length."""
    found, written = {}, {}

    def write(node):
        resized = node.op in ("map", "filter", "scan") and node.args[0].type.rank == 1
        written.update((k, resized or written.get(k, False))
                       for k, mode in inspect(node, {}).uses.items() if "write" in mode)

    def visit(node):
        if node.op in ("for", "while", "coverage") or node.op == "filter" and node.type == VOID:
            write(node)  # A later pass reads what an earlier one wrote. A filter or draw cannot read its target.
        for child in node.args + node.body:
            visit(child)
        if node.name == name:
            found.update(written)
        if node.op in ("store", "merge"):
            write(node)

    steps = list(steps)
    while steps and all(n.name != name for n in steps[-1].walk()):
        steps.pop()
    for step in steps:
        visit(step)
        write(step)
    return found


def pointwise(expr, program):
    # Beyond the element inputs we only allow immutable value snapshots.
    return all(name in program.values and mode == "read"
               for name, mode in program.effects(expr).items())


def extent_of(array, arrays):
    # A parameter's length is equal to itself, even when its value is unknown.
    if array.name not in arrays:
        return array
    size = arrays[array.name][1]
    return size.args[0] if isinstance(size, Op) and size.op == "capacity" else size


def infer_map(loop, arrays, program, bindings):
    """Lift only whole-array loops where all reads and the store use this index."""
    if loop.op != "parallel" or not loop.body:
        return None
    index, count = loop.args[:2]
    store = loop.body[-1]
    if store.op != "store" or store.name or store.args[1] != index:
        return None
    dst, _, expr = store.args
    # Inline single-use locals only. Never drop a statement or duplicate its work.
    for stmt in reversed(loop.body[:-1]):
        if stmt.op != "let":
            return None
        var, value = stmt.args
        if sum(n == var for n in expr.walk()) != 1:
            return None
        expr = substitute(expr, {var: value})

    reads = {n: element(n.args[0]) for n in expr.walk() if n.op == "load"}
    if not reads or any(r.name or r.args[1] != index for r in reads):
        return None
    expr = substitute(expr, reads)
    if index in expr.walk() or not pointwise(expr, program):
        return None

    # Bind before proving coverage. A legal prefix write is not a map.
    sources = tuple(dict.fromkeys(bindings.get(r.args[0], r.args[0]) for r in reads))
    dst = bindings.get(dst, dst)
    count = substitute(count, bindings)
    if count.op == "length":
        # Equal capacities prove nothing about a device-produced extent.
        if (None, count.args[0].name) in program.lengths:
            return None
        size = extent_of(count.args[0], arrays)
    elif count.op == "literal":
        size = int(count.name)
    else:
        return None
    if any(extent_of(a, arrays) != size for a in (dst, *sources)):
        return None
    return Op("map", args=(dst, *sources, substitute(expr, bindings)), site=loop.site)


def domain(step):
    # Maps and scans preserve length. A reduction produces one scalar.
    return step.args[1:-1] if step.op == "reduce" else step.args[:-1]


def materialize(steps, arrays, live, removed=()):
    """Give each write a fresh element value, then inline single-use expressions."""
    index = Op("builtin_var", I32, name="vgIndex")
    latest, definitions = {}, []
    for step, (sources, (dst, version)) in zip(steps, stream_edges(steps)):
        expr = step.args[-1]
        inputs = {element(a): definitions[v - 1][0] if v else Op("load", a.type.element, (a, index))
                  for a, v in sources}
        result = Op("builtin_var", expr.type, name=f"vgStep{version - 1}")
        definitions.append((result, substitute(expr, inputs)))
        # Keep the final write last, even when a scan overwrites an earlier map.
        latest.pop(dst, None)
        latest[dst] = result

    outputs = {a: v for a, v in latest.items() if a not in removed}
    uses = Counter(n for _, expr in definitions for n in expr.walk() if n.op == "builtin_var")
    uses.update(outputs.values())
    body, inline = [], {}
    for var, expr in definitions:
        expr = substitute(expr, inline)
        # Finish all reads before publishing multiple outputs, including in-place writes.
        if uses[var] > 1 or (len(outputs) > 1 and var in outputs.values()):
            body.append(Op("let", args=(var, expr)))
        else:
            inline[var] = expr
    last = steps[-1]
    for dst, var in outputs.items():
        value = inline.get(var, var)
        if last.op == "reduce" and dst == last.args[0]:
            if not dst.type.array:
                body.append(Op("assign", args=(dst, value)))
                continue
            address = Op("literal", I32, name="0")
        else:
            address = index
        body.append(Op("store", args=(dst, address, value)))

    # Only arrays with storage outside the group have a length to give. Known lengths were compared before.
    # A live result takes the length of the inputs. If it is one of them, its old length gives the count.
    old = {a for inputs, _ in stream_edges(steps) for a, version in inputs if not version}
    grown = {step.args[0] for step in steps if step.args[0].name in live and step.op != "reduce"}
    bounds = [next((step.args[0] for step in steps if step.args[0] in old & grown), steps[0].args[1])]
    for step in steps:
        if (any(a.name not in arrays or a.name in live for a in domain(step))
                or len({arrays[a.name][1] for a in domain(step)}) > 1):
            bounds.extend(a for a in domain(step) if a in old or a not in grown and a not in removed)
    sizes = tuple(Op("length", I32, (a,)) for a in dict.fromkeys(bounds))
    if last.op in ("reduce", "scan"):
        return Op(last.op, args=(index, *sizes), name=last.name, body=tuple(body), site=last.site)
    return Op("parallel", args=(index, *sizes), name="map", body=tuple(body), site=last.site)


def check_lengths(node, arrays, shapes):
    sizes = {shapes.get(a.name, arrays[a.name][1]) for a in domain(node) if a.name in arrays}
    sizes = {n for n in sizes if not isinstance(n, Op)}
    if len(sizes) > 1:
        message = f"{node.op} requires equal lengths for " + ", ".join(a.name for a in domain(node))
        raise ValueError(diagnostic("E0202", message, node.site))


def stream_at(stmt, arrays, program, fuse):
    """Resolve a stream operation without moving any CPU work onto the GPU."""
    if stmt.op in STREAM_OPS or stmt.op == "filter":
        return stmt
    if stmt.op == "parallel" and fuse:
        return infer_map(stmt, arrays, program, {})
    if stmt.op != "call" or stmt.name not in program.functions:
        return None
    fn = program.functions[stmt.name]
    if not fn.entry or len(fn.body) != 1:
        return None
    if any(n.op not in ("var", "global", "literal", "cast", "neg")
           for arg in stmt.args for n in arg.walk()):
        return None
    if any(a.type.array and (a.name not in arrays or (None, a.name) in program.lengths) for a in stmt.args):
        return None  # Locals and returned handles can alias any live storage.
    bindings = dict(zip(fn.params, stmt.args))
    if fn.body[0].op in STREAM_OPS:
        return substitute(fn.body[0], bindings)
    if fuse:
        return infer_map(fn.body[0], arrays, program, bindings)


def fused_call(functions, calls, steps):
    # Main's arrays are globals. Capture only the scalar/value locals by value.
    params = tuple(dict.fromkeys(n for node in steps for n in node.walk()
                                 if n.op == "var" and not n.type.array))
    name = "fused_" + "_".join(c.name for c in calls)
    while name in functions:
        name += "_next"
    functions[name] = Function("gpu", params, steps)
    return Op("call", args=params, name=name, site=calls[0].site)


def groups(body, operations, arrays, dynamic):
    """A producer and every consumer of its value must share one interval."""
    ends = list(range(len(body)))
    barrier, size = 0, None
    for i, (inputs, output) in enumerate(stream_edges(operations)):
        step = operations[i]
        if not step:
            barrier = i + 1
            continue
        dst, _ = output
        if any(a.name in dynamic for a in domain(step)):
            # Fuse only pairs with a single proven input edge. A compacted
            # value has a different index, so never span filter -> map -> sum.
            prev = operations[i - 1] if i else None
            if (prev and inputs == ((prev.args[0], i),) and dst != prev.args[0]
                    and (i < 2 or ends[i - 2] != i - 1)
                    # Scatter may write a different index before another lane reads it.
                    and ((prev.op == "filter" and step.op == "map"
                          and prev.args[1] != dst and prev.args[1].name in arrays) or
                         (prev.op == "map" and step.op in ("reduce", "scan")))):
                ends[i - 1] = i
            barrier = i + 1
            continue
        if any(a.name not in arrays for a in domain(step)):
            # Unknown aliases permit only the adjacent, same-object tail.
            prev = operations[i - 1] if i else None
            if prev and prev.op == "map" and inputs == ((dst, i),):
                ends[i - 1] = i
            barrier = i + 1
            continue
        length = arrays[inputs[0][0].name][1]
        if size != length:
            barrier, size = i, length
        for _, producer in inputs:
            if producer > barrier:
                ends[producer - 1] = i
        if step.op != "map":
            barrier = i + 1  # A scan/reduction must complete before its consumers.

    # Merge overlapping intervals, including two producers feeding the same join.
    start = end = 0
    for i, last in enumerate(ends):
        end = max(end, last)
        if i == end:
            yield body[start:i + 1], operations[start:i + 1]
            start = i + 1


def known_arrays(program, fn):
    params = {p.name for p in fn.params}
    return {n: v for n, v in program.arrays.items() if n not in params and (None, n) not in program.capacities}


def internal_arrays(functions, regions):
    """All surviving callers, helper bodies and fusion intervals share one liveness check.

    A parameter belongs to the caller, and is not the global array of the same name.
    """
    visible, lengths = set(), set()
    standalone_filters, filtered, other_writes = set(), set(), set()

    def note(found, *arrays):
        found.update(set(arrays) - params)

    def observe(node):
        if node.op == "length":
            note(lengths, node.args[0])
            return
        if node.type.array:
            note(visible, node)
        for child in node.args + node.body:
            observe(child)

    for name, fn in functions.items():
        params = set(fn.params)
        for group in regions.get(name, fn.body):
            if isinstance(group, Op):
                if group.op == "filter":
                    note(standalone_filters, group.args[0])
                    for arg in group.args[1:]:
                        observe(arg)
                else:
                    observe(group)
                continue
            sinks = set()
            for step, (inputs, (dst, _)) in zip(group, stream_edges(group)):
                for src, definition in inputs:
                    if not definition:
                        note(visible, src)
                    sinks.discard(src)
                sinks.add(dst)
                note(filtered if step.op == "filter" else other_writes, dst)
            note(visible, *sinks)
    # All definitions of a handle share its storage. Only a filter can
    # publish a length independently of materializing its elements.
    counts = ((filtered | standalone_filters) & lengths) - visible - other_writes
    hidden = (filtered | other_writes) - visible - lengths - standalone_filters
    return hidden | counts, counts


def standalone(stmt, proof):
    # Keep original locals and expressions. A proven whole-array traversal
    # needs only the same index and bound spelling as an explicit map.
    if stmt.op != "parallel" or not proof or len(stmt.body) > 1:
        return stmt
    index = Op("builtin_var", I32, name="vgIndex")
    size = Op("length", I32, (proof.args[1],))
    return replace(stmt, name="map", args=(index, size),
                   body=tuple(substitute(s, {stmt.args[0]: index}) for s in stmt.body))


def compact(program, steps, live, count_only):
    """Substitute a filter, and the map of its result, into the library functions that write it."""
    (selected, src, predicate), site = steps[0].args, steps[0].site
    dst, value = selected, element(selected)
    if len(steps) > 1:
        dst, _, value = steps[1].args

    def expand(name):
        fn = expanded(program, name, site)
        (*inputs, output), body = fn.params, fn.body
        bindings = dict.fromkeys(inputs, src) | {output: dst}
        for n in (n for s in body for n in s.walk()):
            if n.op == "input":
                bindings[n] = predicate
            elif n.op == "load" and n.args[0] in inputs:
                item = replace(n, type=src.type.element, args=(src, n.args[1]))
                bindings[n] = substitute(value, {element(selected): item})
        return tuple(substitute(s, bindings) for s in body)

    if count_only and dst == selected:
        return expand("vgCount")
    # An increasing inclusive rank assigns one distinct slot per survivor.
    body = tuple(replace(s, name="compact") if s.op == "parallel" else s for s in expand("vgCompact"))
    if src.name in live:
        body += expand("vgEmpty")
    if count_only:
        # Both names must retain the count even if one gets reassigned.
        copies = {n: replace(n, args=(selected, *n.args))
                  for s in body for n in s.walk() if n.op == "publish"}
        body = tuple(substitute(s, copies) for s in body)
    return body


def lower_streams(program):
    fuse, functions = program.merge, program.functions.copy()
    regions, replaced, helpers = {}, set(), {}
    for name, fn in program.functions.items():
        if not fn.entry and name != "main":
            continue
        arrays = known_arrays(program, fn)
        live = program.live(name)
        operations = []
        for stmt in fn.body:
            node = stream_at(stmt, arrays, program, fuse)
            if node:
                variable = any(a.name in live for a in domain(node))
                if not variable and node.op != "filter":
                    check_lengths(node, arrays, program.shapes)
                if (not fuse or not pointwise(node.args[-1], program)
                        or (variable and stmt.op in ("parallel", "call"))):
                    node = None
            operations.append(node)

        body = []
        for statements, steps in groups(fn.body, operations, arrays, live):
            if len(statements) == 1:
                body.append(standalone(statements[0], steps[0]))
            elif fn.entry:
                body.append(tuple(steps))
            else:
                replaced.update(s.name for s in statements)
                call = fused_call(functions, statements, tuple(steps))
                regions[call.name] = [tuple(steps)]
                body.append(call)
        if fn.entry:
            regions[name] = body
        else:
            functions[name] = replace(fn, body=tuple(body))

    called = {n.name for fn in functions.values() for s in fn.body
              for n in s.walk() if n.op == "call"}
    for name in replaced - called:
        del functions[name]

    program.functions = functions
    removed, counts = internal_arrays(functions, regions) if fuse else (set(), set())

    def lower(group, arrays):
        steps = (group,) if isinstance(group, Op) else group
        first = steps[0]
        if len(steps) > 1 and first.args[0].name in live and first.args[0] not in hidden:
            # Observed intermediate results also own a length snapshot.
            for step in steps:
                yield from lower(step, arrays)
            return
        if first.op == "filter":
            # The library returns ordinary scan and parallel statements.
            for statement in compact(program, steps, live, first.args[0] in counts & hidden):
                for n in statement.walk():
                    if n.op == "call" and n.name in program.library and n.name not in functions | helpers:
                        helpers[n.name] = expanded(program, n.name, first.site)
                if statement.op != "scan":
                    yield from lower(statement, arrays)
                    continue
                ranks, size = statement.args[0], program.room(name, first.args[1])
                program.arrays[ranks.name], program.names[ranks.name] = (ranks.type, size), "ranks"
                if isinstance(size, Op):
                    program.entering[name] += allocation(ranks, size),
                for scan in lower(statement, arrays):  # Only the source has a length.
                    yield replace(scan, args=tuple(n for n in scan.args if n != Op("length", I32, (ranks,))))
        elif first.op in STREAM_OPS:
            for step in steps[:-1]:
                dst, src = step.args[:2]
                if dst in hidden and dst.name not in live and extent_of(src, arrays) != extent_of(dst, arrays):
                    # The launch cannot compare the length of a result without storage.
                    pair = tuple(Op("capacity", I32, (a,)) for a in (src, dst))
                    program.entering[name] += Op("fits", args=pair, name="equal", site=step.site),
            yield materialize(steps, arrays, live, hidden)
        else:
            yield first

    for name, fn in functions.items():
        if fn.entry:
            arrays = known_arrays(program, fn)
            live, hidden = program.live(name), removed - set(fn.params)
            program.entering.setdefault(name, ())
            body = tuple(op for group in regions[name] for op in lower(group, arrays))
            functions[name] = replace(fn, body=body)
    functions |= helpers
    # Without storage, a result still has a capacity.
    sizes = {Op("capacity", I32, (a,)): expression(program.arrays[a.name][1]) for a in removed}
    program.entering = {name: steps for name, steps in program.entering.items() if name in functions}
    for name, steps in program.entering.items():
        steps = [substitute(s, sizes) for s in steps]
        used = {n for s in (*functions[name].body, *(s for s in steps if s.op == "fits")) for n in s.walk()}
        # A temporary that nobody uses any more needs neither zeros nor storage.
        removed |= {s.args[0] for s in steps if s.op != "fits" and s.args[0] not in used}
        steps = [replace(s, args=(s.args[0], replace(s.args[1], op="counted"))) if s.op == "let" and s.args[0] in counts
                 else s for s in steps]
        program.entering[name] = tuple(s for s in steps if s.op == "fits" or s.args[0] in used)
    for array in sorted(removed, key=lambda a: a.name):
        program.eliminated[array.name] = program.arrays.pop(array.name)
    program.count_only = {n.name for n in counts}
    return program
