"""Check user subscripts and derive access guarantees on the final loops."""
from collections import Counter
from dataclasses import replace
from functools import cache, reduce
from itertools import count as numbers

from .instructions import instruction
from .ir import assigned_variable, attachments, branches, colors, diagnostic, inspect, BOOL, I32, I64, Op
from .shapes import axes, shape
from .streams import ZERO, single
from .vgtypes import filled

FALSE = Op("literal", BOOL, name="false")
NEGATED = {"==": "!=", "!=": "==", "<": ">=", ">": "<=", "<=": ">", ">=": "<"}


def accesses(loop):
    """Subscripts with the branch conditions under which a lane evaluates them."""
    def walk(node, path):
        if node.op in ("for", "while"):
            return  # The nested loop may run zero times. Check inside it.
        if node.op in ("if", "select"):
            test, *arms = node.args
            yield from walk(test, path)
            # Compiler guards must not hide direct accesses from dispatch.
            yes = path if test.op in ("valid", "claim", "owned") else (*path, (test, True))
            then, other = branches(node) if node.op == "if" else (arms[:1], arms[1:])
            for stmt in then:
                yield from walk(stmt, yes)
            for stmt in other:
                yield from walk(stmt, (*path, (test, False)))
            return
        if node.op in ("load", "store"):
            yield node, path
        for child in node.args + node.body:
            yield from walk(child, path)

    for stmt in loop.body:
        yield from walk(stmt, ())


def direct_accesses(loop):
    """Only these accesses require the whole launch domain to fit."""
    for node, path in accesses(loop):
        if not path and node.args[1] == loop.args[0]:
            yield node


def dispatch_arrays(program, batch, loop):
    """Live extents are checked per access or supply the dispatch count."""
    count = loop.args[1]
    if count.op in ("range", "indirect") or count.op == "length" and count.args[0].name in program.live(batch.function):
        return []  # Each access has its own check, or needs none.
    live = program.changing(batch.function)
    names = {node.args[0].name for node in direct_accesses(loop)}
    return sorted(n for n in names if batch.origin(n) not in live)


def affine(expr, index):
    """Coefficients of k*i+b for the small index language we can prove."""
    if expr == index:
        return 1, 0
    if expr.op == "literal" and expr.type == I32:
        return 0, int(expr.name)
    if expr.op == "neg":
        x = affine(expr.args[0], index)
        if x:
            return -x[0], -x[1]
    if expr.op in ("+", "-"):
        x, y = (affine(a, index) for a in expr.args)
        if x and y:
            sign = 1 if expr.op == "+" else -1
            return x[0] + sign * y[0], x[1] + sign * y[1]


def overwrites(loop, a, readers=()):
    """Does each lane store its whole element of a on every path? Then nothing needs the old one after the first store.

    A read where only some paths have stored would need it. These readers are calls that read a."""
    needed = False

    def visit(node, done):
        """How many paths up to here have stored the element: 0 none, 1 some, 2 all."""
        nonlocal needed
        own = bool(node.args) and node.args[0] == a
        if node.op in ("if", "select"):
            test, *arms = node.args
            done = visit(test, done)
            then, other = (walk(arm, done) for arm in (branches(node) if node.op == "if" else (arms[:1], arms[1:])))
            return then if then == other or test.op == "valid" else 1
        if node.op in ("for", "while"):  # It may run zero times, and its test follows its body.
            done = done or int(any(n.op == "store" and n.args[0] == a for n in node.walk()))
            walk((*node.args, *node.body), done)
            return done
        after = walk((*node.args, *node.body), done)
        if node.op == "store" and own and not node.name and affine(node.args[1], loop.args[0]) == (1, 0):
            return 2
        if node.op == "store" and own:
            needed |= bool(node.name) and after < 2
            return max(after, 1)
        needed |= after == 1 and (node.op == "load" and own or node in readers)
        needed |= after < 2 and node.op == "merge" and own
        return after

    def walk(nodes, done):
        for node in nodes:
            done = visit(node, done)
        return done

    return walk(loop.body, 0) == 2 and not needed


def lanes(path, index, trim):
    """Proven participating interval [first, count - tail) for simple guards."""
    first = tail = 0
    for test, yes in path:
        if test.op not in NEGATED:
            return
        a, b = test.args
        op = test.op if yes else NEGATED[test.op]
        if op in (">", ">="):
            a, b, op = b, a, "<" if op == ">" else "<="
        if a == index and b.op == "literal" and b.name == "0" and op == "!=":
            first = max(first, 1)
        elif op not in ("<", "<="):
            return
        elif b == index and a.op == "literal" and a.type == I32:
            first = max(first, int(a.name) + (op == "<"))
        elif (end := trim(b)) is not None and (x := affine(a, index)) and x[0] == 1:
            tail = max(tail, end + x[1] - (op == "<="))
        else:
            return
    return first, tail


def unchecked(loop):
    """Drop every check that host comparisons can cover. Return the loop and those comparisons."""
    tests = {}

    def visit(n):
        if n.op in ("if", "select") and n.args[0].op == "valid" and (needed := n.args[0].args[3:]):
            # A device scalar cannot select a shader on the host.
            if not any(x.op in ("load", "word", "device_length") for test in needed for x in test.walk()):
                tests.update(dict.fromkeys(needed))
                return visit(n.args[1]) if n.op == "select" else Op("block", body=tuple(map(visit, n.body)))
        return replace(n, args=tuple(map(visit, n.args)), body=tuple(map(visit, n.body)))

    return visit(loop), tuple(tests)


def check_parallel(program, loop, access, name):
    """Prove a conflicting pair of lanes, then defer only identity/size to binding."""
    index, count = loop.args[:2]
    arrays, names = program.fixed(name), program.names
    if count.op == "indirect":
        return  # A capacity is not evidence that two lanes will actually run.

    def fixed(expr):
        if expr.op == "literal" and expr.type == I32:
            return int(expr.name)
        if expr.op == "length" and expr.args[0].name in arrays:
            return arrays[expr.args[0].name][1]

    size = fixed(count)
    for a in sorted({n.args[0].name for n in direct_accesses(loop)}) if size and not loop.name and not loop.args[2:] else ():
        if a in arrays and size > arrays[a][1]:
            message = f"range({size}) exceeds {names.get(a, a)} length {arrays[a][1]}"
            raise ValueError(diagnostic("E0202", message, loop.site))

    def trim(expr):
        """If the upper bound equals count - k, return k."""
        if expr == count:
            return 0
        if size is not None and (n := fixed(expr)) is not None:
            return size - n
        if expr.op == "-" and (k := fixed(expr.args[1])) is not None:
            if (end := trim(expr.args[0])) is not None:
                return end + k

    access.writes_each = {a.name for a in {n.args[0] for n in loop.walk() if n.op == "store"} if overwrites(loop, a)}
    for node, path in accesses(loop):
        if node.op != "store":
            continue
        a, sub = node.args[:2]
        expr = affine(sub, index)
        if loop.name or size == 1 or not expr or expr[0]:
            continue
        span = lanes(path, index, trim)
        if span is None:
            continue
        minimum = sum(span) + 2
        message = f"{name}: parallel access conflict on {names.get(a.name, a.name)}[{expr[1]}]"
        if size is None:
            access.conflicts[a.name,a.name] = minimum, message, node.site or loop.site
        elif size >= minimum:
            raise ValueError(diagnostic("E0203", message, node.site or loop.site))


def fault_buffer(program, temporary):
    if program.fault is None:
        # Vulkan also passes its indirect dispatch limit to the shader.
        program.fault = temporary("vgFault", 16)
    return program.fault


def publish_count(temporary, count):
    """Leave a checked count in a packet. Return the packet and the launch that writes it."""
    packet, n = temporary("vgWork", 4), Op("builtin_var", I32, name="vgN")
    return packet, single(Op("let", args=(n, count)), Op("publish", args=(packet, n)))


def counter(loop):
    """The integer that only the step of this loop changes, and the literal that it adds."""
    init, _, step = loop.args
    i = init.args[0]
    slope, change = i.type == I32 and step.op == "assign" and step.args[0] == i and affine(step.args[1], i) or (0, 0)
    changed = any(n.op == "publish" or n.op == "assign" and n.args[0] == i for s in loop.body for n in s.walk())
    return i, change if slope == 1 and not changed else 0


def counted_range(loop):
    """i, bound and start: at body entry, 0 <= start <= i < bound. Callers must check bound invariance."""
    start, test = loop.args[0].args[1], loop.args[1]
    i, change = counter(loop)
    if change == 1 and start.op == "literal" and int(start.name) >= 0 and test.op == "<" and test.args[0] == i:
        return *test.args, int(start.name)


def bounds(loop):
    """What a for counts towards, if it cannot change. Each of these bounds ends the loop."""
    i, change = counter(loop) if loop.op == "for" else (None, 0)
    assigned = {assigned_variable(n) for n in loop.walk() if n.op == "assign"}

    def find(test):
        if test.op == "select" and test.args[2] == FALSE:
            return [*find(test.args[0]), *find(test.args[1])]  # One side of && is enough.
        if test.op not in ("<", "<=", ">", ">="):
            return []
        low, high = test.args if test.op in ("<", "<=") else test.args[::-1]
        at, bound = (low, high) if change > 0 else (high, low)
        fixed = at == i and not any(n.op in ("load", "call", "word", "valid") or n in assigned for n in bound.walk())
        return [bound] if fixed else []

    return find(loop.args[1]) if change else []


def stop_loops(root, fault, params=()):
    """After a failed check its zeros may keep a loop running for ever, or for far too many rounds.

    A loop that counts between values which no check can spoil needs no test: they come from the host, which gives
    the scalar `params` of an entry. Any other counted loop does not start, and all others also stop between rounds."""
    if not fault:
        return root
    intact = Op("intact", BOOL, (fault,))
    resolve = linear_forms(root)[1]

    @cache
    def sound(x):
        x = resolve(x)
        return (x in params or x.op in ("literal", "length", "device_length", "axis", "global")
                or bool(x.args) and x.op not in ("call", "valid") and all(map(sound, x.args)))

    def visit(node):
        if not (node.args or node.body):
            return node
        loop = replace(node, args=tuple(map(visit, node.args)), body=tuple(map(visit, node.body)))
        if node.op not in ("for", "while"):
            return loop
        if not (ends := bounds(node)):
            at = node.op == "for"
            args = list(loop.args)
            args[at] = Op("select", BOOL, (args[at], intact, FALSE))
            return replace(loop, args=tuple(args))
        i, start = node.args[0].args
        if sound(start) and any(map(sound, ends)):
            return loop
        if not any(n.op in ("call", "valid") for n in start.walk()):
            return Op("if", args=(intact,), body=(loop,))
        # The start itself may fail, so it comes before the test.
        again = replace(loop, args=(Op("let", args=(i, i)), *loop.args[1:]))
        return Op("block", body=(loop.args[0], Op("if", args=(intact,), body=(again,))))

    return visit(root)


def combine(a, b, scale):
    if a is not None and b is not None:
        total = {t: a.get(t, 0) + scale * b.get(t, 0) for t in a | b}
        return {t: k for t, k in total.items() if k}


def any_layer(size):
    """All layers of an image have the same sides, so a side does not depend on the layer it names."""
    if size.op == "axis":
        return replace(size, args=size.args[:1])
    return replace(size, args=tuple(map(any_layer, size.args))) if size.args else size


def linear_forms(root, constant=lambda length: None, steady=()):
    """Integers as {term: coefficient}, over terms that cannot change while they are in scope. Nothing writes steady arrays."""
    nodes = list(root.walk())
    counters = [b[0] for n in nodes if n.op == "for" and (b := counted_range(n))]
    writes = Counter(assigned_variable(n) for n in nodes if n.op == "assign")
    writes.subtract(counters)
    lets = {}
    for n in nodes:
        if n.op == "let":  # Sibling scopes may reuse a name.
            var, value = n.args
            lets[var] = value if lets.get(var, value) == value and var not in counters else None

    def resolve(x):
        while lets.get(x) and writes[x] <= 0:
            x = lets[x]
        return x

    def term(x):
        if not any(n.op in ("call", "word") or n.op == "load" and n.args[0] not in steady or writes[n] > 0
                   for n in x.walk()):
            return {x: 1}

    def linear(expr):
        x = resolve(expr)
        if x.type != I32:
            return
        size = constant(x) if x.op in ("length", "axis") else None
        if size or x.op == "literal":
            return combine({None: size or int(x.name)}, {}, 0)
        if x.op == "neg":
            return combine({}, linear(x.args[0]), -1)
        if x.op in ("+", "-", "*"):
            a, b = map(linear, x.args)
            if x.op != "*":
                form = combine(a, b, 1 if x.op == "+" else -1)
            else:
                form = next((combine({}, p, q.get(None, 0)) for p, q in ((a, b), (b, a))
                             if p is not None and q is not None and not q.keys() - {None}), None)
            if form is not None:
                return form
        return term(x) or term(expr)

    return linear, resolve, lets


def residuals(goal, facts, depth=2):
    """What is left to show for goal >= 0 after subtracting facts that are already >= 0."""
    yield goal
    for i, fact in enumerate(facts) if depth else ():
        for scale in {goal[t] // k for t, k in fact.items() if t in goal and goal[t] % k == 0}:
            if scale > 0:
                yield from residuals(combine(goal, fact, -scale), facts[:i] + facts[i+1:], depth - 1)


def comparison(form):
    """Let the host test form >= 0 in 64 bits, without subtraction."""
    def number(k):
        return Op("literal", I64, name=str(k))

    def total(sign):
        terms = [t if k == sign else Op("*", I64, (number(k * sign), t))
                 for t, k in form.items() if t and k * sign > 0]
        rest = max(0, sign * form.get(None, 0))
        if rest or len(terms) != 1:
            terms.insert(0, number(rest))
        return reduce(lambda a, b: Op("+", I64, (a, b)), terms)

    return Op(">=", BOOL, (total(1), total(-1)))


def check_access(program, reference=False):
    def fixed(a):
        return arrays[a.name][1] if a.name in arrays else None

    def extent(length):
        if n := fixed(length.args[0]):
            return program.shapes[length.args[0].name][int(length.name)] if length.name else n

    def compared(a):
        """The host compares the range with this array before the launch, unless only the device knows the range."""
        if a.name in live:
            return count == Op("length", I32, (a,))
        if count.op != "length" or count.args[0].name not in unknown:
            return True
        source = count.args[0]
        sizes = program.capacities.get((name if source in fn.params else None, source.name))
        if sizes is None:
            sizes = {program.arrays[source.name][1]}
        return bool(sizes) and all(isinstance(n, int) for n in sizes) and max(sizes) <= (fixed(a) or 0)

    def inside(i, n):
        """0 <= i < n as two forms that must not be negative."""
        i = linear(i)
        return i, combine(combine(linear(n), i, -1), {None: 1}, -1)

    def assume(facts, i, n, start=0):
        low, high = inside(i, n)
        return facts + tuple(f for f in (combine(low, {None: start}, -1), high) if f)

    def implied(facts, test, holds):
        test = resolve(test)
        if test.op == "!":
            return implied(facts, test.args[0], not holds)
        if test.op == "select" and test.args[2 if holds else 1] == Op("literal", BOOL, name=str(not holds).lower()):
            # Both sides of a true && hold. Neither side of a false || does.
            return implied(implied(facts, test.args[0], holds), test.args[1 if holds else 2], holds)
        if test.op not in NEGATED:
            return facts
        op, (a, b) = test.op if holds else NEGATED[test.op], map(linear, test.args)
        if op in (">", ">="):
            a, b, op = b, a, "<" if op == ">" else "<="
        gap = combine(b, a, -1)
        if gap is None:
            return facts
        both = gap, combine({}, gap, -1)
        strict = both[:1] if op == "<" else [f for f in facts if f in both] if op == "!=" else ()
        return (*facts, *(combine(f, {None: 1}, -1) for f in strict),
                *(both if op == "==" else both[:1] if op == "<=" else ()))

    def named(x):
        """Give each unknown value a term of its own, so that limits around it still count."""
        value = resolve(x)
        if linear(x) is not None:
            return x
        if value.op == "builtin" and value.name in ("min", "max"):
            return replace(value, args=tuple(map(named, value.args)))
        return Op("unknown", I32, name=str(next(fresh)))

    def arms(x, facts):
        value = resolve(x)
        if value.op == "builtin" and value.name in ("min", "max"):
            for a, known in arms(named(value.args[0]), facts):
                for b, known in arms(named(value.args[1]), known):
                    test = Op("<=" if value.name == "min" else ">=", BOOL, (a, b))
                    yield a, implied(known, test, True)
                    yield b, implied(known, test, False)
        elif value.op == "select":
            test, yes, no = value.args
            yield from arms(yes, implied(facts, test, True))
            yield from arms(no, implied(facts, test, False))
        else:
            yield x, facts

    def required(subscript, size, facts):
        """Host comparisons that make this access valid, or None if it needs its own check."""
        needed = {}
        for i, n in zip(axes(subscript), axes(size)):
            for value, known in arms(i, facts):
                for goal in inside(value, n):
                    sizes = tuple({t: 1, None: -1} for t in goal or () if t and t.op == "axis" and t.args[0].type.image)
                    left = [] if goal is None else list(residuals(goal, known + sizes))  # An image is never empty.
                    if any(not f.keys() - {None} and f.get(None, 0) >= 0 for f in left):
                        continue
                    left = [f for f in left if f.keys() - {None} and subscript.op == "index" and index
                            and all(t is None or t in fn.params or t.op in ("length", "axis") and t.args[0].name not in live
                                    for t in f)]
                    if not left:
                        return
                    alike = [f for f in left if {**f, None: 0} == {**left[0], None: 0}]
                    needed[comparison(max(alike, key=lambda f: f.get(None, 0)))] = None
        return tuple(needed)

    def once(subscript, before):
        """The check and the access read a subscript. With a check of its own inside, it would double at every level."""
        def save(i):
            if not any(n.op == "valid" for n in i.walk()):
                return i
            if i not in saved:  # Equal subscripts stay equal.
                saved[i] = program.temporary("vgAt", None, I32)
            before.append(Op("let", args=(saved[i], i)))
            return saved[i]
        return replace(subscript, args=tuple(map(save, subscript.args))) if subscript.op == "index" else save(subscript)

    def visit(node, facts, guarded=False):
        nonlocal leaves
        if not (node.args or node.body):
            leaves = leaves or node.op in ("return", "discard", "break", "continue")
            return node
        if node.op == "select":
            test, yes, no = node.args
            return replace(node, args=(visit(test, facts, guarded), visit(yes, implied(facts, test, True), True),
                                       visit(no, implied(facts, test, False), True)))
        nested = guarded or node.op in ("for", "while")
        args = tuple(visit(arg, facts, nested) for arg in node.args)
        leaves = leaves or node.op == "return"
        yes = no = facts
        if node.op == "if":
            yes, no = (implied(facts, node.args[0], holds) for holds in (True, False))
        elif node.op == "for" and (bounds := counted_range(node)):
            yes = assume(facts, *bounds)
        body = tuple(visit(s, no if s.op == "else" else yes, nested or node.op == "if") for s in node.body)
        node = replace(node, args=args, body=body)
        if node.op in ("layer", "axis") and args[1:]:
            a, i = args
            side, layers = any_layer(node), Op("axis", I32, (a,), "0")
            # A side drops the layer, but not a check inside it, nor a load that the launch checks.
            if required(i, layers, facts) == () and not reference and (
                    node.op == "layer" or not any(n.op in ("load", "call", "valid") for n in i.walk())):
                return node if node.op == "layer" else side
            if node.op == "axis":
                return Op("select", I32, (Op("valid", BOOL, (i, layers), site=node.site), side, ZERO))
            # Choose another layer instead of branching, so that derivatives stay defined.
            before = []
            i = once(i, before)
            layer = Op("select", I32, (Op("valid", BOOL, (i, layers), site=node.site), i, ZERO))
            return replace(node, args=(a, Op("sequence", I32, (layer,), body=tuple(before)) if before else layer))
        if node.op not in ("load", "store", "merge"):
            return node
        a, subscript = args[:2]
        if not guarded and subscript == direct and compared(a):
            return node
        n, span = fixed(a), None
        form = affine(subscript, index)
        if form and (size or not form[0]):
            slope, offset = form
            span = offset, offset + slope * ((size or 1) - 1)
        # A runtime range may be empty, even when a constant subscript is invalid.
        if span and not guarded and not leaves and (size or index is None) and (min(span) < 0 or (n and max(span) >= n)):
            array = program.names.get(a.name, a.name)
            raise ValueError(diagnostic("E0201", f"{name}: index out of bounds for {array}"
                                        f" (indices {min(span)}..{max(span)}, length {n})", node.site))
        length = shape(a) if subscript.op == "index" else Op("length", I32, (a,))
        conditions = required(subscript, length, facts)
        if conditions == () and not reference:
            return node
        before = []
        subscript = once(subscript, before)
        node = replace(node, args=(a, subscript, *node.args[2:]))
        valid = Op("valid", BOOL, (subscript, length, *(conditions or ())), site=node.site)
        if node.op != "load":
            checked = Op("if", args=(valid,), body=(node,))
            return Op("block", body=(*before, checked)) if before else checked
        checked = Op("select", node.type, (valid, node, filled(node.type, program.records)))
        return Op("sequence", node.type, (checked,), body=tuple(before)) if before else checked

    fresh = numbers()
    for name, fn in program.functions.items():
        if fn.stage != "gpu":
            continue
        saved = {}  # Not shared: a helper can end up inside its caller.
        live, unknown, arrays = program.changing(name), program.live(name), program.fixed(name)
        steps, leaves = [], False
        for step in fn.body:
            index = direct = size = None
            leaves = leaves and not fn.entry  # What follows such a statement in the same body may never run.
            facts = ()
            linear, resolve, _ = linear_forms(step if fn.entry else Op("block", body=fn.body), extent)
            if step.op == "parallel":
                # The host computes the count. Its layers are checked in a launch of their own.
                for n in {n.args: n for n in axes(step.args[1]) if n.op == "axis" and n.args[1:]}.values():
                    if (size := visit(n, facts)).op == "select":
                        steps.append(single(Op("let", args=(Op("builtin_var", I32, name="vgSide"), size))))
                step = replace(step, args=(step.args[0], any_layer(step.args[1]), *step.args[2:]))
                index, count = step.args[:2]
                for v, n in zip(axes(index), axes(count)):
                    facts = assume(facts, v, n)
                if count.op in ("literal", "length"):
                    direct = index
                size = (fixed(count.args[0]) if count.op == "length"
                        else int(count.name) if count.op == "literal" else None)
            steps.append(visit(step, facts))
        program.functions[name] = replace(fn, body=tuple(steps))


def check_draws(program):
    def fail(message, site):
        raise ValueError(diagnostic("E0101", message, site))

    for fn in program.functions.values():
        for loop in fn.body if fn.entry else ():
            if loop.op != "coverage":
                for n in loop.walk():
                    if n.op == "instance":
                        fail("instance requires a vertex expression", n.site or loop.site)
            targets = {arg.name for arg, use in zip(attachments(loop), loop.args[3:]) if use.op != "in"}
            for resource, site in inspect(loop, program.functions).pixels.items():
                if resource in targets:
                    fail(f"The draw reads its own target {resource}. Pass the image a second time, "
                         "to a parameter without &", site or loop.site)
    if "" in program.functions and not any(map(colors, program.functions[""].body)):
        fail("Expected a target(color, depth) for output", program.declarations[""])


def check_derivatives(program):
    """Only a fragment has neighbours. Find the calls elsewhere that reach such an instruction."""
    found = set()

    def reaches(node):
        return node.name in found if node.op == "call" else node.op == "builtin" and (
            entry := instruction(node)) and not entry.cpu

    while new := {name for name, fn in program.functions.items() if name not in found and not fn.entry
                  and any(reaches(n) for s in fn.body for n in s.walk())}:
        found |= new
    for fn in program.functions.values():
        for s in fn.body if fn.entry or fn.stage == "cpu" else ():
            for n in filter(reaches, (s.args[2] if s.op == "coverage" else s).walk()):
                message = f"{program.names.get(n.name, n.name)} requires a fragment of a draw"
                raise ValueError(diagnostic("E0101", message, n.site or s.site))
