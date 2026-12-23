"""Check user subscripts and derive access guarantees on the final loops."""
from dataclasses import replace

from .ir import diagnostic, BOOL, I32, Op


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
            for stmt in node.body or arms[:1]:
                yield from walk(stmt, yes)
            if arms:
                yield from walk(arms[1], (*path, (test, False)))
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


def live_arrays(program, name):
    params = {p.name for p in program.functions[name].params}
    return (program.dynamic | program.rebound) - params | program.dynamic_params.get(name, set())


def dispatch_arrays(program, batch, loop):
    """Live extents are checked per access or supply the dispatch count."""
    live = live_arrays(program, batch.function)
    names = {node.args[0].name for node in direct_accesses(loop)}
    return sorted(n for n in names if (batch.versions[n][0] if n in batch.versions else n) not in live)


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


def lanes(path, index, trim):
    """Proven participating interval [first, count - tail) for simple guards."""
    first = tail = 0
    for test, yes in path:
        if test.op not in ("<", ">", "<=", ">=", "==", "!="):
            return
        a, b = test.args
        op = test.op if yes else {"==": "!=", "!=": "==", "<": ">=", ">": "<=",
                                  "<=": ">", ">=": "<"}[test.op]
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


def check_parallel(loop, access, name, params, arrays, dynamic):
    """Prove a conflicting pair of lanes, then defer only identity/size to binding."""
    index, count = loop.args[:2]
    if count.op == "indirect":
        return  # A capacity is not evidence that two lanes will actually run.

    def fixed(expr):
        if expr.op == "literal" and expr.type == I32:
            return int(expr.name)
        if expr.op == "length" and expr.args[0] not in params and expr.args[0].name not in dynamic:
            return arrays[expr.args[0].name][1]

    size = fixed(count)

    def trim(expr):
        """If the upper bound equals count - k, return k."""
        if expr == count:
            return 0
        if size is not None and (n := fixed(expr)) is not None:
            return size - n
        if expr.op == "-" and (k := fixed(expr.args[1])) is not None:
            if (end := trim(expr.args[0])) is not None:
                return end + k

    for node, path in accesses(loop):
        if node.op != "store":
            continue
        a, sub = node.args[:2]
        expr = affine(sub, index)
        if not node.name and not path and expr == (1, 0):
            access.writes_each.add(a.name)
        if loop.name or size == 1 or not expr or expr[0]:
            continue
        span = lanes(path, index, trim)
        if span is None:
            continue
        minimum = sum(span) + 2
        message = f"{name}: parallel access conflict on {a.name}[{expr[1]}]"
        if size is None:
            access.conflicts[a.name,a.name] = minimum, message, node.site or loop.site
        elif size >= minimum:
            raise ValueError(diagnostic("E0203", message, node.site or loop.site))


def fault_buffer(program, temporary):
    if program.fault is None:
        # Vulkan also passes its indirect dispatch limit to the shader.
        program.fault = temporary("vgFault", 8)
    return program.fault


def counted_range(loop):
    """At body entry, 0 <= i < bound. Callers must check bound invariance."""
    init, test, step = loop.args
    i, start = init.args
    if (i.type == I32 and start.op == "literal" and int(start.name) >= 0
            and test.op == "<" and test.args[0] == i
            and step.op == "assign" and step.args[0] == i and affine(step.args[1], i) == (1, 1)
            and not any(n.op == "publish" or (n.op == "assign" and n.args[0] == i)
                        for s in loop.body for n in s.walk())):
        return test.args


def check_access(program):
    def fixed(a):
        if a not in fn.params and a.name not in program.dynamic and a.name not in program.rebound:
            return program.arrays[a.name][1]

    def zero(kind):
        fields = program.records.get(kind.name)
        args = tuple(map(zero, fields.values())) if fields else (Op("literal", I32, name="0"),)
        return Op("construct", kind, args)

    def visit(node, guarded=False, condition=None, ranges=()):
        if not (node.args or node.body):
            return node
        if node.op == "select":
            test, yes, no = node.args
            return replace(node, args=(visit(test, guarded, condition, ranges),
                                       visit(yes, True, test, ranges), visit(no, True, condition, ranges)))
        nested = guarded or node.op in ("for", "while")
        args = tuple(visit(arg, nested, condition, ranges) for arg in node.args)
        if node.op == "for" and (bounds := counted_range(node)) and bounds[1].op == "length":
            ranges = (*ranges, bounds)
        inner = node.args[0] if node.op == "if" else condition
        body = tuple(visit(s, nested or node.op == "if", inner, ranges) for s in node.body)
        node = replace(node, args=args, body=body)
        if node.op not in ("load", "store"):
            return node
        a, subscript = args[:2]
        if not guarded and subscript == direct and (
                a.name not in live or count == Op("length", I32, (a,))):
            return node
        n, span = fixed(a), None
        form = affine(subscript, index)
        if form and (size or not form[0]):
            slope, offset = form
            span = offset, offset + slope * ((size or 1) - 1)
        # A runtime range may be empty, even when a constant subscript is invalid.
        if span and not guarded and (size or index is None) and (min(span) < 0 or (n and max(span) >= n)):
            raise ValueError(diagnostic("E0201", f"{name}: index out of bounds for {a.name}"
                                        f" (indices {min(span)}..{max(span)}, length {n})", node.site))
        length = Op("length", I32, (a,))
        if (subscript, length) in ranges or (span and n and min(span) >= 0 and max(span) < n):
            return node
        if (subscript == index or (span and min(span) >= 0)) and (
                condition == Op("<", BOOL, (subscript, length))
                or condition == Op(">", BOOL, (length, subscript))):
            return node
        valid = Op("valid", BOOL, (subscript, length), site=node.site)
        if node.op == "store":
            return Op("if", args=(valid,), body=(node,))
        return Op("select", node.type, (valid, node, zero(node.type)))

    for name, fn in program.functions.items():
        if fn.stage != "gpu":
            continue
        live = live_arrays(program, name)
        steps = []
        for step in fn.body:
            index = direct = size = None
            if step.op == "parallel":
                index, count = step.args
                if count.op in ("literal", "length"):
                    direct = index
                size = (fixed(count.args[0]) if count.op == "length"
                        else int(count.name) if count.op == "literal" else None)
            steps.append(visit(step))
        program.functions[name] = replace(fn, body=tuple(steps))
