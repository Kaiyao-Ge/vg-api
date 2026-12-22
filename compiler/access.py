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
            # Compiler-inserted validity checks protect the original access.
            yes = path if test.op == "valid" else (*path, (test, True))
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

    def conflict(a, b, minimum, position, site, repeated=False):
        if size is not None and size < minimum:
            return
        if a != b and (a.type != b.type or (a not in params and b not in params)):
            return  # Distinct global allocations cannot alias.
        message = f"{name}: parallel access conflict on {b.name}[{position}]"
        if not repeated:
            message += f" and {a.name}[{index.name}]"
        if a == b and size is not None:
            raise ValueError(diagnostic("E0203", message, site or loop.site))
        # The smallest threshold subsumes all other tests for the same pair.
        key = tuple(sorted((a.name, b.name)))
        if key not in access.conflicts or minimum < access.conflicts[key][0]:
            access.conflicts[key] = minimum, message, site or loop.site

    direct, shifted = [], []
    for node, path in accesses(loop):
        a, sub = node.args[:2]
        write = node.op == "store"
        expr = affine(sub, index)
        if write and not node.name and not path and expr == (1, 0):
            access.writes_each.add(a.name)
        if loop.name or size == 1:
            continue
        span = lanes(path, index, trim)
        if span is None:
            continue
        if write and expr and expr[0] == 0:
            conflict(a, a, sum(span) + 2, expr[1], node.site, repeated=True)
        elif write and node.name:
            continue  # Different members may be independent.
        elif expr == (1, 0):
            direct.append((a, write, span))
        elif expr and expr[0] in (1, 0, -1):
            shifted.append((a, write, span, *expr, node.site))
        elif sub.op == "-" and sub.args[1] == index and trim(sub.args[0]) == 1:
            shifted.append((a, write, span, -1, None, node.site))  # count - 1 - i

    for a, writes_a, (lo, tail) in direct:
        for b, writes_b, (start, end), slope, offset, site in shifted:
            if not (writes_a or writes_b):
                continue
            if slope == 1:
                # Iteration j accesses the same element as iteration j + offset.
                j = max(start, lo - offset)
                conflict(a, b, max(j + end, j + offset + tail) + 1, f"{index.name}{offset:+d}", site)
            elif slope == 0 and offset >= lo:
                # The reader must be a different lane from the writer at offset.
                reader = start + (start == offset)
                conflict(a, b, max(reader + end, offset + tail) + 1, offset, site)
            elif slope == -1 and not (lo or tail or start or end) and (offset is None or offset > 0):
                last = "count-1" if offset is None else offset
                # The closest distinct pair summing to k ends at floor(k/2)+1.
                conflict(a, b, 2 if offset is None else offset // 2 + 2, f"{last}-{index.name}", site)


def fault_buffer(program, temporary):
    if program.fault is None:
        # Vulkan also passes its indirect dispatch limit to the shader.
        program.fault = temporary("vgFault", 8)
    return program.fault


def check_access(program):
    def fixed(a):
        if a not in fn.params and a.name not in program.dynamic:
            return program.arrays[a.name][1]

    def zero(kind):
        fields = program.records.get(kind.name)
        args = tuple(map(zero, fields.values())) if fields else (Op("literal", I32, name="0"),)
        return Op("construct", kind, args)

    def visit(node, guarded=False, condition=None):
        if not (node.args or node.body):
            return node
        if node.op == "select":
            test, yes, no = node.args
            return replace(node, args=(visit(test, guarded, condition),
                                       visit(yes, True, test), visit(no, True, condition)))
        nested = guarded or node.op in ("for", "while")
        args = tuple(visit(arg, nested, condition) for arg in node.args)
        inner = node.args[0] if node.op == "if" else condition
        body = tuple(visit(s, nested or node.op == "if", inner) for s in node.body)
        node = replace(node, args=args, body=body)
        if node.op not in ("load", "store") or (not guarded and args[1] == direct):
            return node  # Direct traversal is checked at dispatch.
        a, subscript = args[:2]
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
        if span and n and min(span) >= 0 and max(span) < n:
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
