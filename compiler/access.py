"""Check user subscripts before fusion introduces any internal accesses."""
from dataclasses import replace

from .ir import BOOL, I32, Op


def fault_buffer(program, temporary):
    if program.fault is None:
        # Sticky errors followed by the device limit for a 1D dispatch.
        program.fault = temporary("vgFault", 2)
    return program.fault


def check_access(program, temporary):
    def fixed(a):
        if a not in fn.params and a.name not in program.dynamic:
            return program.arrays[a.name][1]

    def endpoints(expr):
        # Evaluate affine subscripts at the first and last iteration. Keep
        # the lanes paired until the end, so i - i is exactly zero.
        if expr == index and size:
            return 0, size - 1
        if expr.op == "literal":
            return (int(expr.name),) * 2
        if expr.op == "neg":
            x = endpoints(expr.args[0])
            if x:
                return -x[0], -x[1]
        if expr.op in ("+", "-"):
            x, y = map(endpoints, expr.args)
            if x and y:
                sign = 1 if expr.op == "+" else -1
                return x[0] + sign * y[0], x[1] + sign * y[1]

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
        args = tuple(visit(arg, guarded, condition) for arg in node.args)
        inner = node.args[0] if node.op == "if" else condition
        body = tuple(visit(s, guarded or node.op in ("if", "for", "while"), inner) for s in node.body)
        node = replace(node, args=args, body=body)
        if node.op not in ("load", "store") or args[1] == direct:
            return node  # Direct traversal is checked at dispatch.
        a, subscript = args[:2]
        n, span = fixed(a), endpoints(subscript)
        if span and not guarded and size != 0 and (min(span) < 0 or (n and max(span) >= n)):
            raise ValueError(f"{name}: index out of bounds for {a.name}")
        if node.op == "store" and not guarded and size and size > 1 and span and span[0] == span[1]:
            raise ValueError(f"{name}: parallel write conflict on {a.name}[{span[0]}]")
        length = Op("length", I32, (a,))
        if span and min(span) >= 0 and ((n and max(span) < n)
                or condition == Op("<", BOOL, (subscript, length))
                or condition == Op(">", BOOL, (length, subscript))):
            return node
        valid = Op("valid", BOOL, (fault_buffer(program, temporary), subscript, length))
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
