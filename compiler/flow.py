"""Rebuild definition/use links on demand. A definition is a value, never a copy."""
from collections import Counter
from dataclasses import dataclass, field, replace
import math

from .ir import Op, VOID, arguments, branches, inspect, resource_name


class Definitions:
    def __init__(self):
        self.current = {}
        self.serial = Counter()

    def step(self, reads, writes, *, location=None):
        # Bind every input against the same snapshot, including aliased operands.
        inputs = tuple((key, self.current.get(key, 0)) for key in dict.fromkeys(reads))
        outputs = []
        for key in dict.fromkeys(writes):
            self.serial[key] += 1
            self.current[key] = location or self.serial[key]
            outputs.append((key, self.current[key]))
        return inputs, tuple(outputs)


def stream_edges(steps):
    """Match each element input to one producer, or version zero at region entry."""
    defs = Definitions()
    for i, step in enumerate(steps, 1):
        if step is None:
            yield (), None
            continue
        dst, *sources, _ = step.args
        inputs, (output,) = defs.step(sources, (dst,), location=i)
        yield inputs, output


def reach(edges, keys):
    """These variables and every other one that the edges lead to."""
    found = list(dict.fromkeys(keys))
    for key in found:
        found.extend(k for k in edges.get(key, ()) if k not in found)
    return found


@dataclass
class Flow:
    """Where the arrays of a program come from. A variable is its function and its name, or None and a global name.

    Every assignment and every call counts, in any order. The result of a function is its variable None.
    """
    own: set                                      # The parameters and local variables of functions.
    borrowed: dict = field(default_factory=dict)  # writable parameter -> the variables it may stand for.
    sources: dict = field(default_factory=dict)   # variable -> the variables whose value it may get.
    sizes: dict = field(default_factory=dict)     # variable -> the lengths of its allocations, None if the run knows.
    limits: dict = field(default_factory=dict)    # variable -> the variables whose length its allocations take.

    def variable(self, function, name):
        return (function if (function, name) in self.own else None), name

    def variables(self, function, name):
        """What this name may stand for."""
        return reach(self.borrowed, [self.variable(function, name)])


def follow(functions, exports=()):
    """Connect the arrays of all functions. The entries that these call define arrays, but move none."""
    flow = Flow({(name, p.name) for name, fn in functions.items() for p in fn.params})

    def note(table, key, value):
        table.setdefault(key, set()).add(value)

    def give(dst, expr, owner):
        """One of the values of this expression may become the value of dst."""
        if expr.op == "sequence":
            give(dst, expr.args[0], owner)
        elif expr.op == "select":
            for arm in expr.args[1:]:
                give(dst, arm, owner)
        elif expr.op == "var":
            note(flow.sources, dst, flow.variable(owner, expr.name))
        elif expr.op == "call" and expr.name in functions:
            note(flow.sources, dst, (expr.name, None))
        elif expr.op == "allocate":
            shape = expr.args[:expr.type.rank]
            if all(n.op == "literal" for n in shape):
                note(flow.sizes, dst, math.prod(int(n.name) for n in shape))
            elif shape[0].op in ("capacity", "length") and not shape[1:]:
                give((owner, expr), shape[0].args[0], owner)
                note(flow.limits, dst, (owner, expr))
            else:
                note(flow.sizes, dst, None)
        elif expr.op == "reshape":
            give((owner, expr), expr.args[0], owner)
            note(flow.limits, dst, (owner, expr))
        elif expr.op != "slot":  # Its value comes later.
            note(flow.sizes, dst, None)

    for owner, fn in functions.items():
        if fn.stage != "cpu":
            continue
        nodes = [n for s in fn.body for n in s.walk()]
        flow.own.update((owner, n.args[0].name) for n in nodes if n.op == "let")
        for n in nodes:
            if n.op in ("let", "assign") and n.args[0].type.array:
                give(flow.variable(owner, n.args[0].name), n.args[1], owner)
            elif n.op == "return" and n.args and n.args[0].type.array:
                give((owner, None), n.args[0], owner)
            elif n.op == "call" and n.name in functions:
                callee = functions[n.name]
                for p, a in zip(callee.params, n.args):
                    if p.name in callee.writable:
                        note(flow.borrowed, (n.name, p.name), flow.variable(owner, a.name))
                    elif p.type.array:
                        give((n.name, p.name), a, owner)
    for name in exports:
        for p in functions[name].params:
            note(flow.sizes, (name, p.name), None)
    # What a function assigns to a writable parameter reaches the variable of the caller.
    for table in (flow.sources, flow.sizes, flow.limits):
        for key in flow.borrowed.keys() & table.keys():
            for k in reach(flow.borrowed, [key]):
                table[k] = table.get(k, set()) | table[key]
    for key, found in flow.borrowed.items():
        flow.sources[key] = flow.sources.get(key, set()) | found
    return flow


def trace(program):
    """Explain the program: follow CPU calls in evaluation order, binding actual objects before each GPU entry."""
    defs = Definitions()
    lines = ["definitions (source order, #0 = entry)"]
    functions = program.source
    active, locals_seen = {}, Counter()
    variable = {a for owner, a in program.lengths if owner is None}

    def show(label, reads=(), writes=()):
        before, after = defs.step(reads, writes)
        if before or after:
            inputs = ", ".join(f"{k}#{n}" for k, n in before)
            outputs = ", ".join(f"{k}#{n}" for k, n in after)
            lines.append(f"  {label}" + (f" {inputs}" if inputs else "") + (f" -> {outputs}" if outputs else ""))

    def fresh(name):
        locals_seen[name] += 1
        return name if locals_seen[name] == 1 else f"{name}@{locals_seen[name]}"

    def copy(name, src):
        """A saved value keeps its length when its source gets another one."""
        dst = fresh(name)
        show("value", (src,), (dst,))
        if src in variable:
            variable.add(dst)
            show("value", (src + ".length",), (dst + ".length",))
        return dst

    def choice(name, keys):
        keys = tuple(dict.fromkeys(keys))
        if len(keys) == 1:
            return keys[0]
        key = fresh(name)
        show("join", keys, (key,))
        if variable.intersection(keys):
            variable.add(key)
            show("join", (k + ".length" for k in keys if k in variable), (key + ".length",))
        return key

    def observe(stmt, scope, label, result=()):
        reads = [scope[n.name] for n in stmt.walk()
                 if n.op == "var" and not n.type.resource and n.name in scope]
        writes = list(result)
        access = inspect(stmt, functions)
        for ref, mode in access.uses.items():
            key = scope.get(ref, ref)
            if mode in ("read", "read_write"):
                reads.append(key)
            if mode in ("write", "read_write"):
                if stmt.op in ("store", "parallel") or (stmt.op == "assign" and stmt.args[0].op == "member"):
                    reads.append(key)
                writes.append(key)
        for ref in access.lengths:
            key = scope.get(ref, ref)
            if key in variable:
                reads.append(key + ".length")
        if stmt.op in ("map", "filter", "scan"):
            dst = stmt.args[0].name
            key = scope.get(dst, dst)
            if key in variable:
                writes.append(key + ".length")
        show(label, reads, writes)

    def join(other, declared):
        for key in other | defs.current:
            old = other.get(key, 0)
            if old == defs.current.get(key, 0):
                continue
            if (key in declared or (key in other and key in defs.current)
                    or key.split("@")[0] not in locals_seen):
                show(f"join {key}#{old} or", (key,), (key,))
            elif key in other:
                defs.current.setdefault(key, old)  # Branch-local result.

    def evaluate(expr, scope, owner):
        # Consume calls once, including those nested inside print, local
        # initializers, arithmetic or other calls. Keep a scalar result edge.
        if expr.op == "sequence":
            inner = scope.copy()
            for stmt in expr.body:
                visit(stmt, inner, owner)
            value = evaluate(expr.args[0], inner, owner)
            if value and value.type.resource and value.name in inner:
                return replace(value, name=inner[value.name])
            return value
        if expr.op == "var" and not expr.type.resource and expr.name in scope:
            return Op("global", expr.type, name=scope[expr.name])
        if expr.op == "select" and any(n.op == "call" for a in expr.args[1:] for n in a.walk()):
            # Both paths start with the same definitions. Neither arm can
            # change the test or the inputs of the other arm.
            test, yes, no = expr.args
            observe(evaluate(test, scope, owner), scope, "condition")

            def arm(arg):
                value = evaluate(arg, scope, owner)
                if value.type.resource:
                    return scope.get(value.name, value.name)
                key = fresh("select.value")
                observe(value, scope, "arm", (key,))
                return key

            before, declared = defs.current.copy(), set(locals_seen)
            left = arm(yes)
            first, defs.current = defs.current, before
            right = arm(no)
            join(first, declared)
            result = choice("select.result", (left, right))
            return Op("var" if expr.type.resource else "global", expr.type, name=result)
        if expr.args:
            expr = replace(expr, args=tuple(evaluate(a, scope, owner) for a in expr.args))
        if expr.op == "select" and expr.type.array:
            keys = (scope.get(a.name, a.name) for a in expr.args[1:])
            return Op("var", expr.type, name=choice("select.result", keys))
        if expr.op != "call" or expr.name not in functions or expr.name in active:
            return expr
        fn = functions[expr.name]
        actual = arguments(fn.params, expr.args, scope)
        writable = {actual[p] for p in fn.writable if p in actual}
        for p, arg in zip(fn.params, expr.args):
            if p.type.array and p.name not in fn.writable and actual[p.name] in writable:
                actual[p.name] = copy(p.name, actual[p.name])
            elif not p.type.resource and p.name in fn.writable:
                actual[p.name] = arg.name
            elif not p.type.resource:
                actual[p.name] = fresh(p.name)
                observe(arg, scope, "argument", (actual[p.name],))
        result = enter(expr.name, actual)
        if expr.type == VOID:
            return None
        return Op("var" if expr.type.resource else "global", expr.type, name=result)

    def visit(stmt, scope, owner):
        args = stmt.args
        if stmt.op in ("for", "while", "if"):
            inner = scope.copy()
            if stmt.op == "for":
                visit(args[0], inner, owner)
            visit(args[-2] if stmt.op == "for" else args[0], inner, owner)
            before = defs.current.copy()
            declared = set(locals_seen)
            lines.append(f"  {stmt.op} {{")
            yes, no = branches(stmt)
            for sub in yes:
                visit(sub, inner, owner)
            if no:
                lines.append("  } else {")
                # Both arms start with the same definitions.
                before, defs.current = defs.current, before
                inner = scope.copy()
                for sub in no:
                    visit(sub, inner, owner)
            if stmt.op == "for":
                visit(args[2], inner, owner)
            lines.append("  }")
            join(before, declared)
            return
        if stmt.op == "assign" and args[0].type.array:
            dst = scope.get(args[0].name, args[0].name)
            src = evaluate(args[1], scope, owner)
            key = scope.get(src.name, src.name)
            show("assign", (key,), (dst,))
            return
        if stmt.op == "let":
            var, init = args
            name = resource_name(var)
            init = evaluate(init, scope, owner)
            if var.type.resource and init.op not in ("allocate", "slot", "reshape", "build"):
                key = resource_name(init)
                scope[name] = scope.get(key, key)
                if var.type.array:
                    scope[name] = copy(name, scope[name])
            else:
                key = fresh(name)
                observe(init, scope, "init" if var.type.resource else "let", (key,))
                scope[name] = key
            return
        if stmt.op == "return":
            if not args:
                return
            value = evaluate(args[0], scope, owner)
            if value.type.resource:
                key = resource_name(value)
                active[owner].append(scope.get(key, key))
                return
            result = fresh(owner + ".result")
            observe(value, scope, "return", (result,))
            return result
        value = evaluate(stmt, scope, owner)
        if value:
            observe(value, scope, stmt.name if stmt.op == "call" else stmt.op)

    def enter(name, scope):
        fn = functions[name]
        if fn.external is not None:
            result = fresh(name + ".result") if fn.result != VOID else None
            observe(Op("call", fn.result, fn.params, name), scope, name, (result,) if result else ())
            return result
        if fn.entry:
            from .streams import infer_map
            arrays = {n: info for n, info in (program.arrays | program.eliminated).items()
                      if n not in scope and (None, n) not in program.lengths}
            for stmt in fn.body:
                step = infer_map(stmt, arrays, program, {}) or stmt
                observe(step, scope, step.op)
            return
        active[name] = []
        result = None
        for stmt in fn.body:
            result = visit(stmt, scope, name)
        returned = active.pop(name)
        return choice(name + ".result", returned) if returned else result

    if program.exports:
        for name in program.exports:
            enter(name, {p.name: f"{name}.{p.name}" for p in functions[name].params})
    else:
        enter("main" if "main" in functions else "", {})
    return lines
