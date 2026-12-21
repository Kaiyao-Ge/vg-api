"""A CPU call may forward a device scalar without observing its contents."""
from dataclasses import replace

from .ir import Op, Type
from .streams import substitute


def forward_values(program):
    functions = program.functions.copy()
    results = {s.body[-1].args[0] for f in functions.values() for s in f.body if s.op == "reduce"}
    if not (results or program.dynamic):
        return

    # Propagate only plain bindings, arguments and returns. Arithmetic,
    # predicates, printing and all other CPU uses still demand a concrete value.
    deferred = set()
    returns = set()
    cpu = {name: f for name, f in functions.items() if f.stage == "cpu"}
    writes = {key: {k for s in f.body for k, mode in program.effects(s).items() if "write" in mode}
              for key, f in functions.items() if f.entry}
    # A length can outlive all of its elements. Track writes to the actual
    # count packets, including those bound through a formal parameter.
    resizes = {key for key, updated in writes.items()
               if not updated.isdisjoint(program.counts.values())
               or not updated.isdisjoint(program.domains.get(key, ()))}

    def device(node):
        if node.op == "load":
            return node.args[0] in results
        if node.op == "length":
            src = node.args[0]
            return (src.op != "var" or src.name in program.dynamic_params.get(name, ())
                    or (src not in functions[name].params and src.name in program.counts))
        if node.op == "call":
            return node.name in returns
        return (name, node) in deferred

    previous = -1
    while previous != len(deferred) + len(returns):
        previous = len(deferred) + len(returns)
        for name, fn in cpu.items():
            for stmt in fn.body:
                for node in stmt.walk():
                    if node.op in ("let", "assign") and device(node.args[1]):
                        if node.args[0].op == "var":
                            deferred.add((name, node.args[0]))
                    elif node.op == "return" and device(node.args[0]):
                        returns.add(name)
                    elif node.op == "call" and node.name in functions:
                        for param, arg in zip(functions[node.name].params, node.args):
                            if device(arg):
                                deferred.add((node.name, param))

    def array(var):
        return replace(var, type=Type("Array", var.type))

    def rewrite(node, handle=False, save=False):
        # A named reduction or length can be overwritten. Capture its current
        # word on the GPU if it escapes, never the address of a future write.
        if handle:
            kind = Type("Array", node.type)
            if not device(node):
                return Op("pack", kind, (rewrite(node),))
            if node.op in ("load", "length"):
                src = node.args[0]
                if node.op == "length":
                    src = Op("packet", kind, (src,))
                if save and (node.op == "length" or src.name in program.arrays):
                    return Op("snapshot", kind, (src,))
                return src
        if node.op == "var" and device(node):
            return array(node) if handle else Op("word", node.type, (array(node),))
        if node.op == "call" and node.name in functions:
            callee = functions[node.name]
            def argument(p, a):
                # An earlier operation in this entry can overwrite the same
                # result before a later operation consumes its captured value.
                freeze = (callee.stage == "cpu" or (a.op == "length" and node.name in resizes)
                          or (a.op == "load" and a.args[0].name in writes[node.name]))
                return rewrite(a, (node.name, p) in deferred, freeze)
            args = tuple(argument(p, a) for p, a in zip(callee.params, node.args))
            call = replace(node, args=args)
            if node.name in returns:
                return array(call) if handle else Op("word", node.type, (array(call),))
            return call
        if node.op in ("let", "assign") and device(node.args[0]):
            dst, value = node.args
            return replace(node, args=(array(dst), rewrite(value, True, True)))
        if node.op == "return" and name in returns:
            return replace(node, args=(rewrite(node.args[0], True, True),))
        return replace(node, args=tuple(map(rewrite, node.args)), body=tuple(map(rewrite, node.body)))

    for name, fn in functions.items():
        params = tuple(array(p) if (name, p) in deferred else p for p in fn.params)
        if fn.stage == "cpu":
            result = Type("Array", fn.result) if name in returns else fn.result
            body = tuple(map(rewrite, fn.body))
        elif params != fn.params:
            sources = {p: Op("word", p.type, (a,)) for p, a in zip(fn.params, params) if p != a}
            body = tuple(substitute(s, sources) for s in fn.body)
            result = fn.result
        else:
            continue
        program.functions[name] = replace(fn, params=params, result=result, body=body)
