"""A CPU call may forward a device scalar without observing its contents."""
from collections import Counter
from dataclasses import replace

from .access import fault_buffer, publish_count
from .ir import BOOL, F32, I32, PARTS, Function, Op, Type, diagnostic
from .layout import RULES
from .streams import ONE, ZERO, single, substitute
from .versions import location


FORMULA = {"literal", "var", "member", "select", "builtin", *RULES}


def inline_calls(functions, state):
    """Replace a call of a one-line formula by the formula, as long as this evaluates every argument once.

    Proofs, constants and the shaders then see through functions such as clamp.
    """
    formulas = {}

    def formula(name):
        """The body, itself without such calls. None if it is more than arithmetic with the parameters."""
        if name not in formulas:
            fn, formulas[name] = functions[name], None
            if len(fn.body) == 1 and fn.body[0].op == "return" and fn.body[0].args:
                value = rewrite(fn.body[0].args[0], fn.stage)
                # An array or a record with arrays is a copy in the callee.
                if all(n.op in FORMULA and not n.type.value and n.type.name not in state for n in value.walk()):
                    # How often each parameter occurs, and how often no arm of a condition can skip it.
                    formulas[name] = value, *(Counter(n for n in walk if n.op == "var")
                                              for walk in (value.walk(), certain(value)))
        return formulas[name]

    def rewrite(node, stage):
        if not (node.args or node.body):
            return node
        node = replace(node, args=tuple(rewrite(a, stage) for a in node.args),
                       body=tuple(rewrite(s, stage) for s in node.body))
        found = formula(node.name) if node.op == "call" and node.name in functions else None
        # A call among the arguments of CPU code can change the other arguments.
        if not found or stage == "cpu" and any(n.op in ("call", "sequence") for a in node.args for n in a.walk()):
            return node
        values = dict(zip(functions[node.name].params, node.args))
        value, uses, always = found
        if any(a.op not in ("literal", "var") and (uses[p] != 1 or always[p] != 1) for p, a in values.items()):
            return node

        def fill(n):
            return values.get(n) or replace(n, args=tuple(map(fill, n.args)), site=node.site)

        return fill(value)

    for name, fn in functions.items():
        functions[name] = replace(fn, body=tuple(rewrite(s, fn.stage) for s in fn.body))


def certain(node):
    """What is evaluated whichever arms the conditions choose."""
    yield node
    for a in node.args[:1 if node.op == "select" else None]:
        yield from certain(a)


def order_values(functions, temporary, state):
    """Bind the operands around a call, so that each is evaluated once and from left to right."""
    def calls(node):
        return any(x.op == "call" or x.name == "nextFrame" for x in node.walk())

    def part(arg):
        """The part of an image that this names, perhaps after the calls for its numbers."""
        return part(arg.args[0]) if arg.op == "sequence" else arg if arg.op in PARTS else None

    def order(node):
        if not (node.args or node.body):
            return node
        node = replace(node, args=tuple(map(order, node.args)), body=tuple(map(order, node.body)))
        if (not node.args or node.op in ("let", "for", "select", "return")
                or node.op == "assign" and not part(node.args[0])):
            return node

        def settled(arg):
            """A call cannot change these. Most operations only name an array, but some copy its handle."""
            if arg.type.value:
                return location(arg) and node.op not in ("construct", "reshape", "build")
            return arg.op in ("literal", "var") and arg.type.name not in state

        def place(arg):
            """A name stays in the expression, but the numbers of a part are evaluated in their turn."""
            if arg.op not in PARTS:
                return arg
            base, index = arg.args
            base = place(base)
            return replace(arg, args=(base, index if settled(index) else bind(index)))

        def bind(arg):
            var = temporary("vgArg", None, arg.type)
            before.append(Op("let", args=(var, arg)))
            return var

        args, before = list(node.args), []
        # Keep the sequence inside its expression, including in a conditional
        # arm or loop condition.
        last = max((i for i, arg in enumerate(args)
                    if arg.type.name in state and arg.op != "var" or calls(arg)), default=0)
        # C++ may evaluate the operands that stay in one expression in any order.
        if calls(args[last]) and not all(map(settled, args[last+1:])):
            last += 1
        for i, arg in enumerate(args):
            if arg.op == "sequence" and part(arg):
                before += arg.body
                arg = args[i] = arg.args[0]  # The operation has to see which part it is.
            if i >= last:
                continue
            if node.op == "call" and node.name in functions:
                fn = functions[node.name]
                if fn.params[i].name in fn.writable or fn.external and "write" in fn.external[i]:
                    args[i] = place(arg)
                    continue
            args[i] = place(arg) if settled(arg) else bind(arg)
        if not before:
            return node
        return Op("sequence", node.type, (replace(node, args=tuple(args)),), body=tuple(before))

    for name, fn in functions.items():
        if fn.stage == "cpu":
            functions[name] = replace(fn, body=tuple(map(order, fn.body)))


def forward_values(program, temporary):
    """Follow plain scalar bindings from producers to actual GPU consumers."""
    functions = program.functions.copy()
    results = program.scalar_outputs()
    live = {name: program.live(name) for name in functions}

    def dynamic(src):
        return src.op != "var" or src.name in live[name]

    # Keys are (function, local or parameter), with None for a return.
    # Arithmetic and predicates stop forwarding, even when their inputs
    # came from the GPU. A conditional evaluates only its chosen arm.
    def sources(node):
        if node.op == "sequence":
            return sources(node.args[0])
        if node.op == "select":
            return sources(node.args[1]) | sources(node.args[2])
        if node.op == "var":
            return {(name, node)}
        if node.op == "call" and node.name in functions:
            return {(node.name, None)}
        if node.op == "index":
            return {"host"}
        if node.op == "load":
            if node.args[0] in results:
                return {"scalar"}
            return {"element"} | sources(node.args[1])
        if node.op == "length" and dynamic(node.args[0]):
            return {"packet"}
        return {"host"}

    links, references = {}, set()
    for name, fn in functions.items():
        if fn.stage != "cpu":
            continue
        for stmt in fn.body:
            for node in stmt.walk():
                if node.op in ("let", "assign") and node.args[0].op == "var":
                    pairs = [(name, *node.args)]
                elif node.op == "return" and node.args:
                    pairs = [(name, None, node.args[0])]
                elif node.op == "call" and node.name in functions:
                    callee = functions[node.name]
                    pairs = ((node.name, p, a) for p, a in zip(callee.params, node.args))
                else:
                    continue
                for owner, var, arg in pairs:
                    if arg.type in (I32, F32):
                        if node.op == "call" and var.name in callee.writable:
                            references.update(((name, arg), (owner, var)))
                        links.setdefault((owner, var), set()).update(sources(arg))

    needed = {key for key in links if functions[key[0]].entry}
    kinds = {key: {s for s in src if isinstance(s, str)} for key, src in links.items()}
    previous = None
    while previous != (len(needed), sum(map(len, kinds.values()))):
        previous = len(needed), sum(map(len, kinds.values()))
        for dst, src in links.items():
            for key in src:
                if key in links:
                    kinds[dst].update(kinds[key])
                    if dst in needed:
                        needed.add(key)
    deferred = {k for k, origins in kinds.items() if origins - {"host"} and k in needed}
    # C++ calls use the declared scalar ABI even if VG also calls this entry.
    deferred = {key for key in deferred if key[0] not in program.exports and functions[key[0]].external is None}
    # Writable CPU fields use the same scalar reference ABI at both ends.
    deferred.difference_update(references)
    # The host allocates temporaries and multiplies several extents before it can launch a loop.
    deferred.difference_update((key, n) for key, f in functions.items() if f.entry for s in (
        *program.entering.get(key, ()),
        *(loop.args[1] for loop in f.body if len(loop.args) > 1 and loop.args[1].op == "range")) for n in s.walk())

    writes = {key: {k for s in f.body for k, mode in program.effects(s).items() if "write" in mode}
              for key, f in functions.items() if f.entry}
    resizes = {key for key, updated in writes.items() if any(p.name in updated for p in program.packets(key).values())}

    def array(var):
        return replace(var, type=Type("Array", var.type))

    gathers = {}
    def element(src, index, site):
        # A fixed array permits a checked 4-byte transfer. A live extent
        # must be checked at the capture point, before any subsequent write.
        kind = src.type
        on_gpu = any(s in deferred or s in ("scalar", "packet", "element") for s in sources(index))
        if index.op == "index" or not dynamic(src) and not on_gpu:
            return Op("snapshot", kind, (src, rewrite(index)), site=site)
        key = kind, on_gpu, site
        if key not in gathers:
            fn_name = temporary("vgGather", None).name
            data = temporary("vgInput", None, kind)
            at = temporary("vgAt", None, Type("Array", I32) if on_gpu else I32)
            dst = temporary("vgOutput", None, kind)
            packet = temporary("vgExtent", None)
            program.entering[fn_name] = Op("let", args=(packet, Op("packet", packet.type, (data,)))),
            i = Op("word", I32, (at,)) if on_gpu else at
            length = Op("device_length", I32, (packet,))
            valid = Op("valid", BOOL, (fault_buffer(program, temporary), i, length), site=site)
            read = Op("load", kind.element, (data, i))
            store = Op("store", args=(dst, ZERO, read))
            loop = single(Op("if", args=(valid,), body=(store,)))
            program.functions[fn_name] = Function("gpu", (data, at, dst), (loop,))
            gathers[key] = fn_name
        value = temporary("vgElement", None, kind)
        alloc = Op("let", args=(value, Op("allocate", kind, (ONE,))))
        call = Op("call", args=(src, rewrite(index, on_gpu), value), name=gathers[key])
        return Op("sequence", kind, (value,), body=(alloc, call))

    def rewrite(node, handle=False, save=False):
        if node.op == "sequence":
            result = rewrite(node.args[0], handle, save)
            return replace(node, type=result.type, args=(result,), body=tuple(map(rewrite, node.body)))
        if handle:
            kind = Type("Array", node.type)
            if node.op == "select":
                test, yes, no = node.args
                return Op("select", kind, (rewrite(test), rewrite(yes, True, True), rewrite(no, True, True)))
            if node.op == "load":
                src, index = node.args
                if src not in results:
                    return element(src, index, node.site)
                return Op("snapshot", kind, (src,)) if save and src.name in program.arrays else src
            if node.op == "length" and dynamic(node.args[0]):
                packet = Op("packet", kind, node.args)
                return Op("snapshot", kind, (packet,)) if save else packet
            if not sources(node) & deferred:
                return Op("pack", kind, (rewrite(node),))
        if node.op == "var" and (name, node) in deferred:
            return array(node) if handle else Op("word", node.type, (array(node),))
        if node.op == "call" and node.name in functions:
            callee = functions[node.name]
            def argument(p, a):
                freeze = (callee.stage == "cpu" or (a.op == "length" and node.name in resizes)
                          or (a.op == "load" and a.args[0].name in writes[node.name]))
                return rewrite(a, (node.name, p) in deferred, freeze)
            call = replace(node, args=tuple(argument(p, a) for p, a in zip(callee.params, node.args)))
            if (node.name, None) in deferred:
                return array(call) if handle else Op("word", node.type, (array(call),))
            return call
        if node.op in ("let", "assign") and (name, node.args[0]) in deferred:
            dst, value = node.args
            return replace(node, args=(array(dst), rewrite(value, True, True)))
        if node.op == "return" and (name, None) in deferred:
            return replace(node, args=(rewrite(node.args[0], True, True),))
        return replace(node, args=tuple(map(rewrite, node.args)), body=tuple(map(rewrite, node.body)))

    for name, fn in functions.items():
        params = tuple(array(p) if (name, p) in deferred else p for p in fn.params)
        if fn.stage == "cpu":
            result = Type("Array", fn.result) if (name, None) in deferred else fn.result
            body = tuple(map(rewrite, fn.body))
        elif fn.entry:
            sources_by_param = {p: Op("word", p.type, (a,), "domain" if kinds[name, p] == {"packet"} else "")
                                for p, a in zip(fn.params, params) if p != a}
            body = tuple(launches(program, temporary, fn.body, sources_by_param))
            result = fn.result
        else:
            continue
        program.functions[name] = replace(fn, params=params, result=result, body=body)


def launches(program, temporary, steps, bindings):
    """A range consumes a count. Only a proven domain already has a command."""
    for step in steps:
        loop = substitute(step, bindings) if bindings else step
        if loop.op == "parallel" and loop.name != "map":
            index, count = loop.args[:2]
            on_device = any(x.op in ("word", "load", "device_length") for x in count.walk())
            if count.op == "word" and count.name == "domain":
                packet = count.args[0]
            elif on_device and count.op == "range":
                message = "vulkan: a range over several axes requires lengths known before the launch"
                raise ValueError(diagnostic("E0102", message, count.site))
            elif on_device:
                checked = Op("checked_count", I32, (fault_buffer(program, temporary), count), site=loop.site)
                packet, check = publish_count(temporary, checked)
                yield check
            else:
                yield loop
                continue
            size = Op("indirect", I32, (packet, packet))
            loop = replace(loop, args=(index, size))
        yield loop
