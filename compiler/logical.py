"""From the typed program to the logical one, which every target starts from."""
from .access import check_access, check_derivatives, check_draws
from .collectives import definition, integer_sum
from .domains import infer_lengths, inline_scalars
from .ir import limited
from .streams import expanded, lower_streams
from .versions import share_values


@limited
def lower(program, reference=False):
    """Everything between the parser and the targets. It changes the typed program that it is given."""
    functions = program.functions
    # Keep main and self-contained kernels (their assignments can size
    # global arrays). Expanded regions need only the caller's scratch.
    reached, used = set(), program.arrays.keys() - program.names.keys()
    stack = list(program.exports) or [n for n, f in functions.items() if n == "main" or (f.entry and not f.params)]
    while stack:
        name = stack.pop()
        if name in reached:
            continue
        reached.add(name)
        for stmt in functions[name].body:
            for op in stmt.walk():
                if op.op == "call" and op.name in functions:
                    stack.append(op.name)
                if op.op == "var" and op.type.array:
                    used.add(op.name)
    program.source = functions.copy()
    program.startup = tuple(s for s in program.startup if s.args[0].name in used)
    infer_lengths(program, reached, used)
    program.functions, program.source = ({n: f for n, f in table.items() if n in reached}
                                         for table in (program.functions, program.source))
    program.arrays = {n: info for n, info in program.arrays.items() if n in used}
    inline_scalars(program)
    check_access(program, reference)
    lower_streams(program)
    # The sequential sum and scan have the place of the first loop that can use them.
    first = {}
    for loop in (s for fn in program.functions.values() for s in fn.body if integer_sum(s)):
        first.setdefault(definition(loop), loop.site)
    program.library |= {name: expanded(program, name, site) for name, site in first.items()}
    share_values(program)
    check_draws(program)
    check_derivatives(program)
    return program
