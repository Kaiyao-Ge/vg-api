"""Do two iterations of a loop ever touch the same element?"""
from dataclasses import replace
from itertools import product
from math import gcd, prod

from .access import combine, counted_range, linear_forms
from .shapes import axes
from .streams import substitute

# These give equal results for equal operands.
PURE = {*("+ - * / % & | ^ ! ~ << >> < <= > >= == != neg "
          "index select load length axis member cast construct builtin").split()}


def bare(node):
    """Without the checks of indices. Loads of one element are equal, and all of them give zero if it does not exist."""
    if node.op == "sequence":
        return bare(substitute(node.args[0], {let.args[0]: let.args[1] for let in node.body}))
    if node.op == "select" and node.args[0].op == "valid":
        return bare(node.args[1])
    return replace(node, args=tuple(map(bare, node.args)), body=tuple(map(bare, node.body)))


def enclosed(node, loops=()):
    """Every node with the counted loops that run it. Their limits only hold inside the body."""
    yield node, loops
    for x in node.args:
        yield from enclosed(x, loops)
    inner = counted_range(node) if node.op == "for" else None
    for x in node.body:
        yield from enclosed(x, (*loops, inner) if inner else loops)


def times(a, b):
    total = {}
    for (x, j), (y, k) in product(a.items(), b.items()):
        total = combine(total, {tuple(sorted(x + y)): j * k}, 1)
    return total


def without(factors, x):
    i = factors.index(x)
    return factors[:i] + factors[i+1:]


class Limits:
    """What is known about the factors of {factors: coefficient}, the form of all integers here. Factors are numbers."""
    def __init__(self):
        self.least, self.most = {}, {}

    def counted(self, x, n, start=0):
        """0 <= start <= x < n, so n is above start. A limit only contains factors that were there before."""
        if n is None or any(y >= x for t in n for y in t):
            return
        self.least[x], self.most[x] = start, combine(n, {(): 1}, -1)
        if [*n.values()] == [1] and len(t := next(iter(n))) == 1:
            self.least[t[0]] = max(self.least.get(t[0], 0), start + 1)

    def positive(self, form):
        """Certainly above zero? Replace what is subtracted by its limits, the innermost first."""
        def known(t):
            return all(x in self.least for x in t)

        while part := next((t for t, k in form.items() if k < 0 and known(t) and self.most.keys() & t), None):
            x = max(self.most.keys() & part)
            rest = times({without(part, x): form[part]}, self.most[x])
            form = combine({t: k for t, k in form.items() if t != part}, rest, 1)
        return (all(not t or k > 0 and known(t) for t, k in form.items())
                and sum(k * prod(self.least[x] for x in t) for t, k in form.items()) > 0)

    def split(self, form):
        """Equations that follow from form == 0. If w*a + b is zero and b is between -w and w, both a and b are zero."""
        if self.positive(form) or self.positive(combine({}, form, -1)):
            return [{(): 1}]
        strides = {x: {without(t, x): k for t, k in form.items() if x in t} for t in form for x in t}
        for w in [combine({}, s, sign) for s in strides.values() for sign in (1, -1)]:
            a = {(x,): 1 if s == w else -1 for x, s in strides.items() if s in (w, combine({}, w, -1))}
            b = combine(form, times(w, a), -1)
            if (not any((x,) in a for t in b for x in t)
                    and self.positive(combine(w, b, -1)) and self.positive(combine(w, b, 1))):
                return [a, *self.split(b)] if b else [a]
        return [form]


def solvable(rows, differences):
    """Can all these sums be zero in integers, but not all differences?"""
    solved = []

    def remainder(row):
        for pivot, known in solved:
            if k := row.get(pivot):
                row = combine({t: c * known[pivot] for t, c in row.items()}, known, -k)
        return row

    for row in map(remainder, rows):
        step = gcd(*(k for t, k in row.items() if t))
        if row.get((), 0) % step if step else row:
            return False
        if step:
            solved.append((next(t for t in row if t), {t: k // step for t, k in row.items()}))
    return any(map(remainder, differences))


def disjoint(loop, array, steady, loads):
    """No iteration stores into an element of the array that another one stores, or loads if that counts.

    The indices of two iterations are equal only if they are equal on every axis. Nothing writes the steady arrays."""
    loop = bare(loop)
    lane, count = loop.args[:2]
    linear, resolve, lets = linear_forms(loop, steady=steady)
    places = [(n, loops) for s in loop.body for n, loops in enclosed(s)
              if n.op in ("load", "store", "merge") and n.args[0] == array]
    stores = [p for p in places if p[0].op != "load"]

    def common(x):
        """Is this value the same for all iterations?"""
        x = resolve(x)
        if not x.args:
            return x.op in ("literal", "global") or x.op == "var" and x not in lets and x not in axes(lane)
        return x.op in PURE and (x.op != "load" or x.args[0] in steady) and all(map(common, x.args))

    def meet(*pair):
        """Compare the indices. A factor is a value that both iterations share, or that one of them has for itself."""
        numbers, limits = {}, Limits()

        def factor(term, side):
            i = numbers.setdefault((term, None if common(term) else side), len(numbers))
            if term.op in ("length", "axis"):
                limits.least.setdefault(i, 0)
            return i

        def number(x, side):
            form = linear(x)
            if form is None:
                return
            total = {}
            for t, k in form.items():
                part = ({(): 1} if t is None else times(*(number(a, side) for a in t.args)) if t.op == "*" else
                        {(factor(t, side),): 1})
                total = combine(total, part, k)
            return total

        indices = []
        for side, (node, loops) in enumerate(pair):
            for i, n, *start in (*zip(axes(lane), axes(count)), *loops):
                n = number(n, side)
                limits.counted(factor(i, side), n, *start)
            indices.append([number(x, side) for x in axes(node.args[1])])
        rows = [row for x, y in zip(*indices) if (form := combine(x, y, -1)) is not None for row in limits.split(form)]
        return solvable(rows, [{(factor(i, 0),): 1, (factor(i, 1),): -1} for i in axes(lane)])

    return not any(meet(a, b) for a in stores for b in (places if loads else stores))
