"""Loops that may store into an array that they also read. A long search: python -m tests.test_disjoint COUNT SEED"""
from itertools import product
import random
import sys
import unittest

from .cases import each
from .differential import check
from .programs import parse
from .reference import evaluate
from .test_app import APPLICATIONS

LOOP = """
gpu void run{number}(int d, int m, int w, Array<int> o, Array<int,2>& t, Array<int>& f) {{
    parallel for ({head}) {{ {body} }}
}}
cpu void trial{number}() {{
    Array<int,2> t(9,9); Array<int> f(81); Array<int> o(9);
    for (int i=0; i<81; ++i) {{ t[i/9,i%9] = i*i%23; f[i] = i*7%31; }}
    for (int i=0; i<9; ++i) o[i] = i*2%5;
    run{number}(3,4,5,o,&t,&f);
    for (int i=0; i<81; ++i) {{ print(t[i/9,i%9]); print(f[i]); }}
}}
"""
I, YX = "int i : range(m)", "int y, int x : range(m,w)"
SEPARATE = {
    "previous row": (I, "t[d,i] = max(t[d-1,i], i > 0 ? t[d-1,i-1] : 0);"),
    "row before the previous one": (I, "t[d,i] = t[d-1,i+1] + t[d-2,i+2];"),
    "diagonal": (I, "t[i+1,d-i+1] = t[i,d-i] + t[i,d-i+1] + t[i+1,d-i];"),
    "diagonal by locals": (I, "int r = i+1; int c = d-r+2; t[r,c] = t[r-1,c] + t[r,c-1];"),
    "knapsack": (I, "t[d,i] = i >= o[d] ? t[d-1,i-o[d]] + 1 : t[d-1,i];"),
    "red and black cells": (I, "f[2*i+1] = f[2*i] + f[2*i+2];"),
    "red and black rows": (YX, "f[2*y*w+x] = f[(2*y+1)*w+x] + 1;"),
    "two halves": (I, "int a = f[2*i]; f[2*i] = f[2*i+1]; f[2*i+1] = a - i;"),
    "butterfly": (I, "int a = f[i]; f[i] = a + f[i+m]; f[i+m] = a - f[i+m];"),
    "backwards": (I, "f[m-1-i] = f[m-1-i] * 2 + f[2*m-i];"),
    "start from another array": (I, "f[o[d]+i] = f[o[d]+i] + f[o[d]+i+m];"),
    "start from a table": (I, "f[t[d,0]+i] += t[i,1];"),
    "start from a long product": (I, "int h0 = d-2; " + "".join(f"int h{k+1} = h{k}*h{k}; " for k in range(7)) +
                                  "f[h7+i] = f[h7+i] + 1;"),
    "start from a nested subscript": (I, "f[o[o[d]%9]+i] = 1; f[o[o[d]%9]+i] += i;"),
    "flat matrix": (YX, "f[y*w+x] = f[y*w+x] * 2 + x;"),
    "flat matrix of known size": ("int y, int x : range(4,5)", "f[y*5+x] = f[y*5+x] * 2 + x;"),
    "flat matrix with wider rows": (YX, "f[(y+1)*(w+2)+x+1] = f[(y+1)*(w+2)+x+1] - x;"),
    "flat previous row": ("int i : range(w)", "f[d*w+i] = f[(d-1)*w+i] + f[(d-2)*w+i];"),
    "flat box": ("int z, int y, int x : range(2,m,w)", "f[(z*m+y)*w+x] = f[z*m*w+y*w+x] + z;"),
    "flat rows": (I, "for (int j=0; j<w; ++j) f[i*w+j] += i > 0 ? j : 1;"),
    "flat rows from the second element": (I, "for (int j=1; j<w; ++j) f[i*w+j-1] += f[i*w+j];"),
    "flat columns": (I, "for (int j=0; j<w; ++j) f[j*m+i] += j;"),
    "flat triangle": (I, "for (int j=0; j<i; ++j) f[i*m+j] += j;"),
    "records": (YX, "for (int c=0; c<3; ++c) f[(y*w+x)*3+c] = f[(y*w+x)*3+2-c] + c;"),
}
MEETING = {
    "left neighbour": (I, "t[d,i] = i > 0 ? t[d,i-1] : 1;"),
    "same diagonal": (I, "t[i+1,d-i] = t[i,d-i+1];"),
    "row and column": ("int i, int j : range(m,w)", "t[i,j] = min(t[i,j], t[i,d] + t[d,j]);"),
    "step from the same array": (I, "f[f[0]+i] = f[i] + 1;"),
    "step of each iteration": (I, "f[i+o[i]*9] = 1;"),
    "even and divided": (I, "f[2*i] = f[4*i] + 1;"),
    "pairs": (I, "f[i/2+i%2*20] = i;"),
    "row of a changed local": (I, "int s = 0; for (int j=0; j<i; ++j) s += w; f[s] = f[s+w] + 1;"),
    "row shorter than its loop": (I, "for (int j=0; j<=w; ++j) if (j < w || i == 3) f[i*w+j] = f[i*w+j] + j;"),
    "row shorter than its range": ("int y, int x : range(m,w)", "if (x < 4) f[y*m+x] += y;"),
    "counters of the same name": (
        I, "for (int j=0; j<w; ++j) f[i*w+j] += j; for (int j=0; j<2*w; ++j) t[i,0] += f[i*w+j];"),
    "flat rows from before the first element": (I, "for (int j=1; j<w; ++j) if (i*w+j > 1) f[i*w+j-2] += f[i*w+j];"),
    "next flat row": (YX, "f[y*w+x] = f[(y+1)*w+x] + 1;"),
}
CONFLICTS = {
    "same element": (I, "if (i < 2) f[d] = i;"),
    "start that one iteration changed": (I, "t[i,0] = 13; f[t[d,0]+i] = 1;"),
}


def program(loops):
    """One program that runs each loop on arrays of its own."""
    return ("".join(LOOP.format(number=n, head=head, body=body) for n, (head, body) in enumerate(loops))
            + f"cpu void main() {{ {' '.join(f'trial{n}();' for n in range(len(loops)))} }}")


def in_place(source):
    """Returns true if every loop stores directly, without a copy and without a check for a second writer."""
    return not any(b.versions or b.owners for b in parse(source, target="vulkan").plan)


def generate(r):
    """Returns a loop as text, and its axes and accesses as expressions for collision()."""
    lanes, count = r.choice([("i", "m"), ("y x", "h w"), ("y x", "h w")])
    lanes, count = lanes.split(), count.split()
    limit, start = r.choice(["w", "3", "h", lanes[0]]), r.choice(["0", "0", "1", "2"])
    rank = r.choice([1, 1, 2])

    def index():
        def term():
            v = r.choice([*lanes, *lanes, "j", "d", "p", "o[d]", f"o[{lanes[-1]}]", "q", "s"])
            return r.choice([v, f"{v}*{r.choice(['w', 'h', '2', '3', '(w+1)', 'h*w', 'd'])}", f"-{v}"])
        flat = [f"{lanes[0]}*w+{r.choice([lanes[-1], 'j'])}", f"(j*h+{lanes[0]})*w+{lanes[-1]}", f"d-{lanes[0]}"]
        return [r.choice([r.choice(flat), "+".join(term() for _ in range(r.randint(1, 2)))])
                + r.choice(["", "", "+1", "-1", "-w", "+w"]) for _ in range(rank)]
    store = index()
    loads = [r.choice([index(), [r.choice(["", "1+", "w+"]) + s for s in store]]) for _ in range(r.randint(0, 2))]
    a, size = ("t", "Array<int,2>") if rank == 2 else ("f", "Array<int>")
    p, q = r.choice(["d+1", lanes[0], "o[d]+1", "2*" + lanes[-1]]), r.choice(["0", "0", f"{a}[{','.join('0' * rank)}]"])
    body = (f"int p = {p}; int q = {q}; int s = 0; s += {lanes[0]}; int sum = 0; "
            f"for (int j={start}; j<{limit}; ++j) {{ {' '.join(f'sum += {a}[' + ','.join(l) + '];' for l in loads)} "
            f"{a}[{','.join(store)}] = sum; }}")
    head = f"{', '.join('int ' + v for v in lanes)} : range({','.join(count)})"
    source = (f"gpu void run(int d, int m, int h, int w, Array<int> o, {size}& {a}) {{\n"
              f"    parallel for ({head}) {{ {body} }}\n}}\n"
              f"cpu void main() {{ Array<int> o(9); {size} {a}({','.join(['64'] * rank)}); run(1,2,3,4,o,&{a}); }}")
    return source, lanes, count, (start, limit), p, store, loads + [["0"] * rank] * (q != "0")


def collision(r, lanes, count, limit, p, store, loads):
    """Tries random parameters. Returns those for which one iteration stores an element that another one accesses, or
    None. Values loaded from the array are taken as 0."""
    def at(code, names):
        return tuple(eval(c, names) for c in code)
    store, loads = [compile(c, "", "eval") for c in store], [[compile(c, "", "eval") for c in l] for l in loads]
    for _ in range(25):
        same = {"m": r.randint(1, 5), "h": r.randint(1, 4), "w": r.randint(1, 4), "d": r.randint(0, 5),
                "o": [r.randint(-3, 5) for _ in range(9)]}
        owner, touched = {}, []
        for lane in product(*(range(same[n]) for n in count)):
            names = same | dict(zip(lanes, lane)) | {"q": 0, "s": lane[0]}
            names["p"] = eval(p, names)
            for names["j"] in range(*(eval(n, names) for n in limit)):
                if owner.setdefault(at(store, names), lane) != lane:
                    return same
                touched += [(at(l, names), lane) for l in loads]
        if any(owner.get(place, lane) != lane for place, lane in touched):
            return same


def search(count, seed):
    """Counts all loops, those that run in place, and those that do not although no collision was found."""
    r, proven, missed = random.Random(seed), 0, 0
    for _ in range(count):
        source, *loop = generate(r)
        claim, met = in_place(source), collision(r, *loop)
        if claim and met:
            raise AssertionError(f"Iterations meet with {met}\n{source}")
        proven += claim
        missed += not claim and not met
    return count, proven, missed


class DisjointTest(unittest.TestCase):
    def test_choice(self):
        parts = I, "vec2 v = vec2(1.0,1.0); v.x = float(m-i); f[int(v.r)+i] = i;"
        for name, loop in (SEPARATE | MEETING | CONFLICTS | {"part of a changed vector": parts}).items():
            with self.subTest(name):
                self.assertEqual(in_place(program([loop])), name in SEPARATE)

    @each({"separate": (SEPARATE.values(), None), "meeting": (MEETING.values(), None)} |
          {name: ([loop], "E0203") for name, loop in CONFLICTS.items()})
    def test_values(self, name, loops, code):
        source = program(loops)
        self.assertEqual(evaluate(source)[1], code)
        for target in APPLICATIONS:
            with self.subTest(target=target):
                check("disjoint " + name, source, target, {})

    def test_random_loops(self):
        _, proven, _ = search(300, 1)
        self.assertGreater(proven, 25)


if __name__ == "__main__":
    print("%d loops, %d in place, %d that never met are not proven" % search(*map(int, sys.argv[1:])))
