"""Run with python -m tests.differential --targets native vulkan."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from . import tools
from .gpu import STORAGE
from .reference import evaluate


def statements(r, depth=3, loop=False):
    """Random control flow over s, the element i and the enclosing counters. A guard always precedes its access."""
    def test():
        return r.choice(["i > 0 && c[i-1] > k", "i == 0 || c[i-1] < k", "(s & 3) == 1", "s%3 == n%2",
                         "!(i+2 >= c.length() || c[i+2]%2 == 0)", "i-k < c.length() && i >= k && b[i-k] > 0"])
    lines = []
    for _ in range(r.randint(1, 3)):
        kind = r.choice(["update", "if", "else", "for", "while"] + ["jump"]*loop) if depth else "update"
        if kind == "update":
            lines.append(r.choice(["s += n;", "s -= c[i]%7;", "s = s ^ n | 4;", "s = (s & 1023) << 1;",
                                   "s = ~s >> 1;"]))
        elif kind == "jump":
            lines.append(f"if ({test()}) {r.choice(['break', 'continue'])};")
        elif kind in ("for", "while"):
            j = "j" + str(depth)
            head = (f"for (int {j}=0; {j}<{r.randint(1, 4)}; ++{j})" if kind == "for" else
                    f"while (n < {r.randint(3, 20)})")
            lines.append(f"{head} {{ ++n; {statements(r, depth-1, True)} }}")
        else:
            other = f" else {{ {statements(r, depth-1, loop)} }}" if kind == "else" else ""
            lines.append(f"if ({test()}) {{ {statements(r, depth-1, loop)} }}{other}")
    return " ".join(lines)


def generate(seed):
    """Generate a bounded program, not expected results. Vary both code and inputs."""
    r = random.Random(seed)
    size = (1, 63, 64, 65, 127, 128, 129, 257)[seed % 8]
    slope, shift = r.randint(1, 9), r.randint(-16, 16)
    term = r.choice(["a[i] + b[i]", "a[i] - b[i]", "a[i]*2 + b[i]/3"])
    project = r.choice(["x*2 + 1", "x > 0 ? x : -x", "x - 7"])
    trials = [(0, -100000), (7, 100000), (r.randrange(20), r.randint(-4, size))]
    trials += [(r.randrange(24), r.randrange(size+1)) for _ in range(3)]
    keys, weight = r.choice([("c", "b"), ("c", "k"), ("a", "map(c,project)"), ("chosen", "mapped"), ("mapped", "-1")])
    calls = "\n".join(f"    trial({offset},{limit});" for offset, limit in trials)
    walk = f"int s = c[i]%1000; int n = 0; {statements(r)}"
    return f"""Array<int> a({size});
Array<int> b({size});
Array<int> middle({size});
Array<int> c({size});
Array<int> chosen;
Array<int> mapped;
Array<int> prefix;
Array<int> bins(7);
int total = 0;
gpu int project(int x) {{ return {project}; }}
gpu int digit(int x) {{ return x > 0 ? x - x/7*7 : 0; }}
gpu bool keep(int x, int k) {{ return x < k; }}
gpu void run(int k) {{
    parallel for (int i : range(a.length())) {{ middle[i] = {term}; }}
    parallel for (int i : range(a.length())) {{ c[i] = middle[i]*{slope} + ({shift}); }}
    chosen = filter(c,keep,k);
    mapped = map(chosen,project);
    prefix = scan(mapped);
    total = sum(mapped);
    scatterAdd(map({keys},digit),{weight},&bins);
}}
gpu void walk(int k) {{ parallel for (int i : range(c.length())) {{ {walk} middle[i] = s; }} }}
cpu int visit(int i, int k) {{ {walk} return s; }}
cpu void trial(int offset, int limit) {{
    for (int i=0; i<a.length(); ++i) {{
        a[i] = i-offset;
        b[i] = offset-i/2;
    }}
    run(limit);
    print(total);
    print(prefix.length());
    for (int i=0; i<prefix.length(); ++i) print(prefix[i]);
    for (int i=0; i<c.length(); ++i) print(c[i]);
    for (int i=0; i<bins.length(); ++i) print(bins[i]);
    walk(limit);
    for (int i=0; i<c.length(); i += 1+i/8) {{ print(middle[i]); print(visit(i,limit)); }}
}}
cpu void main() {{
{calls}
}}
"""


def generate_shapes(seed):
    """Vary rank, extents, reach and guards. Every trial runs the same kernels with another shape."""
    r = random.Random(seed)
    rank = r.choice([2, 3])
    names = ["z", "y", "x"][-rank:]
    axis = r.randrange(rank)
    fill = r.choice(["n-1-i"]*3 + ["i/2", "n-i"])
    scatter = r.random() < 0.3
    inplace = r.random() < 0.5
    src = "dst" if inplace else "src"

    def at(k, sub):
        return ",".join(names[:k] + [sub] + names[k+1:])
    reads = []
    for _ in range(r.randint(1, 3)):
        k, step = r.randrange(rank), r.choice([-2, -1, 1, 2])
        v = names[k]
        sub = f"{v}+{step}" if step > 0 else f"{v}{step}"
        guard = f"{sub} < {src}.length({k})" if step > 0 else f"{sub} >= 0"
        # A scatter may already conflict. Keep one possible error per loop.
        reads.append(r.choice([f"if ({guard}) s += {src}[{at(k, sub)}];"]*3 +
                              [f"s += {src}[{at(k, f'{guard} ? {sub} : {v}')}];"]*3 +
                              ([] if scatter else [f"s += {src}[{at(k, sub)}];"])))
    keyed = at(axis, f"key[{names[axis]}]")
    if not scatter and r.random() < 0.5:
        reads.append(f"s += {src}[{keyed}];")
    test = r.choice(["", f"if ({names[-1]} > 0) "])
    body = "\n        ".join(reads + [f"{test}dst[{keyed if scatter else ','.join(names)}] = s;"])
    index, sizes = ",".join(names), ",".join("dhw"[-rank:])
    loop = "int " + ", int ".join(names)
    shape = ",".join(f"dst.length({k})" for k in range(rank))
    nest = " ".join(f"for (int {v}=0; {v}<q.length({k}); ++{v})" for k, v in enumerate(names))
    calls = "\n".join("    trial(" + ",".join(str(r.randint(1, 6)) for _ in names) + ");" for _ in range(4))
    edge = ",".join("i" if k == axis else "0" for k in range(rank))
    return f"""int total = 0;
Array<int,{rank}> board({",".join("423"[-rank:])});
Array<int> line(6);
gpu void rim() {{
    parallel for ({loop} : range({shape.replace("dst", "board")})) board[{index}] += {names[-1]};
    parallel for (int i : range(board.length({axis}))) line[i] = board[{edge}]*2;
    total = sum(line);
}}
gpu void step(Array<int> key, {"" if inplace else f"Array<int,{rank}> src, "}Array<int,{rank}>& dst) {{
    parallel for ({loop} : range({shape})) {{
        int s = {names[0]};
        {body}
    }}
    parallel for ({loop} : range({shape})) {{ dst[{index}] = dst[{index}]*2 - {names[-1]}; }}
    total = sum(dst);
}}
cpu void trial(int {", int ".join(sizes.split(","))}) {{
    Array<int,{rank}> p({sizes});
    Array<int,{rank}> q({sizes});
    int n = p.length({axis});
    Array<int> key(n);
    for (int i=0; i<n; ++i) key[i] = {fill};
    int next = 0;
    {nest} {{
        p[{index}] = next*3;
        q[{index}] = 50-next;
        ++next;
    }}
    step(key,{"" if inplace else "p,"}&q);
    print(total);
    {nest} print(q[{index}]);
    rim();
    print(total);
    board = q;
    rim();
    print(total);
}}
cpu void main() {{
{calls}
}}
"""


VALUES = """struct Box {{ Array<int> v; int k; }};
Array<int> p({n});
Array<int> a({n});
Array<int> m({n});
Array<int> w({n});
Array<int> b({n});
Array<int> s({n});
Array<int> u;
gpu int twice(int x) {{ return x*2 - 3; }}
gpu int shift(int x) {{ return x + {read}; }}
gpu bool good(int x) {{ return x > {limit}; }}
gpu bool above(int x) {{ return x > s.length(); }}
gpu void select() {{ b = filter(a,good); }}
gpu void follow() {{ s = {follow}; }}
gpu void infer() {{ u = {infer}; }}
gpu void pick(Array<int> x, Array<int>& y) {{ y = filter(x,good); }}
gpu void choose(Array<int> x, Array<int>& y) {{ y = filter(x,above); }}
gpu void apply(Array<int> x, Array<int>& y) {{ y = map(x,twice); }}
gpu void add(Array<int> x, Array<int>& y) {{ y = map(x,shift); }}
gpu void prefix(Array<int> x, Array<int>& y) {{ y = scan(x); }}
gpu int total(Array<int> x) {{ return sum(x); }}
cpu Array<int> make(int n, int k) {{
    Array<int> r(n);
    for (int i=0; i<n; ++i) r[i] = (k+i*i)%7;
    return r;
}}
cpu Box pack(Array<int> x, int k) {{ return Box{{x,k}}; }}
cpu void show(Array<int> x) {{
    print(x.length());
    for (int i=0; i<x.length(); ++i) print(x[i]);
}}
cpu void trial(int n) {{
    {body}
}}
cpu void main() {{
    trial({n});
}}
"""


def generate_values(seed):
    """Vary how arrays are copied, replaced, borrowed and filtered. One program in four ends with a fault."""
    r = random.Random(seed)
    n, base = r.randint(2, 5), r.choice("am")
    names = iter(range(1000))

    def made(size):
        return f"make(n{size-n:+},{r.randint(0, 6)})"

    def step(state, depth):
        """One statement. The state maps each array to its capacity, its length if known, and its use:
        0 for the target of map, 1 for the source of copies and filters, 2 for filtered results. An array with use 1
        can be assigned to one with use 2, but not the other way round."""
        x, y = r.choice(list(state)), r.choice(list(state))
        (cap, live, source), (room, _, target) = state[x], state[y]
        kind = r.choice(["assign", "map"]*3 + ["make", "fresh", "store", "copy", "box", "select", "follow", "infer", "pick", "sum"] +
                        ["if", "for"]*depth)
        if kind == "assign" and (source == target or (source, target) == (1, 2)):
            text = f"{y} = {x};"
            state[y] = cap, live, target
        elif kind == "make":
            size = r.randint(n-1, n+1)
            text = f"{y} = {made(size)};"
            state[y] = size, size, target
        elif kind == "fresh":
            size, y = r.randint(n-1, n+3), f"c{next(names)}"
            text = f"Array<int> {y}({size});"
            state[y] = size, size, 1
        elif kind == "store":
            i = r.randrange(room)
            text = f"if ({y}.length() > {i}) {y}[{i}] {r.choice(['=', '+='])} {r.randint(0, 9)};"
        elif kind in ("copy", "box"):
            y = f"c{next(names)}"
            text = f"Array<int> {y} = {x};" if kind == "copy" else f"Box {y} = pack({x},{r.randint(0, 9)});"
            y += ".v" * (kind == "box")
            state[y] = state[x]
        elif kind == "select" and state["a"][0] <= state["b"][0]:
            y, text = "b", "select();"
            state[y] = state[y][0], None, 2
        elif kind == "follow" and state["b"][0] <= state["s"][0]:
            y, text = "s", "follow();"
            state[y] = state[y][0], state["b"][1], 2
        elif kind == "infer" and state[base][0] <= state["u"][0]:
            y, text = "u", "infer();"
            state[y] = state[y][0], None, 2
        elif kind == "pick" and n <= room and y in ("b", "s", "v"):
            text = f"{r.choice(['pick'] + ['choose']*(y != 's'))}(p,&{y});"
            state[y] = room, None, 2
        elif kind == "map" and source == target == 0 and cap == room:
            text = f"{r.choice(['apply', 'prefix'] + ['add']*(y != 'w'))}({x},&{y});"
        elif kind == "sum":
            return f"print(total({x}));"
        elif kind == "if":
            other = state.copy()
            test = r.choice([f"n > {r.randint(1, 5)}", f"total({x}) > {r.randint(0, 20)}"])
            yes, no = block(state, depth-1), block(other, depth-1)
            # Give each array the same capacity after both branches.
            for key, (size, _, use) in state.items():
                if size != other[key][0]:
                    no += f" {key} = {made(size)};"
                if state[key] != other[key]:
                    state[key] = size, None, use
            return f"if ({test}) {{ {yes} }} else {{ {no} }}"
        elif kind == "for":
            after = state.copy()
            text = block(after, depth-1)
            if after != state:  # The second iteration would start with other capacities.
                return step(state, depth)
            i = f"i{next(names)}"
            return f"for (int {i}=0; {i}<{r.randint(0, 3)}; ++{i}) {{ {text} }}"
        else:
            return step(state, depth)
        return f"{text} show({y});"

    def block(state, depth):
        inner = state.copy()
        text = " ".join(step(inner, depth) for _ in range(r.randint(1, 2)))
        state.update((k, inner[k]) for k in state)
        return text

    state = {"a": (n, n, 1), "m": (n, n, 0), "w": (n, n, 0)}
    lines = [f"for (int i=0; i<n; ++i) {{ p[i] = i*{r.randint(1, 5)}%7; a[i] = 6-i; }}"]
    # A filtered array is assigned before anything reads it.
    for name, fill in (("b", "select();"), ("s", "follow();"), ("v", "pick(p,&v);")):
        lines += [f"Array<int> v({n});"] * (name == "v")
        lines.append(r.choice([fill, f"{name} = {made(n)};"]))
        state[name] = n, None, 2
    lines.append("show(u);")
    state["u"] = n, None, 2
    lines += [step(state, 2) for _ in range(r.randint(4, 9))]
    lines += [f"show({k});" for k in state]
    if r.random() < 0.25:
        lines.append(r.choice([f"a = {made(n)}; b = {made(n-1)}; {r.choice(['select()', 'pick(p,&b)'])};",
                               "w = m; add(m,&w);", "choose(p,&s);"]))
    return VALUES.format(n=n, body="\n    ".join(lines), limit=r.randint(0, 5),
                         read=r.choice(["w[0]", "w.length()"]), follow=r.choice(["scan(b)", "map(b,twice)"]),
                         infer=r.choice([f"scan({base})", f"map({base},twice)"]))


TRANSFERS = """struct Pair { int n; int m; };
Array<int> a(N);
Array<int> b(N);
Array<int,2> g(W,7);
Array<Pair> p(N);
Array<int> f;
gpu bool chosen(int x, int k) { return (x & 7) < k; }
gpu void fill(Array<int>& x, int k) { parallel for (int i : range(x.length())) x[i] = i*k & 1023; }
gpu void patch(Array<int>& x, int k) { parallel for (int i : range(x.length())) { if (i%5 == k) x[i] = k; } }
gpu void add(Array<int> x, Array<int>& y, int k) { parallel for (int i : range(y.length())) y[i] += x[i] + k; }
gpu void grid(int k) { parallel for (int y, int x : range(W,7)) g[y,x] += y*k + x; }
gpu void pairs(int k) { parallel for (int i : range(N)) p[i].m = p[i].n + a[i]*k; }
gpu void pick(Array<int> x, int k) { f = filter(x,chosen,k); }
gpu void beyond(Array<int>& x, int k) { parallel for (int i : range(N)) x[i+k] = i; }
gpu int total(Array<int> x) { return sum(x); }
cpu int mix(int h, int x) { return (h*31 + x) & 1048575; }
cpu void main() {
    int h = 1;
    int at = 1;
    pick(a,0);
    BODY
    for (int i=0; i<N; ++i) h = mix(h,a[i] + 3*b[i]);
    for (int i=0; i<N; ++i) h = mix(h,p[i].n - p[i].m);
    for (int x=0; x<7; ++x) for (int y=0; y<W; ++y) h = mix(h,g[y,x]);
    print(h);
}
"""


def generate_transfers(seed, sizes=(5, 40, 300, 1000)):
    """Mix loops of the CPU in every order with launches, copies, live lengths and storage that is used again."""
    r = random.Random(seed)
    n = r.choice(sizes)
    w = max(1, n//7)
    names = iter(range(1000))

    def step(nested=True):
        if nested and r.random() < 0.25:
            return f"for (int k=0; k<3; ++k) {{ {step(False)} {step(False)} }}"
        between = step(False) if nested else ""
        x, y = r.sample("ab", 2)
        k, few = r.randint(0, 7), r.randint(1, 12)
        i = r.randrange(n)
        jump = f"at = (at*1103 + {r.randint(1, 999)})%N;"
        name = f"c{next(names)}"
        return r.choice([
            # Launches
            f"fill(&{x},{k});", f"patch(&{x},{k%5});", f"add({y},&{x},{k});", f"grid({k});", f"pairs({k});",
            f"pick({x},{k});", f"print(total({x}));", f"print(total(f)); print(f.length());",
            # Single elements
            f"{x}[{i}] = {k};", f"{x}[{i}] += {k};", f"print({x}[{i}]);", f"p[{i}].n = {k}; print(p[{i}].m);",
            f"print({x}[{i}]); print({x}[{r.randrange(n)}]); {x}[{r.randrange(n)}] = {k}; print({x}[{i}]);",
            # Loops in order, backwards, over neighbours, columns and random places
            f"for (int i={r.randrange(n)}; i<N; ++i) {x}[i] = i*{k};",
            f"for (int i=N-1; i>={r.randrange(n)}; --i) {x}[i] = {r.choice([x, y])}[i] + {k};",
            f"for (int i=0; i<N; i+={few}) {x}[i] += {k};",
            f"for (int i=1; i<N; ++i) {x}[i] = ({x}[i-1] + {y}[N-i]) & 1023;",
            f"for (int i=N/2; i<N; ++i) {{ {x}[i-N/2] = {x}[i] + {k}; h = mix(h,{y}[i]); }}",
            f"for (int x=0; x<7; ++x) for (int y=0; y<W; ++y) g[y,x] = {r.choice(['g[y,x]*2 & 1023', 'x*y'])};",
            f"for (int y=1; y<W; ++y) for (int x=0; x<7; ++x) h = mix(h,g[y,x] - g[y-1,6-x]);",
            f"for (int j=0; j<{10*few}; ++j) {{ {jump} {x}[at] = {r.choice(['j', x + '[N-1-at] + 1'])}; }}",
            f"for (int j=0; j<{10*few}; ++j) {{ {jump} h = mix(h,{x}[at]); }}",
            f"for (int i=0; i<N; i+={few}) p[i].{r.choice('nm')} += {x}[i];",
            f"for (int i=0; i<f.length(); ++i) h = mix(h,f[f.length()-1-i]); print(h);",
            f"for (int i=0; i<f.length(); i+={few}) f[i] = {k};",
            # Copies and storage that another array had before
            f"{x} = {y};", f"{x} = {y}; {y}[{i}] = {k}; print({x}[{i}]);",
            f"if (h >= 0) {{ Array<int> {name} = {x}; {between} {name}[{i}] += 1; h = mix(h,{name}[{n-1-i}]); "
            f"{r.choice([x, y])} = {name}; }}",
            f"if (h >= 0) {{ Array<int> {name}(N); {r.choice([f'{name}[{i}] = 7;', f'add({x},&{name},1);', ''])} "
            f"for (int i=0; i<N; i+={few}) h = mix(h,{name}[i]); }}",
        ])

    lines = [step() for _ in range(r.randint(8, 16))]
    if seed%8 == 7:  # The next observation reports the fault, wherever the array is stored.
        lines.insert(r.randrange(len(lines)), f"beyond(&{r.choice('ab')},{r.randint(1, n)}); a[0] = 1;")
    source = TRANSFERS.replace("BODY", "\n    ".join(lines))
    return re.sub(r"\bW\b", str(w), re.sub(r"\bN\b", str(n), source))


CALLS = """OUTSIDE
gpu int at(Array<int> x, int i) { int s = x[i]; return s*s % 101; }
gpu int at(Array<int,2> x, int y, int i) { int s = x[y,i]; return s*s % 101; }
gpu void fill(Array<int>& v, int k) { parallel for (int i : range(v.length())) { v[i] = i*k % 53; } }
gpu void fill(Array<int,2>& v, int k) {
    parallel for (int y, int x : range(v.length(0), v.length(1))) { v[y,x] = (y*11 + x*k) % 53; }
}
gpu void beyond(Array<int> u, Array<int>& v) { parallel for (int i : range(u.length())) { v[i] = u[i+1]; } }
FUNCTIONS
cpu void show(Array<int> x) { for (int i=0; i<x.length(); ++i) print(x[i]); }
cpu int add(int x, int y, int z) { return x*100 + y*10 + z; }
STEPS
cpu void trial(int k) {
    INSIDE
    fill(&a,3+k); fill(&b,5); fill(&d,7); fill(&p,2); fill(&q,3+k); fill(&g,5);
    BODY
    AFTER
}
cpu void main() {
    trial(1);
    trial(6);
}
"""


def generate_calls(seed):
    """Calls of GPU functions that follow each other. Their ranges, their arrays and the elements that they read vary,
    so some of the loops can share a launch and others must not. Some calls stand in an expression that also reads an
    array. Some programs read only a few of the arrays at the end."""
    r = random.Random(seed)
    n, h, w = r.choice((1, 7, 64, 129)), r.randint(1, 9), r.randint(1, 9)
    other = seed%4 == 2  # Give the last array of each kind another length or shape. No loop may leave its arrays.

    def function(name, grid):
        kind, index, first, last = (("Array<int,2>", "int y, int i", "y", ",i") if grid else
                                    ("Array<int>", "int i", "i", ""))
        at, length = first + last, "length(0)" if grid else "length()"
        read = r.choice([f"u[{at}]"]*3 + [
            f"v[{at}]", f"({first} > 0 ? u[{first}-1{last}] : k)", f"({first} > 0 ? v[{first}-1{last}] : 1)",
            f"({first}+1 < u.{length} ? u[{first}+1{last}] : 2)", f"at(u,{at})", f"at(v,{at})"])
        value = f"({read}*{r.randint(1, 5)} + {r.choice([f'u[{at}]', f'v[{at}]', 'k', first])}) % 1009"
        body = r.choice([f"v[{at}] = {value};"]*3 + [
            f"v[{at}] += {value};", f"if (({first}+k)%3 > 0) v[{at}] = {value};",
            f"v[v.{length}-1-{first}{last}] = {value};", f"v[{at}] = k; v[{at}] += {value};",
            f"int s = {value}; for (int j=0; j<3; ++j) s += j*k; v[{at}] = s;",
            f"int s = {value}; v[{at}] = s; v[{at}] += s%7;"])
        whole = "v" if other else r.choice("uvv")
        size = f"{whole}.length(0), {whole}.length(1)" if grid else f"{whole}.length()"
        return (f"gpu void f{name}({kind} u, {kind}& v, int k) {{ parallel for ({index} : range({size})) {{ {body} }} }}\n"
                f"cpu int g{name}({kind} u, {kind}& v, {kind}& w, int k) {{ f{name}(u,&v,k); f{name}(v,&w,k); return k%5; }}")

    kinds = [r.random() < 0.4 for _ in range(r.randint(5, 8))]
    functions = [function(i, grid) for i, grid in enumerate(kinds)]

    def calls(count, *scalars):
        made = []
        for _ in range(count):
            f = r.randrange(len(kinds))
            u, v = (r.choice("pqog" if kinds[f] else "abcd") for _ in range(2))
            if other and (v in "dg" or u == "g"):
                u = v = "g" if kinds[f] else "d"
            made.append(f"f{f}({u},&{v},{r.choice(['k', '2', 'k*3+1', *scalars])});")
        return " ".join(made)

    def value(*scalars):
        """A call that writes two arrays and returns a number."""
        f = r.randrange(len(kinds))
        names = "pqo" if kinds[f] else "abc"
        v, w = r.sample(names, 2)
        return f"g{f}({r.choice(names)},&{v},&{w},{r.choice(scalars)})"

    def mixed(*scalars):
        """An expression with calls and reads in any order."""
        parts = [value("k", "2", *scalars), value("k", "3", *scalars), f"{r.choice('abc')}[{n-1}]%7",
                 f"{r.choice('pqo')}[0,{w-1}]%5"]
        x, y, z = r.sample(parts, 3)
        return r.choice([f"{x} + {y}*2 - {z}", f"({x} > 1 ? {y} : {z})", f"({x} > 1 && {y} < 4 ? 1 : 0)",
                         f"add({x}, {y}, {z})"])

    def step(i):
        x, y = r.sample("abc", 2)
        few = r.randint(2, 5)
        return r.choice([
            calls(few), calls(few), f"for (int t=0; t<{r.randint(0, 4)}; ++t) {{ {calls(few, 't', 'k+t')} }}",
            f"if (k > {r.randint(0, 6)}) {{ {calls(few)} }} else {{ {calls(2)} }}",
            f"for (int t=0; t<4; ++t) {{ {calls(1, 't')} if (t == {r.randint(0, 3)}) break; {calls(few, 't')} }}",
            f"{calls(1)} print({x}[{n-1}]); {calls(1)}", f"{calls(2)} {x} = {y}; {calls(2)}",
            f"{calls(1)} int m{i} = k*2; {calls(2, f'm{i}')}",
            f"{calls(1)} int m{i} = {mixed()}; {calls(1)} print(m{i});",
            f"if ({mixed()} > 1) {{ {calls(2)} }}",
            f"for (int t=0; {value('t')} < {r.randint(1, 4)}; ++t) {{ {calls(2, 't')} }}",
            f"int m{i} = 3; while (m{i} > 0 && {mixed(f'm{i}')} < 9) {{ --m{i}; {calls(2)} }}"])

    body = [step(i) for i in range(r.randint(4, 8))]
    if seed%8 == 7:  # Only this loop leaves its array.
        body.insert(r.randrange(len(body)), f"{calls(1)} beyond(a,&c); {calls(1)}")
    sizes = [n, n, n, n + other]
    sides = [(h, w)]*3 + [(w, h) if other else (h, w)]
    arrays = " ".join([f"Array<int> {x}({size});" for x, size in zip("abcd", sizes)] +
                      [f"Array<int,2> {x}({y},{z});" for x, (y, z) in zip("pqog", sides)])
    outside, inside = r.choice([(arrays, ""), ("", arrays)])
    after = [f"show({x});" for x in "abcd"] + [f"show(flatten({x}));" for x in "pqog"]
    if seed%2:
        after = r.sample(after, 3)
        after[0] = "if (k > 3) " + after[0]
        after.append(f"print({mixed()});")  # Nothing after this expression reads an array.
    steps = ""
    if inside and seed%3:  # The arrays belong to the caller.
        params = ", ".join([f"Array<int>& {x}" for x in "abcd"] + [f"Array<int,2>& {x}" for x in "pqog"])
        steps = f"cpu void steps({params}, int k) {{\n    " + "\n    ".join(body) + "\n}"
        body = [f"steps({', '.join('&' + x for x in 'abcdpqog')}, k);"]
    parts = {"OUTSIDE": outside, "INSIDE": inside, "FUNCTIONS": "\n".join(functions), "STEPS": steps,
             "BODY": "\n    ".join(body), "AFTER": " ".join(after)}
    return re.sub("|".join(parts), lambda m: parts[m[0]], CALLS)


def generate_steady(seed):
    """Repeat a request, then perturb its row, arguments, captured state or destination."""
    r = random.Random(seed)
    n = r.choice((3, 7, 17, 129))
    operation = r.choice(("x+k", "2*x-k", "x*k", "x*x+k"))
    edits = ["m[row,col]+=5;", "m[1-row,col]+=2;", "row=1-row;", "k+=3;", "bias+=7;", "out[col]=-1;"]
    r.shuffle(edits)
    calls = [f"    trial({r.randrange(2)},{r.randrange(n)},{r.randint(1,5)},0);" for _ in range(4)]
    if seed % 3 == 2:
        calls[-1] = "    trial(0,0,2,1);"  # The row has switched to 1 when the last argument is evaluated.
    body = "\n    ".join(edit + " out=wrap(m[row],k); print(out[col]);" for edit in edits)
    trials = "\n".join(calls)
    declaration = f"steady Array<int> out({n});"
    return f"""
int bias = 1;
{declaration if seed % 2 else ""}
gpu int adjust(int x, int k) {{ return {operation}+bias; }}
gpu Array<int> compute(Array<int> a, int k) {{ return map(a,adjust,k); }}
cpu Array<int> wrap(Array<int> a, int k) {{ return compute(a,k); }}
cpu void trial(int row, int col, int k, int fail) {{
    Array<int,2> m(2,{n});
    m[0,col]=3; m[1,col]=9;
    {"" if seed % 2 else declaration}
    for (int j=0; j<3; ++j) {{
        out=wrap(m[row],k);
        print(out[col]);
    }}
    Array<int> saved=out;
    {body}
    print(saved[col]);
    if (fail>0) out=wrap(m[row+1],k);
    print(42);
}}
cpu void main() {{
{trials}
}}
"""


def variants(target, extended):
    yield {}
    yield {"fuse": False}
    if target == "vulkan" and extended:
        yield {"storage": "auto", "reference": True}
        yield {"storage": STORAGE, "fuse": False}


def launched(source):
    """A Vulkan program without a launch runs only on the CPU. Add a launch that does not affect the observed values."""
    return source.replace("cpu void main() {", """Array<int> launches(1);
gpu void launch() { parallel for (int i : range(1)) launches[i] = 1; }
cpu void main() { launch();""")


def observe(source, target, options, *, diagnostic=False):
    device = os.environ.get("VG_TEST_VULKAN", "RTX") if target == "vulkan" else ""
    with tempfile.TemporaryDirectory() as tmp:
        log = io.StringIO()
        code, failed = None, False
        with redirect_stdout(log), redirect_stderr(log):
            try:
                tools.render(source, Path(tmp), device, target=target, **options)
            except (subprocess.CalledProcessError, ValueError) as ex:
                failed = True
                print(ex)
        text = log.getvalue()
        if failed:
            found = re.search(r"(?m)^VG (E\d{4})\b", text)
            if not found:
                raise RuntimeError(text)
            code = found[1]
            if diagnostic:
                # Exclude timing summaries and the command containing a temporary path.
                code = re.split(r"(?m)^(?:VG |Command )", text[found.start(1):], 1)[0].rstrip()
        if re.search(r"VUID-|SYNC-HAZARD|Validation Error", text):
            raise RuntimeError(text)
        if code is None and ("dispatches=" if target == "vulkan" else "VG native") not in text:
            raise RuntimeError("No execution evidence for " + target + "\n" + text)
        values = []
        for line in text.splitlines():
            if re.fullmatch(r"-?\d+", line):
                values.append(int(line))
            elif re.fullmatch(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|inf|nan)", line, re.I):
                values.append(float(line))
        return values, code


def mismatch(expected, actual):
    (xs, err), (ys, got) = expected, actual
    if err != got:
        return f"expected diagnostic {err}, got {got}"
    # The compiler may report these errors before the program starts.
    if err in ("E0103", "E0202") and not ys:
        return ""
    if len(xs) != len(ys):
        return f"expected {len(xs)} observations, got {len(ys)}"
    for i, (x, y) in enumerate(zip(xs, ys)):
        if isinstance(x, float):
            if math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-6):
                continue
        elif x == y:
            continue
        return f"observation {i}: expected {x}, got {y}"
    return ""


def shrink(source, fails):
    """Greedily remove entire independent trials. Never delete an arbitrary VG line."""
    for line in source.splitlines(keepends=True):
        if line.startswith("    trial("):
            candidate = source.replace(line, "", 1)
            if fails(candidate):
                source = candidate
    return source


def check(name, source, target, options):
    def compare(candidate):
        # Generated declarations start on their own lines. Preserve coordinates for the diagnostic comparison.
        plain = re.sub(r"(?m)^([ \t]*)steady\b", r"\1      ", candidate)
        expected = evaluate(plain)
        actual = observe(candidate, target, options, diagnostic=plain != candidate)
        if plain != candidate:
            control = observe(plain, target, options, diagnostic=True)
            if actual != control:
                return 0, f"steady changed {control} to {actual}"
            values, error = actual
            actual = values, error and error[:5]
        return len(expected[0]), mismatch(expected, actual)

    count, reason = compare(source)
    if reason:
        def fails(candidate):
            return "    trial(" in candidate and bool(compare(candidate)[1])
        dest = tools.HERE / "build" / "differential" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "original.vg").write_text(source, encoding="utf8")
        (dest / "reduced.vg").write_text(shrink(source, fails), encoding="utf8")
        raise AssertionError(f"{name} {target} {options}: {reason}. See {dest}")
    return count


def cases(seeds, shapes=(), values=(), transfers=(), calls=(), steady=()):
    for seed in seeds:
        yield "seed" + str(seed), generate(seed)
    for seed in shapes:
        yield "shapes" + str(seed), generate_shapes(seed)
    for seed in values:
        yield "values" + str(seed), generate_values(seed)
    for seed in transfers:
        yield "transfers" + str(seed), generate_transfers(seed)
    for seed in calls:
        yield "calls" + str(seed), generate_calls(seed)
    for seed in steady:
        yield "steady" + str(seed), generate_steady(seed)
    from .test_access import HEAT, STEP
    from .test_composition import RETURNS
    from .test_domains import SUM, ZIP
    from .test_reference import CAPACITY, EXPLICIT, INFERRED
    from .test_values import ORDER
    for name in ("arrays", "chain", "graph", "loops", "scan", "reduce"):
        yield name, tools.example(name + ".vg").read_text(encoding="utf8")
    yield "stencil", HEAT
    yield "lengths", SUM
    yield "zip", ZIP
    yield "explicit", EXPLICIT
    yield "inferred", INFERRED
    yield "returns", RETURNS
    yield "capacity", CAPACITY
    yield "snapshot", ORDER.replace("CALL", "show(total, change());")
    yield "float", """Array<float> a(65);
float score = 0;
gpu void run() { score = dot(a,a); }
cpu void main() {
    for (int i=0; i<a.length(); ++i) a[i] = float(i)/17.0;
    run(); print(score);
}"""
    yield "fault", STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];").replace(
        "step(data", "print(42); step(data").replace("print(other[0])", "print(other[2])")
    yield "alias", STEP.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;").replace(
        "step(data, &other)", "step(data, &data)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--targets", nargs="+", choices=("native", "vulkan"), default=["native"])
    cli.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    cli.add_argument("--shapes", nargs="+", type=int, default=[], help="seeds of two and three dimensional programs")
    cli.add_argument("--values", nargs="+", type=int, default=[], help="seeds of programs that copy and filter arrays")
    cli.add_argument("--transfers", nargs="+", type=int, default=[], help="seeds of CPU loops between launches")
    cli.add_argument("--calls", nargs="+", type=int, default=[], help="seeds of GPU calls that follow each other")
    cli.add_argument("--steady", nargs="+", type=int, default=list(range(4)), help="seeds of repeated function returns")
    cli.add_argument("--extended", action="store_true", help="also test Vulkan auto/reference and device modes")
    args = cli.parse_args()
    runs = observations = 0
    for name, source in cases(args.seeds, args.shapes, args.values, args.transfers, args.calls, args.steady):
        for target in args.targets:
            for options in variants(target, args.extended):
                observations += check(name, source, target, options)
                runs += 1
        print(name, "ok", runs, "runs", observations, "observations", flush=True)
    sys.exit(tools.stop() or None)


if __name__ == "__main__":
    main()
