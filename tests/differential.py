"""Run with python -m tests.differential --targets cpu-ref vulkan native."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import math
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

import demo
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
    """Vary rank, extents, reach and guards. Every trial sends another shape through the same kernels."""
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
        0 for map, 1 to copy and to filter from, 2 for filtered results. A value may only move from 1 to 2."""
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
            # Both sides leave the same capacity.
            for key, (size, _, use) in state.items():
                if size != other[key][0]:
                    no += f" {key} = {made(size)};"
                if state[key] != other[key]:
                    state[key] = size, None, use
            return f"if ({test}) {{ {yes} }} else {{ {no} }}"
        elif kind == "for":
            after = state.copy()
            text = block(after, depth-1)
            if after != state:  # The second round would start from other capacities.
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


def variants(target, extended):
    yield {}
    if target == "native":
        return
    yield {"fuse": False}
    if target == "vulkan" and extended:
        yield {"storage": "auto", "reference": True}
        yield {"storage": "device", "fuse": False}


def observe(source, target, options):
    demo.build(target)
    device = os.environ.get("VG_TEST_VULKAN", "RTX") if target == "vulkan" else ""
    with tempfile.TemporaryDirectory() as tmp:
        out, log = Path(tmp), io.StringIO()
        path = out / "case.vg"
        path.write_text(source, encoding="utf8")
        code = None
        if target == "native":
            from .test_app import build, run
            try:
                demo.parse(source, source_path=path, target="cpu-ref")
                result = run(build(out, path, target), target)
                text, failed = result.stdout + result.stderr, result.returncode != 0
            except ValueError as ex:
                text, failed = str(ex), True
        else:
            failed = False
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    demo.render(source, out, device, source_path=path, target=target, **options)
                except (subprocess.CalledProcessError, ValueError) as ex:
                    failed = True
                    print(ex)
            text = log.getvalue()
        if failed:
            found = re.search(r"(?m)^VG (E\d{4})\b", text)
            if not found:
                raise RuntimeError(text)
            code = found[1]
        if re.search(r"VUID-|SYNC-HAZARD|Validation Error", text):
            raise RuntimeError(text)
        if code is None:
            tag = {"cpu-ref": "VG cpu-ref", "native": "VG native", "vulkan": "Vulkan:"}[target]
            if tag not in text:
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
    # The compiler may find these before the program starts.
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
    expected = evaluate(source)
    reason = mismatch(expected, observe(source, target, options))
    if reason:
        def fails(candidate):
            return bool(mismatch(evaluate(candidate), observe(candidate, target, options)))
        dest = demo.HERE / "build" / "differential" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "original.vg").write_text(source, encoding="utf8")
        (dest / "reduced.vg").write_text(shrink(source, fails), encoding="utf8")
        raise AssertionError(f"{name} {target} {options}: {reason}. See {dest}")
    return len(expected[0])


def cases(seeds, shapes=(), values=()):
    for seed in seeds:
        yield "seed" + str(seed), generate(seed)
    for seed in shapes:
        yield "shapes" + str(seed), generate_shapes(seed)
    for seed in values:
        yield "values" + str(seed), generate_values(seed)
    from .test_access import HEAT, STEP
    from .test_composition import RETURNS
    from .test_domains import SUM, ZIP
    from .test_reference import CAPACITY, EXPLICIT, INFERRED
    from .test_values import ORDER
    for name in ("arrays", "chain", "graph", "loops", "scan", "reduce"):
        yield name, (demo.EXAMPLES / (name + ".vg")).read_text(encoding="utf8")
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
    cli.add_argument("--targets", nargs="+", choices=("cpu-ref", "vulkan", "native"), default=["cpu-ref"])
    cli.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    cli.add_argument("--shapes", nargs="+", type=int, default=[], help="seeds of two and three dimensional programs")
    cli.add_argument("--values", nargs="+", type=int, default=[], help="seeds of programs that copy and filter arrays")
    cli.add_argument("--extended", action="store_true", help="also test Vulkan auto/reference and device modes")
    args = cli.parse_args()
    runs = observations = 0
    for name, source in cases(args.seeds, args.shapes, args.values):
        for target in args.targets:
            for options in variants(target, args.extended):
                observations += check(name, source, target, options)
                runs += 1
        print(name, "ok", runs, "runs", observations, "observations", flush=True)


if __name__ == "__main__":
    main()
