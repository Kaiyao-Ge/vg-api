"""Loops of GPU functions that follow each other share a launch, if no iteration needs what another one writes."""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from . import tools
from .cases import each
from .differential import check, generate_calls
from .gpu import GpuTest
from .reference import evaluate

LOOPS = """gpu void twice(Array<int> u, Array<int>& v) {
    parallel for (int i : range(u.length())) { v[i] = u[i]*2 + 1; }
}
gpu void left(Array<int> u, Array<int>& v) {
    parallel for (int i : range(u.length())) { v[i] = (i > 0 ? u[i-1] : 7) + v[i]; }
}
gpu void later(Array<int> u, Array<int>& v) {
    parallel for (int i : range(u.length())) { v[i] = 100; v[i] += u[i]; }
}
gpu void turn(Array<int> u, Array<int>& v) {
    parallel for (int i : range(u.length())) { v[u.length()-1-i] = u[i]; }
}
gpu void next(Array<int> u, Array<int>& v) { parallel for (int i : range(u.length())) { v[i] = u[i+1]; } }
gpu void rows(Array<int,2>& v, int k) {
    parallel for (int y, int x : range(v.length(0), v.length(1))) { v[y,x] = v[y,x]*3 + y*k + x; }
}
gpu void flip(Array<int>& v) { parallel for (int i : range(v.length())) { v[i] = i - v[i]; } }
cpu void show(Array<int> a) { for (int i=0; i<a.length(); ++i) print(a[i]); }
"""
# The statements of a function and the number of launches. The arrays a, b and c have 9 elements, d has 10.
PLACES = {
    "sequence": ("twice(a,&b); left(a,&c); twice(b,&b);", 1),
    "loop": ("for (int t=0; t<5; ++t) { twice(a,&b); left(a,&c); }", 5),
    "round that runs never": ("for (int t=0; t<k-3; ++t) { twice(a,&b); left(a,&c); }", 0),
    "early exit": ("for (int t=0; t<5; ++t) { twice(a,&b); if (t == k) break; left(a,&c); }", 7),
    "branch": ("if (k > 2) { twice(a,&b); left(a,&c); } else { twice(c,&a); }", 1),
    "one of the calls in a branch": ("twice(a,&b); if (k > 2) { left(a,&c); }", 2),
    "neighbour of a written array": ("twice(a,&b); left(b,&c);", 2),
    "write to a neighbour": ("left(a,&b); twice(b,&a);", 2),
    "same element from two iterations": ("twice(a,&b); turn(a,&b);", 2),
    "other length": ("twice(a,&b); twice(d,&d);", 2),
    "statement of the CPU": ("twice(a,&b); a[2] = 5; twice(a,&c);", 2),
    "result of the CPU": ("twice(a,&b); print(b[2]); twice(a,&c);", 2),
    "same array twice": ("left(b,&b); twice(a,&a);", 1),
    "old value after a write": ("later(b,&b); later(a,&c);", 2),
    "two arrays that move": ("left(b,&b); left(a,&a);", 2),
    "copy": ("twice(a,&b); c = b; twice(b,&b);", 2),
    "value of the CPU": ("twice(a,&b); int m = k*2; add(a,&c,m+1); add(b,&b,m);", 1),
    "value that depends on a loop": ("twice(a,&b); int m = b[1]; add(a,&c,m);", 2),
}
ADD = "gpu void add(Array<int> u, Array<int>& v, int k) { parallel for (int i : range(u.length())) v[i] = u[i] + k; }\n"
# The names of the caller are those of the loops.
NAMES = """gpu void spot(Array<int,2>& v, int row, int column) {
    parallel for (int y, int x : range(v.length(0), v.length(1))) { v[y,x] = (y-row)*(y-row) + 10*(x-column); }
}
gpu void both(Array<int,2> u, Array<int,2> v, Array<int,2>& w) {
    parallel for (int y, int x : range(w.length(0), w.length(1))) { int row = u[y,x]; w[y,x] = row*100 + v[y,x]; }
}
cpu void draw(int x, int y, Array<int,2>& w) {
    Array<int,2> u(3,4); Array<int,2> v(3,4);
    spot(&u,y,x); spot(&v,x,y); both(u,v,&w);
}
cpu void main() { Array<int,2> w(3,4); draw(2,1,&w); for (int i=0; i<12; ++i) print(w[i/4,i%4]); }
"""
# Both calls contain the same variables of the helper.
HELPER = """Array<int> a(65); Array<int> b(65); Array<int> c(65); Array<int> d(65); Array<int> e(65);
gpu int mix(Array<int> x, Array<int> y, int i) { int v = y[i]; return (v*2 + x[i]*v) % 1009; }
gpu void step(Array<int> x, Array<int> y, Array<int>& z) {
    parallel for (int i : range(x.length())) { z[i] = mix(x,y,i); }
}
cpu void main() {
    for (int i=0; i<65; ++i) { a[i] = i+1; b[i] = 2*i+1; e[i] = 3*i+2; }
    step(a,b,&c); step(c,e,&d); print(c[3]); print(d[3]); print(d[64]);
    step(d,e,&d); step(d,a,&d); print(d[3]);
    for (int t=0; t<2; ++t) { step(a,b,&c); step(c,b,&c); }
    print(c[3]);
}
"""


def program(body, local):
    """The body in a function that borrows local arrays, or in main with global arrays."""
    arrays = "Array<int> a(9); Array<int> b(9); Array<int> c(9); Array<int> d(10);"
    fill = "for (int i=0; i<9; ++i) { a[i] = i*i%7; b[i] = i; c[i] = 9-i; } d[9] = 4;"
    after = "show(a); show(b); show(c); show(d);"
    if not local:
        return f"{arrays}\n{LOOPS}{ADD}cpu void main() {{ int k = 1; {fill} k = 3; {body} {after} }}"
    borrowed = "Array<int>& a, Array<int>& b, Array<int>& c, Array<int>& d, int k"
    return (f"{LOOPS}{ADD}cpu void run({borrowed}) {{ {body} }}\n"
            f"cpu void main() {{ {arrays} {fill} run(&a,&b,&c,&d,3); {after} }}")


class JoinedTest(GpuTest):
    def compare(self, source, launches):
        expected, _ = evaluate(source)
        values, stats = self.run_program(source)
        self.assertEqual(values, expected)
        self.assertEqual(stats["dispatches"], launches)
        self.assertEqual(self.run_program(source, fuse=False)[0], expected)
        check("joined", source, "native", {})

    @each(PLACES)
    def test_place(self, _, body, launches):
        for local in (False, True):
            with self.subTest(local=local):
                self.compare(program(body, local), launches)

    def test_names(self):
        self.compare(NAMES, 1)

    def test_helper_variables(self):
        self.compare(HELPER, 4)

    def test_inner_jumps(self):
        """A jump inside an inner loop or to the next iteration does not leave the joined loop."""
        self.compare(LOOPS + """gpu void count(Array<int> u, Array<int>& v) {
    parallel for (int i : range(v.length())) { int s = 0; for (int k=0; k<5; ++k) { if (k == u[i]) break; s += k; } v[i] = s; }
}
gpu void odd(Array<int> u, Array<int>& v) {
    parallel for (int i : range(v.length())) { int s = u[i]; for (int k=0; k<4; ++k) { if (k == 1) continue; s += k; } v[i] = s; }
}
gpu void some(Array<int> u, Array<int>& v) {
    parallel for (int i : range(v.length())) { if (u[i] == 5) continue; v[i] = u[i] + 1; }
}
cpu void main() {
    Array<int> a(9); Array<int> b(9); Array<int> c(9); Array<int> d(9); for (int i=0; i<9; ++i) a[i] = i;
    some(a,&d); count(a,&b); odd(b,&c); some(c,&d); show(b); show(c); show(d);
}""", 1)

    def test_lengths_at_run_time(self):
        """The same call joins its loops only when the lengths are equal."""
        for n, launches in ((9, 1), (12, 2)):
            with self.subTest(n=n):
                self.compare(LOOPS + f"""cpu void run(Array<int>& a, Array<int>& b) {{ twice(a,&a); left(b,&b); }}
cpu void main() {{
    Array<int> a(9); Array<int> b({n}); Array<int> c(5);
    run(&a,&b); run(&c,&a); show(a); show(b); show(c);
}}""", launches + 2)

    def test_shapes(self):
        """The same number of elements is not enough."""
        self.compare(LOOPS + """cpu void run(Array<int,2>& p, Array<int,2>& q) { rows(&p,1); rows(&q,2); }
cpu void main() {
    Array<int,2> p(3,4); Array<int,2> q(4,3); Array<int,2> r(3,4);
    run(&p,&q); run(&p,&r);
    show(flatten(p)); show(flatten(q)); show(flatten(r));
}""", 2 + 1)

    def test_map_shapes(self):
        """A map reports different shapes, even if the numbers of elements are equal."""
        start = """gpu int inc(int x) { return x + 1; }
Array<int,2> m(3,4); Array<int,2> out(3,4);
gpu void up(Array<int,2> a, Array<int,2>& b) { b = map(a,inc); }
gpu void go(Array<int,2> a) { m = map(a,inc); out = map(m,inc); }
cpu void main() { Array<int,2> a(SHAPE); """
        for body, launches in (("up(a,&m); up(m,&out); print(out[0,3]); }", 1), ("go(a); print(out[0,3]); }", 2)):
            with self.subTest(body=body):
                self.compare(start.replace("SHAPE", "3,4") + body, launches)
                with self.assertRaises(subprocess.CalledProcessError) as failed:
                    self.run_program(start.replace("SHAPE", "4,3") + body)
                self.assertIn("E0202  map requires equal array shapes ([4, 3] vs [3, 4])", failed.exception.output)

    def test_prefix(self):
        """A loop over the first elements stays a launch of its own. The GPU may have computed n, so nothing waits."""
        self.compare(LOOPS + """
gpu void first(Array<int>& v, int n) { parallel for (int i : range(n)) { v[i] = i + 5; } }
cpu void run(Array<int>& a, Array<int>& b, int n) { twice(a,&b); first(&b,n); first(&a,n); }
cpu void main() { Array<int> a(9); Array<int> b(9); run(&a,&b,4); run(&b,&a,9); show(a); show(b); }""", 3 + 3)

    @each({"first": ("next(a,&c); twice(a,&b);",), "last": ("twice(a,&b); next(a,&c);",),
           "both": ("next(a,&c); next(b,&b);",)})
    def test_error(self, _, body):
        """The error names the call that it comes from, and what ran before it is visible."""
        source = program("print(41); " + body + " print(42);", True)
        reports = set()
        for target in ("vulkan", "native"):
            for fuse in (True, False):
                with tempfile.TemporaryDirectory() as tmp, self.assertRaises(subprocess.CalledProcessError) as error:
                    tools.render(source, Path(tmp), self.device if target == "vulkan" else "", target=target, fuse=fuse)
                output = error.exception.stdout
                self.assertIn("\n41\n", "\n" + output)
                self.assertNotIn("\n42\n", output)
                reports.add(re.sub("GPU array", "Array", output[output.index("VG E"):]).strip())
        self.assertEqual(len(reports), 1, reports)
        self.assertRegex(reports.pop(), r"E0201.*index 9, length 9[^$]*in next\(\)[^$]*in run\(\)[^$]*in main\(\)")

    def test_division(self):
        """A division between two launches runs after the first one, which reports an error here."""
        source = LOOPS + """gpu void add(Array<int>& v, int k) { parallel for (int i : range(v.length())) { v[i] += k; } }
cpu void main() {
    Array<int> a(9); Array<int> b(9); int zero = a[1];
    next(a,&b); int k = 7/zero; add(&b,k); print(b[0]);
}"""
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(subprocess.CalledProcessError) as error:
            tools.render(source, Path(tmp), "", target="native")
        self.assertIn("E0201", error.exception.stdout)

    def test_limits(self):
        """One launch gets neither more loops nor more arrays than the limits."""
        names = [f"a{i}" for i in range(20)]
        arrays = " ".join(f"Array<int> {a}(9);" for a in names)
        calls = " ".join(f"left(a0,&{a});" for a in names[1:])
        self.compare(LOOPS + f"cpu void main() {{ {arrays} {calls} show(a19); }}", 2)
        self.compare(LOOPS + f"cpu void main() {{ Array<int> a(9); {'flip(&a); '*40} show(a); }}", 3)

    def test_entry(self):
        """Two loops of one function over the same shape."""
        self.compare(LOOPS + """Array<int,2> p(3,4); Array<int,2> q(3,4);
gpu void run() {
    parallel for (int y, int x : range(3,4)) { p[y,x] = y*5 + x; }
    parallel for (int i, int j : range(3,4)) { q[i,j] = p[i,j]*2 + (i > 0 ? q[i-1,j] : 1); }
}
cpu void main() { run(); show(flatten(p)); show(flatten(q)); }""", 1)


class RandomCallsTest(unittest.TestCase):
    @each([str(seed) for seed in range(16)])
    def test_seed(self, seed):
        source = generate_calls(int(seed))
        for target, options in (("native", {}), ("native", {"fuse": False}), ("vulkan", {})):
            check("calls" + seed, source, target, options)


if __name__ == "__main__":
    unittest.main()
