"""Loops of GPU functions that follow each other share a launch, if no iteration needs what another one writes."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
    # Fixed globals let twice reuse its first result. All three read-modify-writes of c are necessary.
    "early exit": ("for (int t=0; t<5; ++t) { twice(a,&b); if (t == k) break; left(a,&c); }", 7, 4),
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
# The loop NEXT comes first.
WRITTEN = """Array<int> w(4); Array<int> b(4); Array<int> c(4);
gpu void go() {
    NEXT
    parallel for (int i : range(w[0])) { if (i < w.length()) w[i] = 1; }
    parallel for (int i : range(w[0])) { if (i < b.length()) b[i] = 5; }
}
cpu void main() { w[0] = 4; go(); print(w[0]); print(b[0]); print(b[2]); }"""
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
# The program, its number of launches and what it prints. A function that computes a range from an array launches a
# shader for this first.
RANGES = {
    "written": (WRITTEN.replace("NEXT", ""), 2 + 2, [1, 5, 0]),
    "written by the second of three": (WRITTEN.replace("NEXT", "parallel for (int i : range(w[0])) if (i < 4) c[i] = i;"),
                                       2 + 2, [1, 5, 0]),
    "written by another call": ("""Array<int> w(4); Array<int> b(4);
gpu void one(Array<int>& v) { parallel for (int i : range(v[0])) { if (i < v.length()) v[i] = 1; } }
gpu void two(Array<int> v, Array<int>& u) { parallel for (int i : range(v[0])) { if (i < u.length()) u[i] = 5; } }
cpu void main() { w[0] = 4; one(&w); two(w,&b); print(w[0]); print(b[0]); print(b[2]); }""", 2 + 2, [1, 5, 0]),
    "not written": ("""Array<int> w(4); Array<int> b(4); Array<int> c(4);
gpu void go() {
    parallel for (int i : range(w[0])) { if (i < 4) c[i] = i; }
    parallel for (int i : range(w[0])) { if (i < 4) b[i] = c[i] + 5; }
}
cpu void main() { w[0] = 3; go(); print(w[0]); print(b[2]); print(b[3]); }""", 1 + 1, [3, 7, 0]),
}
# A statement between two calls, and the number of launches. The first call must not see its effect.
BETWEEN = {
    "length of a string": ("int k = s.length();", 1),
    "function without a check": ("int k = max(2, abs(-3));", 1),
    "time of the frame": ("int k = seconds() < 0.0 ? 0 : 1;", 1),
    "next frame": ("int k = nextFrame() ? 1 : 1;", 2),
}
CUBE = """Images<vec4> m(5,4,4); Array<int> a(4); Array<int> b(4); Array<float> c(4);
gpu float look(int i) { return cube(m, vec3(1.0,float(i),0.0)).x; }
gpu void f() { parallel for (int i : range(4)) b[i] = FIRST; }
gpu void g() { parallel for (int i : range(4)) c[i] = look(i); }
cpu void main() {
    f();
    g();
    print(b[2]); print(c[0]);
}"""
# Both ranges fail.
FAILING = """const int n = -1;
Array<int> a(2000); Array<int,3> b(2,2,2); Array<int,3> c(2,2,2);
gpu void f() { parallel for (int x, int y, int z : range(RANGE)) if (x<2 && y<2 && z<2) b[x,y,z] = 1; }
gpu void g() { parallel for (int x, int y, int z : range(RANGE)) if (x<2 && y<2 && z<2) c[x,y,z] = a[b[x,y,z]+1]; }
cpu void main() {
    f();
    g();
    print(b[1,1,1]); print(c[1,1,1]);
}"""
HELPERS = """Array<int> a(4); Array<int> b(4); Array<int> c(4);
gpu int right(int i) { if (i < 0) return 0; return a[i+1]; }
gpu int left(int i) { if (i > 10) return 0; return a[i-1]; }
gpu void f() { parallel for (int i : range(4)) b[i] = FIRST; }
gpu void g() { parallel for (int i : range(4)) c[i] = SECOND; }
cpu void main() {
    f();
    g();
    print(b[0]); print(c[0]);
}"""
DIRECT = """Array<int> a(4); Array<int> src(5); Array<int> c(4);
gpu void f() { parallel for (int i : range(4)) a[i] = i+20; }
gpu void g(int n, int k, Array<int>& b) { parallel for (int i : range(n)) { BODY } }
cpu void run(Array<int> x, Array<int>& b, int k) {
    f();
    g(COUNT,k,&b);
    print(a[2]); print(b[1]);
}
cpu void main() { Array<int> x(3); Array<int> b(SIZE); print(41); run(x,&b,OFFSET); }"""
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
    def test_place(self, _, body, launches, global_launches=None):
        for local in (False, True):
            with self.subTest(local=local):
                self.compare(program(body, local), launches if local or global_launches is None else global_launches)

    def test_names(self):
        self.compare(NAMES, 1)

    def test_helper_variables(self):
        # The fused loop overwrites all of c, and a and b are unchanged on its second iteration.
        self.compare(HELPER, 3)
        with patch.dict(os.environ, VG_REUSE="off"):
            values, stats = self.run_program(HELPER)
            self.assertEqual(values, evaluate(HELPER)[0])
            self.assertEqual(stats["dispatches"], 4)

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
        values, error = self.report(program("print(41); " + body + " print(42);", True))
        self.assertEqual(values, (41,))
        self.assertRegex(error, r"E0201.*index 9, length 9[^$]*in next\(\)[^$]*in run\(\)[^$]*in main\(\)")

    @each({"both": ("right(i)", "left(i)", "E0201  Array index out of bounds (index 4, length 4)", ":2:", ":7:5"),
           "second": ("i", "left(i)", "E0201  Array index out of bounds (index -1, length 4)", ":3:", ":8:5"),
           "first": ("right(i)", "i", "E0201  Array index out of bounds (index 4, length 4)", ":2:", ":7:5")})
    def test_error_in_a_helper(self, _, first, second, message, access, call):
        """A helper that stays a function has checks of its own. The first loop that fails reports its call."""
        _, error = self.report(HELPERS.replace("FIRST", first).replace("SECOND", second))
        for part in (message, access, "called from ", call + " in main()"):
            self.assertIn(part, error)

    @each({"both": ("a[b[i]+5]", "E0201  Array index out of bounds (index 5, length 4)", ":6:5"),
           "second": ("i", "E0202  cube expects six square images, got [5, 4, 4]", ":7:5")})
    def test_error_of_a_cube(self, _, first, message, call):
        _, error = self.report(CUBE.replace("FIRST", first), ["vulkan"])
        self.assertIn(message, error)
        self.assertIn(call + " in main()", error)

    def test_error_of_a_depth_image(self):
        _, error = self.report("""Depth z(1.0); Array<int> b(4); Array<float> c(4);
gpu float look() { return sample(z, vec2(0.5,0.5)); }
gpu void f() { parallel for (int i : range(4)) b[i] = i; }
gpu void g() { parallel for (int i : range(4)) c[i] = look(); }
cpu void main() {
    f();
    g();
    print(b[2]); print(c[1]);
}""", ["vulkan"])
        self.assertIn("E0102  Cannot read z, which has four samples per pixel", error)
        self.assertIn(":7:5 in main()", error)

    @each({"sum": ("a.length()+1",), "product": ("2*n",), "axis": ("m.length(0)",)})
    def test_error_of_a_short_array(self, _, count):
        _, error = self.report(f"""const int n = 4;
Array<int> a(7); Array<int,2> m(8,2); Array<int> b(8); Array<int> c(5);
gpu void f() {{ parallel for (int i : range({count})) b[i] = i; }}
gpu void g() {{ parallel for (int i : range({count})) c[i] = i; }}
cpu void main() {{ f(); g(); print(b[1]); print(c[2]); print(a[0]); print(m[0,0]); }}""")
        self.assertRegex(error, r"E0202  GPU range exceeds array length \(count 8, length 5\)[^$]* in g\(\)")

    @each({"output": ("src.length()-1", "b[i] = src[i+k];", 0),
           "before a bad subscript": ("src.length()-1", "b[i] = src[i+k];", 5),
           "runtime length": ("x.length()+1", "b[i] = src[i+k];", 5),
           "unused result": ("x.length()+1", "c[i] = b[i]; a[i] = src[i+k];", 0)})
    def test_dispatch_before_subscripts(self, _, count, body, offset):
        """The second launch checks the direct access first, even if the body has checks of its own."""
        source = DIRECT.replace("COUNT", count).replace("BODY", body).replace("SIZE", "2").replace("OFFSET", str(offset))
        values, error = self.report(source)
        self.assertEqual(values, (41,))
        self.assertIn("E0202  GPU range exceeds array length (count 4, length 2)", error)
        self.assertIn(":6:5 in run()", error)

    @each({"full": ("b[i] = src[i+k];", 4), "conditional": ("if (i < 2) b[i] = src[i+k];", 2)})
    def test_direct_access(self, _, body, size):
        """A host length guard can allow fusion. A conditional access needs no such guard."""
        source = DIRECT.replace("COUNT", "x.length()+1").replace("BODY", body).replace("SIZE", str(size))
        self.compare(source.replace("OFFSET", "0"), 1)

    @each({"negative": ("n,2,2", "Negative range length (shape [-1, 2, 2])"),
           "too large": ("a.length(),a.length(),a.length()", "Element count exceeds")})
    def test_error_of_a_range(self, _, sides, message):
        _, error = self.report(FAILING.replace("RANGE", sides))
        self.assertIn(message, error)
        self.assertIn(":6:5 in main()", error)

    def test_error_of_an_argument(self):
        """The CPU computes an argument after the earlier calls, if this can fail."""
        for place in ("int k = s[2]; go(&a,n,k);", "go(&a,n,s[2]);"):
            _, error = self.report('''gpu void go(Array<int>& a, int n, int k) { parallel for (int i : range(n)) if (i < a.length()) a[i] += k; }
cpu void main() { Array<int> a(3); string s = "a"; int n = -1; go(&a,n,0); PLACE print(a[0]); }'''.replace("PLACE", place))
            self.assertIn("E0202", error)

    @each(BETWEEN)
    def test_between(self, _, statement, launches):
        source = LOOPS + f'''{ADD}cpu void main() {{
    Array<int> a(9); Array<int> b(9); string s = "abc"; twice(a,&b); {statement} add(b,&a,k); print(a[1]);
}}'''
        values, stats = self.run_program(source)
        self.assertEqual(stats["dispatches"], launches)
        self.assertEqual(self.run_program(source, fuse=False)[0], values)

    @each(RANGES)
    def test_range(self, _, source, launches, expected):
        self.assertEqual(evaluate(source)[0], expected)
        self.compare(source, launches)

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
