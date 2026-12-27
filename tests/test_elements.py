"""A loop stores an array only if something reads its contents, and an array gets memory when something uses it."""
import unittest
from subprocess import CalledProcessError

from .cases import each
from .differential import check
from .gpu import GpuTest
from .programs import parse
from .reference import evaluate

LOOPS = """gpu void first(Array<int> a, Array<int>& s, int t) {
    parallel for (int i : range(s.length())) { s[i] = a[i]*2 + t; }
}
gpu void second(Array<int> s, Array<int>& b) {
    parallel for (int i : range(b.length())) { b[i] = s[i] + 1; }
}
gpu void half(Array<int> a, Array<int>& s) {
    parallel for (int i : range(s.length())) { if (i%2 == 0) { s[i] = a[i]; } }
}
gpu void prefix(Array<int> a, Array<int>& s) { parallel for (int i : range(4)) { s[i] = a[i]; } }
gpu void more(Array<int>& s, Array<int>& b) {
    parallel for (int i : range(s.length())) { s[i] += 3; b[i] = s[i]*2; s[i] = b[i] - s[i]*3; }
}
cpu void show(Array<int> a) { for (int i=0; i<a.length(); ++i) print(a[i]); }
cpu int both(Array<int> a, Array<int>& s, Array<int>& b, int t) { first(a,&s,t); second(s,&b); return t; }
cpu int add(int x, int y, int z) { return x*100 + y*10 + z; }
cpu int at(Array<int> x, int i) { return x[i]; }
gpu void grow(Array<int>& b, int k) { parallel for (int i : range(b.length())) { b[i] = b[i]*k; } }
"""
# The statements of a function that borrows a, b and s with 9 elements each, whether the caller then reads s, and
# whether the joined loops store s.
PLACES = {
    "unread": ("first(a,&s,k); second(s,&b);", False, False),
    "read by the caller": ("first(a,&s,k); second(s,&b);", True, True),
    "read at once": ("first(a,&s,k); second(s,&b); print(s[3]);", False, True),
    "loop": ("for (int t=0; t<4; ++t) { first(a,&s,t); second(s,&b); }", False, False),
    "loop, then read": ("for (int t=0; t<4; ++t) { first(a,&s,t); second(s,&b); } print(s[3]);", False, True),
    "round that runs never": ("for (int t=0; t<k-3; ++t) { first(a,&s,t); second(s,&b); } print(s[3]);", False, True),
    "read before the next round": ("for (int t=0; t<4; ++t) { print(s[t]); first(a,&s,t); second(s,&b); }", False, True),
    "branch": ("first(a,&s,k); second(s,&b); if (k > 5) print(s[1]);", False, True),
    "early exit": ("for (int t=0; t<4; ++t) { first(a,&s,t); second(s,&b); if (t == k-1) { print(s[2]); break; } }",
                   False, True),
    "next round": ("for (int t=0; t<4; ++t) { if (t == 2) { print(s[t]); continue; } first(a,&s,t); second(s,&b); }",
                   False, True),
    "copy": ("first(a,&s,k); second(s,&b); Array<int> old = s; first(b,&s,1); print(old[5]);", False, True),
    "copy of another value": ("Array<int> old = s; first(a,&s,k); second(s,&b); print(old[5]);", False, False),
    "replaced before the read": ("first(a,&s,k); second(s,&b); first(b,&s,1); print(s[4]);", False, True),
    "replaced in part": ("first(a,&s,k); second(s,&b); print(b[1]); prefix(b,&s); print(s[7]);", False, True),
    "replaced by some": ("first(a,&s,k); second(s,&b); print(b[1]); half(b,&s); print(s[7]);", False, True),
    "replaced by all": ("first(a,&s,k); second(s,&b); print(b[1]); s = a; print(s[7]);", False, False),
    "length": ("first(a,&s,k); second(s,&b); print(s.length());", False, False),
    "after a call in a condition": ("if (both(a,&s,&b,k) == 3 && s[2] > 5) print(1);", False, True),
    "after a call in an argument": ("print(add(both(a,&s,&b,k), s[1], b[0]));", False, True),
    "after a call in a loop condition": ("int n = 0; while (both(a,&s,&b,n) < 3) { print(s[n]); ++n; }", False, True),
    "by a call in a loop condition": ("int n = 0; while (s[1] + both(a,&s,&b,n) < 60) ++n; print(n);", False, True),
    "for an argument of the call": ("both(a,&s,&b,at(s,1));", False, False),
    "before the call": ("print(at(s,1) + both(a,&s,&b,k));", False, False),
    "after an equal loop": ("first(a,&s,k); second(s,&b); for (int t=0; t<4; ++t) { grow(&b,t); } s = a; "
                            "for (int t=0; t<4; ++t) { grow(&b,t); } print(s[3]);", False, False),
    "before a call in an argument": ("print(b[1]); print(both(a,&s,&b,k));", False, False),
    "old value": ("more(&s,&b); second(s,&a);", False, False),
    "old value, then read": ("more(&s,&b); second(s,&a);", True, True),
    "old value in a loop": ("for (int t=0; t<4; ++t) { more(&s,&b); second(s,&a); }", False, True),
}
# What reads the array after the call in main. The second function of a module is another export.
MODULE = LOOPS + """Array<int> a(9); Array<int> b(9); Array<int> s(9);
gpu void one() { parallel for (int i : range(9)) { s[i] = a[i]*2; } }
gpu void two() { parallel for (int i : range(9)) { b[i] = s[i] + 1; } }
cpu void step() { one(); two(); }
cpu int peek(int i) { return s[i]; }
"""


def program(body, read):
    after = "show(s);" if read else ""
    return f"""{LOOPS}cpu void run(Array<int>& a, Array<int>& b, Array<int>& s, int k) {{ {body} }}
cpu void main() {{
    Array<int> a(9); Array<int> b(9); Array<int> s(9);
    for (int i=0; i<9; ++i) {{ a[i] = i*i%7; b[i] = i; s[i] = 50+i; }}
    run(&a,&b,&s,3); show(a); show(b); {after}
}}"""


def stored(source, array, names="fused_", **options):
    """Whether a joined loop, or one of another function, stores this array."""
    loops = [batch for batch in parse(source, **options).plan if batch.function.startswith(names)]
    assert loops
    return any(name == array and "write" in mode for batch in loops for name, _, mode in batch.arrays)


class ElementsTest(GpuTest):
    def compare(self, source, **expected):
        values, _ = evaluate(source)
        result, stats = self.run_program(source)
        self.assertEqual(result, values)
        self.assertEqual({name: stats[name] for name in expected}, expected)
        self.assertEqual(self.run_program(source, fuse=False)[0], values)
        check("elements", source, "native", {})

    @each(PLACES)
    def test_place(self, _, body, read, kept):
        source = program(body, read)
        self.assertEqual(stored(source, "s"), kept)
        self.compare(source)

    @each({"call": ("print(get().data.length());", [22, 4]), "side of a call": ("print(get().table.length(1));", [22, 5]),
           "layer": ("print(m[s[1]-20].length());", [9]), "side of a layer": ("print(m[s[1]-20].length(1));", [3]),
           "field": ("print(shared.data.length());", [4])})
    def test_length_of(self, name, body, expected):
        """A length needs no contents, but the CPU reads what selects the array."""
        source = f"""struct State {{ Array<int> data; Array<int,2> table; }};
Array<int> s(4); Array<int> b(4); Array<int,2> t(4,5); Images<float> m(2,3,3);
gpu void f() {{ parallel for (int i : range(4)) {{ s[i] = 20 + i; b[i] = i; }} }}
cpu State get() {{ print(s[2]); return State{{b,t}}; }}
cpu void main() {{ State shared = State{{b,t}}; f(); print(b[1]); {body} }}"""
        self.assertEqual(self.run_program(source)[0], [1] + expected)
        self.assertEqual(self.run_program(source, fuse=False)[0], [1] + expected)
        self.assertEqual(stored(source, "s", names="f"), name != "field")

    @each({"length": ("length()",), "side": ("length(1)",)})
    def test_missing_layer(self, _, size):
        for code in ("parallel for (int i : range(3)) { a[i] = 3; b[i] = 4; }", "a = map(x,three); b = map(a,three);"):
            values, error = self.report(f"""Array<int> x(3); Array<int> a(3); Array<int> b(3); Images<float> m(2,3,3);
gpu int three(int x) {{ return 3; }}
gpu void f() {{ {code} }}
cpu void main() {{ print(1); f(); print(m[a[0]].{size}); print(b[0]); }}""", ["vulkan"])
            self.assertEqual(values, (1,))
            self.assertIn("E0201  Array index out of bounds (index 3, length 2)", error)

    @each({"in the loop": ("cube(m, vec3(1.0,float(i),0.0)).x",), "in a helper": ("look(m,i)",)})
    def test_missing_side(self, _, value):
        """The launch checks the images of `cube`, even if nobody reads the result."""
        values, error = self.report(f"""Array<float> s(4); Array<int> b(4);
gpu float look(Images<vec4> m, int i) {{ return cube(m, vec3(1.0,float(i),0.0)).x; }}
gpu void f(Images<vec4> m) {{ parallel for (int i : range(4)) {{ s[i] = {value}; b[i] = i; }} }}
cpu void go(int n) {{ Images<vec4> m(n,4,4); f(m); print(b[2]); }}
cpu void main() {{ go(6); go(5); }}""", ["vulkan"])
        self.assertEqual(values, (2,))
        self.assertIn("E0202  cube expects six square images, got [5, 4, 4]", error)

    @each({"global": ("look()",), "argument": ("sample(m, vec2(0.5,0.5))",)})
    def test_four_samples(self, _, value):
        """The launch refuses a depth image with four samples per pixel, even if nobody reads the result."""
        values, error = self.report(f"""Depth z(1.0); Array<float> s(4); Array<int> b(4);
gpu float look() {{ return sample(z, vec2(0.5,0.5)); }}
gpu void f(Depth m) {{ parallel for (int i : range(4)) {{ s[i] = {value}; b[i] = i; }} }}
cpu void main() {{ print(7); f(z); print(b[2]); }}""", ["vulkan"])
        self.assertEqual(values, (7,))
        self.assertIn("E0102  Cannot read z, which has four samples per pixel", error)

    @each({"element": ("x[i]",), "sum": ("x[i] + 2*x[i]",), "helper": ("twice(x,i)",), "branch": ("i < 3 ? x[i] : 0",)})
    def test_short_input(self, _, value):
        """The launch compares the length of an input, even if nobody reads the result."""
        source = f"""gpu int twice(Array<int> x, int i) {{ return 2*x[i]; }}
gpu void f(Array<int> x, Array<int>& s, Array<int>& b) {{
    parallel for (int i : range(s.length())) {{ s[i] = {value}; b[i] = i; }}
}}
cpu void run(int n) {{ Array<int> x(n); Array<int> s(4); Array<int> b(4); f(x,&s,&b); print(b[3]); }}
cpu void main() {{ run(4); run(2); }}"""
        values, error = self.report(source)
        self.assertEqual(values, (3,))
        self.assertRegex(error, "E0202  GPU range exceeds" if value.startswith("x") else "E0201")

    def test_exports(self):
        """Another export that runs later can read a global array."""
        for names, kept in ((("step",), False), (("step", "peek"), True)):
            with self.subTest(names=names):
                self.assertEqual(stored(MODULE, "s", exports=names), kept)
        self.assertFalse(stored(MODULE + "cpu void main() { step(); print(b[1]); }", "s"))
        self.assertTrue(stored(MODULE + "cpu void main() { step(); print(b[1]); print(peek(2)); }", "s"))

    def test_layer(self):
        """The result of a call that borrows a layer belongs to the whole image."""
        source = """Images<float> m(2,3,3); Array<float> seen(4);
gpu void fill(Image<float>& a, float v) {
    parallel for (int y, int x : range(a.length(0),a.length(1))) { a[y,x] = v; a[y,x] = a[y,x] + float(x); }
}
gpu void see() { parallel for (int i : range(4)) { seen[i] = m[i/2][i%2,2]; } }
cpu void main() { fill(&m[0],1.0); fill(&m[1],5.0); see(); for (int i=0; i<4; ++i) print(int(seen[i])); }"""
        self.assertEqual(self.run_program(source)[0], [3, 3, 7, 7])

    def test_image_formats(self):
        """An image rounds what it stores, so the next load of the element gets the rounded value."""
        source = """Image<floatFORMAT> m(2,2); Array<int> r(4);
gpu void f(Image<float>& m) {
    parallel for (int y, int x : range(m.length(0),m.length(1))) { m[y,x] = FIRST; m[y,x] = m[y,x] - SECOND; }
}
gpu void see() { parallel for (int i : range(4)) { r[i] = int(m[i/2,i%2]*200.0); } }
cpu void main() { f(&m); see(); print(r[3]); }"""
        for form, first, second, result in ((",unorm8", "5.0", "0.2", 160), ("", "4097.0", "4096.0", 0)):
            with self.subTest(form=form):
                text = source.replace("FORMAT", form).replace("FIRST", first).replace("SECOND", second)
                self.assertEqual(self.run_program(text)[0], [result])
        unread = """gpu void f(Image<vec4>& s, Array<int>& r) {
    parallel for (int y, int x : range(s.length(0),s.length(1))) { s[y,x] = vec4(1.0); r[y*2+x] = x; }
}
cpu void main() { Image<vec4,srgb8> s(2,2); Array<int> r(4); f(&s,&r); print(r[1]); }"""
        with self.assertRaises(CalledProcessError) as failed:
            self.run_program(unread)
        self.assertIn("E0102", failed.exception.output)

    def test_nested_loops(self):
        """The time to compile does not double with every level."""
        body = "first(a,&s,k);"
        for i in range(24):
            body = f"for (int t{i}=0; t{i}<1; ++t{i}) {{ first(a,&s,{i}); {body} second(s,&b); if (t{i} > 3) break; }}"
        self.compare(program(body, False))

    def test_fields(self):
        """A store of one field keeps the others, so the array is needed."""
        source = """struct P { int u; int v; };
Array<P> p(5); Array<int> b(5);
gpu void set(Array<P>& p, int k) { parallel for (int i : range(p.length())) { p[i].u = i*k; } }
gpu void sum(Array<P> p, Array<int>& b) { parallel for (int i : range(b.length())) { b[i] = p[i].u + p[i].v; } }
cpu void main() {
    for (int i=0; i<5; ++i) { p[i].v = 10*i; }
    for (int t=1; t<4; ++t) { set(&p,t); sum(p,&b); print(b[3]); }
}"""
        self.assertTrue(stored(source, "p"))
        self.compare(source)

    def test_maps(self):
        """The program still compares the lengths of an array that only the fused steps use."""
        source = """Array<int> m(12); Array<int> out(12);
gpu int twice(int x) { return 2*x + 1; }
gpu void go(Array<int> a) { m = map(a,twice); out = map(m,twice); }
cpu void main() { Array<int> a(12); a[1] = 1; go(a); print(out[1]); print(m.length()); }"""
        flat = """Array<int,2> a(3,4); Array<int,2> m(3,4); Array<int,2> out(3,4);
gpu int twice(int x) { return 2*x + 1; }
gpu void go() { m = map(a,twice); out = map(m,twice); }
cpu void main() { a[0,1] = 1; go(); print(out[0,1]); print(m.length(1)); }"""
        for text in (source, flat):
            with self.subTest(text=text):
                self.compare(text, dispatches=1, peak_pool_bytes=2 * 12*4)
        longer = source.replace("a(12)", "a(13)")
        self.assertEqual(evaluate(longer)[1], "E0202")
        check("elements", longer, "vulkan", {})

    def test_shapes(self):
        """The original calls run if the shapes differ. They store and read the array."""
        self.compare("""gpu void first(Array<int,2>& s, int t) {
    parallel for (int y, int x : range(s.length(0),s.length(1))) { s[y,x] = y*10 + x + t; }
}
gpu void second(Array<int,2> s, Array<int,2>& b) {
    parallel for (int y, int x : range(b.length(0),b.length(1))) { b[y,x] = y < s.length(0) && x < s.length(1) ? s[y,x] : -1; }
}
cpu void run(Array<int,2>& s, Array<int,2>& b) { first(&s,3); second(s,&b); }
cpu void main() {
    Array<int,2> s(3,4); Array<int,2> b(3,4); Array<int,2> c(4,3);
    run(&s,&b); run(&s,&c); for (int i=0; i<12; ++i) { print(b[i/4,i%4]); print(c[i/3,i%3]); }
}""", dispatches=1 + 2)

    def test_memory(self):
        """Without a reader the array needs no memory. Its length does not depend on that."""
        n = 1 << 18
        source = f"""{LOOPS}cpu void main() {{
    Array<int> a({n}); Array<int> b({n}); Array<int> s({n}); a[5] = 7;
    for (int t=0; t<4; ++t) {{ first(a,&s,t); second(s,&b); }}
    print(b[5]); print(s.length()); READ
}}"""
        for read, arrays, result in (("", 2, []), ("print(s[5]);", 3, [17])):
            with self.subTest(read=read):
                values, stats = self.run_program(source.replace("READ", read))
                self.assertEqual(values, [18, n] + result)
                self.assertEqual(stats["dispatches"], 4)
                self.assertEqual(stats["peak_pool_bytes"] // (4*n), arrays)


if __name__ == "__main__":
    unittest.main()
