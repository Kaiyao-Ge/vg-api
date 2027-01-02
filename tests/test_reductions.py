"""Pointwise producers, reduction boundaries and scalar effects."""
import re
import subprocess
import unittest

from . import tools
from .differential import mismatch, observe
from .gpu import APPLICATIONS, GpuTest
from .programs import kernels, parse, products
from .reference import evaluate
from .shaders import GROUP_SIZE, opcodes


BOUNDARIES = (1, GROUP_SIZE - 1, GROUP_SIZE, GROUP_SIZE + 1)


class ReductionTest(unittest.TestCase):
    source = tools.example("reduce.vg").read_text(encoding="utf-8")

    def check_minimum(self, source, expected):
        self.assertEqual(mismatch((expected, None), evaluate(source)), "")
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(mismatch((expected, None), observe(source, target, {})), "")

    def test_minimum(self):
        source = """gpu int positive(int x) { return x == 0 ? 2147483647 : x; }
gpu int first(Array<int> x) { return min(map(x, positive)); }
gpu int low(Array<int> a) { return min(a); }
gpu float least(Array<float> a) { return min(a); }
gpu float twice(float x) { return 2*x; }
gpu float grid(Array<float,2> a) { return min(map(a, twice)); }
gpu int gridInt(Array<int,2> a) { return min(a); }
gpu float volume(Array<float,3> a) { return min(a); }
cpu void main() {
    Array<int> c = {0,0,3,3,7,12}; print(first(c));
    Array<int> edge = {2147483647,-2147483647-1,5}; print(low(edge));
    Array<int> top = {2147483647,2147483647}; print(low(top));
    Array<float> f = {2.5,-0.0,0.0,1e30,-1e30}; print(least(f));
    Array<float,2> a(2,3); a[1,2] = -3.5; print(grid(a));
    Array<int,2> b(2,3); b[1,0] = -9; print(gridInt(b));
    Array<float,3> v(2,129,129); v[0,128,128] = -7.5; print(volume(v));
}"""
        self.check_minimum(source, [3, -2147483648, 2147483647, -1e30, -7, -9, -7.5])

    def test_minimum_overload(self):
        self.check_minimum("""gpu int min(Array<int> a) { return sum(a); }
cpu void main() {
    Array<int> a = {3,9,4}; print(min(a)); print(min(4,3));
    vec2 v = min(vec2(3,1),vec2(2,4)); print(v.x); print(v.y);
}""", [16,3,2,1])

    def test_minimum_errors(self):
        for source in (
            "gpu int f() { return OP(2); } cpu void main() { print(f()); }",
            "cpu void main() { Array<int> a(2); print(OP(a)); }",
            "gpu float f(Array<vec2> a) { return OP(a); } cpu void main() { Array<vec2> a(2); print(f(a)); }",
            "gpu bool keep(int i) { return i>0; } gpu int f(Array<int> a) { return OP(filter(a,keep)); } "
            "cpu void main() { Array<int> a(2); print(f(a)); }",
        ):
            messages = []
            for op in ("max", "min"):
                with self.assertRaises(ValueError) as error:
                    parse(source.replace("OP", op))
                # The two scalar overloads are declared on different lines of math.vg.
                messages.append(re.sub(r"math\.vg:\d+", "math.vg", str(error.exception).replace(op, "OP")))
            self.assertEqual(*messages)
        self.assertIn("E0202", messages[1])
        self.assertIn("OP requires fixed-length arrays", messages[1])

    def test_positive_minima(self):
        for kind in ("int", "float"):
            source = """gpu T low(Array<T> a) { return min(a); }
cpu void sample(int size, int at) {
    Array<T> a(size);
    for (int i = 0; i < size; ++i) a[i] = T(7);
    a[at] = T(3);
    print(low(a));
}
cpu void main() { CALLS }"""
            calls = [f"sample({n},{i});" for n in BOUNDARIES for i in sorted({0, n//2, n-1})]
            with self.subTest(kind=kind):
                self.check_minimum(source.replace("T", kind).replace("CALLS", " ".join(calls)), [3]*len(calls))

    def test_map_reduce(self):
        program = parse(self.source)
        self.assertNotIn("terms", program.arrays)
        self.assertEqual(len(program.plan), 6)
        self.assertEqual(len(parse(self.source, fuse=False).plan), 7)
        first, second, _, _, dot, _ = program.functions["stats"].body
        self.assertEqual((first.op, first.name, dot.name), ("reduce", "sum", "sum"))
        product = dot.body[-1].args[-1]
        self.assertEqual((product.op, [a.op for a in product.args]), ("*", ["load", "load"]))
        partial = first.body[-1].args[0].name
        self.assertEqual(program.effects(first), {"a": "read", "b": "read", partial: "write"})
        self.assertEqual(program.effects(second), {partial: "read", "total": "write"})
        made = products(self.source)
        self.assertEqual(set(made.shaders), {"0.comp", "1.comp", "2.comp", "4.comp", "5.comp"})
        self.assertNotIn("g.terms", made.host)
        self.assertIn("ControlBarrier", opcodes(made.shaders["0.comp"]))
        # Both max passes use the same code with different buffers and dispatch sizes.
        self.assertEqual(kernels(made.plan), [("stats", i) for i in (0, 1, 2, 2, 4, 5)])

    def test_single_group_and_observed_map(self):
        small = self.source.replace("4099", "17").replace("4098", "16")
        program = parse(small)
        self.assertEqual(len(program.plan), 3)
        self.assertEqual(program.effects(program.functions["stats"].body[0]),
                         {"a": "read", "b": "read", "total": "write"})
        observed = parse(small.replace("print(total);", "print(terms[16]); print(total);"))
        self.assertIn("terms", observed.arrays)
        self.assertEqual(observed.effects(observed.functions["stats"].body[0])["terms"], "write")

    def test_reduction_errors(self):
        for before, after, message in [
            ("b(4099)", "b(4100)", "length"),
            ("dot(a, b)", "dot(a)", "dot"),
            ("max(a)", "max(2)", "Array"),
            ("float total", "int total", "i32"),
            ("sum(terms)", "sum(a, b)", "sum"),
            ("total = sum(terms)", "terms = sum(a)", "Array|scalar|sum"),
        ]:
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, message):
                parse(self.source.replace(before, after))


class ReductionGpuTest(GpuTest):
    def test_fused_and_unfused(self):
        source = ReductionTest.source
        expected = ["12299", "3", "8202"]
        self.assertEqual(self.compute(source, arrays=6, dispatches=6), expected)
        self.assertEqual(self.compute(source, arrays=7, dispatches=7, fuse=False), expected)
        observed = source.replace("print(total);", "print(terms[4098]); print(total);")
        self.assertEqual(self.compute(observed, arrays=7, dispatches=6), ["5", *expected])

    def test_signed_and_partial_groups(self):
        source = """
Array<int> data(N);
int peak = 3;
int total = 0;
int score = 0;
gpu void run() {
    peak = max(data);
    total = sum(data);
    score = dot(data, data);
}
cpu void main() {
    for (int i = 0; i < data.length(); ++i) data[i] = -3;
    data[data.length() - 1] = -2;
    run();
    print(peak);
    print(total);
    print(score);
}
"""
        for n in BOUNDARIES:
            with self.subTest(n=n):
                code = source.replace("data(N)", f"data({n})")
                expected = ["-2", str(-3 * n + 1), str(9 * n - 5)]
                self.assertEqual(self.compute(code, dispatches=3 if n <= GROUP_SIZE else 6), expected)

    def test_parameter_sum_reuses_active_partials(self):
        # A full scratch array followed by a shorter prefix must not leak old sums.
        sizes = (GROUP_SIZE ** 2 + 3, *BOUNDARIES, 2 * GROUP_SIZE + 1)
        source = """
int total = 0;
Array<int> history(SLOTS);
gpu int shift(int x) { return x - 3; }
gpu void record(Array<int> x, int slot) {
    total = sum(map(x, shift));
    parallel for (int i : range(1)) { history[slot] = total; }
}
cpu void main() {
    CALLS
    for (int i = 0; i < history.length(); ++i) print(history[i]);
}
"""
        calls = [f"Array<int> a{i}({n}); a{i}[{n-1}] = {i+1}; record(a{i}, {i});"
                 for i, n in enumerate(sizes)]
        source = source.replace("SLOTS", str(len(sizes))).replace("CALLS", "\n".join(calls))
        expected, error = evaluate(source)
        self.assertIsNone(error)
        dispatches = sum(2 + (n > GROUP_SIZE) for n in sizes)
        actual = self.compute(source, dispatches=dispatches, reads=len(sizes))
        self.assertEqual(list(map(int, actual)), expected)

    def test_large_parameter_return(self):
        source = """
gpu void fill(Array<int>& a) {
    parallel for (int i : range(a.length())) { a[i] = i - i / 7 * 7; }
}
gpu int total(Array<int> a) { return sum(a); }
cpu void main() {
    Array<int> a(1000000);
    Array<int> b(1048576);
    fill(&a); print(total(a));
    fill(&b); print(total(b));
}
"""
        self.assertEqual(self.compute(source, dispatches=6, reads=2), ["2999997", "3145722"])

    def test_parameter_reductions(self):
        # The long array comes first, so stale partials would reach the shorter ones.
        sizes = (GROUP_SIZE * (GROUP_SIZE + 1) + 1, GROUP_SIZE * (GROUP_SIZE + 1),
                 GROUP_SIZE ** 2 + 1, GROUP_SIZE ** 2, *reversed(BOUNDARIES))
        source = """
gpu void fill(Array<TYPE>& a) { parallel for (int i : range(a.length())) { a[i] = TYPE(i - i / 3 * 3 - 4); } }
gpu TYPE total(Array<TYPE> a) { return sum(a); }
gpu TYPE score(Array<TYPE> a, Array<TYPE> b) { return dot(a, b); }
gpu TYPE peak(Array<TYPE> a) { return max(a); }
gpu TYPE least(Array<TYPE> a) { return min(a); }
cpu void main() { CALLS }
"""
        calls = "".join(f"Array<TYPE> a{n}({n}); fill(&a{n}); a{n}[{n-1}] = TYPE(-1);"
                        f"print(total(a{n})); print(score(a{n}, a{n})); print(peak(a{n})); print(least(a{n}));" for n in sizes)
        expected = []
        for n in sizes:
            a = [i % 3 - 4 for i in range(n - 1)] + [-1]
            expected += [sum(a), sum(x * x for x in a), max(a), min(a)]
        dispatches = sum(1 + 4 * (1 + (n > GROUP_SIZE)) for n in sizes)
        for kind in ("int", "float"):
            with self.subTest(kind=kind):
                code = source.replace("CALLS", calls).replace("TYPE", kind)
                self.assertEqual(list(map(float, self.compute(code, dispatches=dispatches))), expected)

    def test_scalar_dependency(self):
        source = """
Array<float> a(N);
Array<float> b(N);
float peak = 7;
float total = 0;
gpu float scale(float x) { return x * peak; }
gpu void run() {
    peak = max(a);
    b = map(a, scale);
    total = sum(b);
}
cpu void main() {
    print(peak);
    for (int i = 0; i < a.length(); ++i) a[i] = -2;
    a[a.length() - 1] = -1;
    run();
    print(total);
    peak += 5;
    print(peak);
}
"""
        source = source.replace("(N)", f"({GROUP_SIZE + 1})")
        program = parse(source)
        self.assertNotIn("b", program.arrays)
        self.assertEqual(program.effects(program.functions["run"].body[2])["peak"], "read")
        expected = ["7", str(2 * GROUP_SIZE + 1), "4"]
        self.assertEqual(self.compute(source, arrays=4, dispatches=4, waits=1), expected)
        plain = source.replace("b = map(a, scale);",
                               "parallel for (int i : range(a.length())) { b[i] = a[i] * peak; }")
        self.assertEqual(self.compute(plain, arrays=4, dispatches=4, waits=1), expected)

    def test_dynamic_streams(self):
        source = """
Array<float> a(N);
Array<float> b(N);
float total = 0;
float score = 0;
gpu float twice(float x) { return 2 * x; }
gpu void run(Array<float> x, Array<float> y) {
    total = sum(map(x, twice));
    score = dot(map(x, twice), y);
}
cpu void main() {
    a[a.length() - 1] = 1.5;
    b[b.length() - 1] = 4;
    run(a, b);
    print(total);
    print(score);
}
"""
        source = source.replace("(N)", f"({GROUP_SIZE + 1})")
        self.assertEqual(self.compute(source, dispatches=4), ["3", "12"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(source.replace(f"b({GROUP_SIZE + 1})", f"b({GROUP_SIZE + 2})"))
        self.assertIn("equal array lengths", error.exception.stdout)

    def test_vector_dot_and_repeated_call(self):
        source = """
Array<vec3> x(N);
Array<vec3> y(N);
float score = 0;
gpu void run() { score = dot(x, y); }
cpu void main() {
    x[0] = vec3(1, 2, 3);
    y[0] = vec3(2, 3, 4);
    run();
    print(score);
    x[x.length() - 1] = vec3(2);
    y[y.length() - 1] = vec3(4);
    run();
    print(score);
}
"""
        source = source.replace("(N)", f"({GROUP_SIZE + 3})")
        self.assertEqual(self.compute(source, dispatches=4, waits=2), ["20", "44"])

    def test_a_long_reduction_after_a_short_one(self):
        source = """
int x = 0;
int y = 0;
gpu void run(Array<int> a, Array<int> b) { x = sum(a); y = sum(b); }
cpu void main() {
    int n = 4;
    Array<int> a(n); Array<int> b(250*n);
    a[0] = 7;
    for (int i = 0; i < b.length(); ++i) b[i] = 1;
    run(a, b);
    print(x);
    print(y);
}
"""
        self.assertEqual(self.compute(source, dispatches=3), ["7", "1000"])

    def test_two_gpu_calls(self):
        source = """
Array<float> a(N);
Array<float> temp(N);
float result = 0;
gpu void scale(Array<float> src, Array<float>& dst, float k) {
    parallel for (int i : range(src.length())) { dst[i] = src[i] * k; }
}
gpu void finish(Array<float> x) { result = sum(x); }
cpu void main() {
    float k = 2;
    a[a.length() - 1] = 21;
    scale(a, &temp, k);
    finish(temp);
    print(result);
}
"""
        source = source.replace("(N)", f"({GROUP_SIZE + 3})")
        self.assertNotIn("temp", parse(source).arrays)
        self.assertEqual(self.compute(source, arrays=3, dispatches=2, waits=1), ["42"])
