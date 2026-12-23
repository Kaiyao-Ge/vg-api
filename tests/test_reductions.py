"""Pointwise producers, reduction boundaries and scalar effects."""
import subprocess
import unittest

import demo
from .gpu import GpuTest


class ReductionTest(unittest.TestCase):
    source = (demo.EXAMPLES / "reduce.vg").read_text(encoding="utf-8")

    def test_map_reduce(self):
        program = demo.parse(self.source)
        self.assertNotIn("terms", program.arrays)
        self.assertEqual(len(program.batches()), 6)
        self.assertEqual(len(demo.parse(self.source, fuse=False).batches()), 7)
        first, second, _, _, dot, _ = program.functions["stats"].body
        self.assertEqual((first.op, first.name, dot.name), ("reduce", "sum", "sum"))
        self.assertEqual(dot.body[-1].args[-1].op, "*")
        partial = first.body[-1].args[0].name
        self.assertEqual(program.effects(first), {"a": "read", "b": "read", partial: "write"})
        self.assertEqual(program.effects(second), {partial: "read", "total": "write"})
        self.assertIn("reduce sum", program.dump())
        plan, shaders, _, _, host = demo.codegen.lower(program)
        self.assertEqual(len(shaders), 6)
        self.assertNotIn("v_terms", host)
        self.assertIn("barrier()", shaders["0.comp"])
        self.assertEqual(plan.count("kernel stats"), 6)

    def test_single_group_and_observed_map(self):
        small = self.source.replace("4099", "17").replace("4098", "16")
        program = demo.parse(small)
        self.assertEqual(len(program.batches()), 3)
        self.assertEqual(program.effects(program.functions["stats"].body[0]),
                         {"a": "read", "b": "read", "total": "write"})
        observed = demo.parse(small.replace("print(total);", "print(terms[16]); print(total);"))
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
                demo.parse(self.source.replace(before, after))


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
Array<int> data(65);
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
        for n in (1, 64, 65):
            with self.subTest(n=n):
                code = source.replace("data(65)", f"data({n})")
                expected = ["-2", str(-3 * n + 1), str(9 * n - 5)]
                self.assertEqual(self.compute(code, dispatches=3 if n <= 64 else 6), expected)

    def test_scalar_dependency(self):
        source = """
Array<float> a(129);
Array<float> b(129);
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
    a[128] = -1;
    run();
    print(total);
    peak += 5;
    print(peak);
}
"""
        program = demo.parse(source)
        self.assertNotIn("b", program.arrays)
        self.assertEqual(program.effects(program.functions["run"].body[2])["peak"], "read")
        self.assertEqual(self.compute(source, arrays=4, dispatches=4, waits=1), ["7", "257", "4"])
        plain = source.replace("b = map(a, scale);",
                               "parallel for (int i : range(a.length())) { b[i] = a[i] * peak; }")
        self.assertEqual(self.compute(plain, arrays=4, dispatches=4, waits=1), ["7", "257", "4"])

    def test_dynamic_streams(self):
        source = """
Array<float> a(129);
Array<float> b(129);
float total = 0;
float score = 0;
gpu float twice(float x) { return 2 * x; }
gpu void run(Array<float> x, Array<float> y) {
    total = sum(map(x, twice));
    score = dot(map(x, twice), y);
}
cpu void main() {
    a[128] = 1.5;
    b[128] = 4;
    run(a, b);
    print(total);
    print(score);
}
"""
        self.assertEqual(self.compute(source, dispatches=2), ["3", "12"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(source.replace("b(129)", "b(130)"))
        self.assertIn("equal array lengths", error.exception.stdout)

    def test_vector_dot_and_repeated_call(self):
        source = """
Array<vec3> x(67);
Array<vec3> y(67);
float score = 0;
gpu void run() { score = dot(x, y); }
cpu void main() {
    x[0] = vec3(1, 2, 3);
    y[0] = vec3(2, 3, 4);
    run();
    print(score);
    x[66] = vec3(2);
    y[66] = vec3(4);
    run();
    print(score);
}
"""
        self.assertEqual(self.compute(source, dispatches=4, waits=2), ["20", "44"])

    def test_two_gpu_calls(self):
        source = """
Array<float> a(67);
Array<float> temp(67);
float result = 0;
gpu void scale(Array<float> src, Array<float>& dst, float k) {
    parallel for (int i : range(src.length())) { dst[i] = src[i] * k; }
}
gpu void finish(Array<float> x) { result = sum(x); }
cpu void main() {
    float k = 2;
    a[66] = 21;
    scale(a, &temp, k);
    finish(temp);
    print(result);
}
"""
        self.assertNotIn("temp", demo.parse(source).arrays)
        self.assertEqual(self.compute(source, arrays=3, dispatches=2, waits=1), ["42"])
