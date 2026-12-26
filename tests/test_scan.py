"""Prefix sums share stream lowering, array effects and dispatch scheduling."""
from itertools import accumulate
import subprocess
import unittest

import demo
from compiler.collectives import GROUP_SIZE
from .gpu import GpuTest
from .shaders import opcodes


SCAN = (demo.EXAMPLES / "scan.vg").read_text(encoding="utf-8")
COMPACT = (demo.EXAMPLES / "compact.vg").read_text(encoding="utf-8")


class ScanTest(unittest.TestCase):
    def test_stages(self):
        program = demo.parse(SCAN)
        local, offsets, add = program.functions["run"].body
        self.assertEqual([s.op for s in (local, offsets, add)], ["scan", "scan", "parallel"])
        scratch, = program.arrays.keys() - {"values", "prefix"}
        # The last block has no successor and needs no carry.
        self.assertEqual(program.arrays[scratch][1], (program.arrays["values"][1] - 1) // GROUP_SIZE)
        self.assertEqual(program.effects(local), {"values": "read", "prefix": "write"})
        self.assertEqual(program.effects(offsets), {"prefix": "read", scratch: "write"})
        self.assertEqual(program.effects(add), {"prefix": "read_write", scratch: "read"})
        self.assertIn("scan", program.dump())
        plan, shaders, *_ = demo.codegen.lower(program)
        self.assertEqual(plan, ["arrays 2", "kernel run", "kernel run", "kernel run"])
        self.assertIn("ControlBarrier", opcodes(shaders["0.comp"]))

    def test_compaction(self):
        raw = demo.parse(COMPACT, fuse=False)
        program = demo.parse(COMPACT)
        self.assertEqual(len(raw.batches()), 5)
        self.assertEqual(len(program.batches()), 4)
        self.assertNotIn("flags", program.arrays)
        scatter = program.functions["compact"].body[-1]
        self.assertEqual(program.effects(scatter), {"values": "read", "prefix": "read",
                                                    "result": "write", program.fault.name: "read_write"})
        observed = demo.parse(COMPACT.replace("print(count);", "print(flags[0]); print(count);"))
        self.assertIn("flags", observed.arrays)
        self.assertEqual(len(observed.batches()), 4)

    def test_errors(self):
        for before, after, error in [
            ("prefix(130)", "prefix(129)", "length"),
            ("scan(values)", "scan(values, values)", "scan"),
            ("scan(values)", "scan(2)", "Array"),
            ("Array<int> values", "Array<vec3> values", "int or float"),
            ("Array<int> values", "Array<float> values", "i32"),
        ]:
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, error):
                demo.parse(SCAN.replace(before, after))


class ScanGpuTest(GpuTest):
    def test_boundaries(self):
        # Scanning G+1 carries needs a third level only when a final block follows.
        g = GROUP_SIZE
        two_levels = g * (g + 1)
        for n, stages in [(1, 1), (g-1, 1), (g, 1), (g+1, 3),
                          (two_levels, 3), (two_levels+1, 5)]:
            source = f"""
Array<int> a({n});
Array<int> prefix({n});
gpu void run() {{ prefix = scan(a); }}
cpu void main() {{
    for (int i = 0; i < a.length(); ++i) a[i] = i - 5 * (i / 5) - 1;
    run();
    for (int i = 0; i < a.length(); ++i) print(prefix[i]);
}}
"""
            with self.subTest(n=n):
                actual = self.compute(source, dispatches=stages, waits=1)
                self.assertEqual(list(map(int, actual)), list(accumulate(i % 5 - 1 for i in range(n))))

    def test_stable_compaction(self):
        expected = ["5", "7", "3", "7", "1", "9"]
        # The hand-written scatter needs a bounds flag and an owner per output index.
        self.assertEqual(self.compute(COMPACT, arrays=7, dispatches=5, fuse=False), expected)
        self.assertEqual(self.compute(COMPACT, arrays=6, dispatches=4), expected)
        empty = COMPACT.replace("x > 0", "x > 10")
        self.assertEqual(self.compute(empty, arrays=6, dispatches=4), ["0"])
        all_kept = COMPACT.replace("x > 0", "x > -10")
        values = [0] * 130
        for i, x in [(0, 7), (1, -2), (63, 3), (64, 7), (96, 1), (128, -8), (129, 9)]:
            values[i] = x
        self.assertEqual(list(map(int, self.compute(all_kept))), [130, *values])
        observed = COMPACT.replace("print(count);", "print(flags[64]); print(count);")
        self.assertEqual(self.compute(observed, arrays=7, dispatches=4), ["1", *expected])

    def test_in_place_and_downstream_reduce(self):
        code = """
Array<float> a(129);
float total = 0;
gpu float halfValue(float x) { return x * 0.5; }
gpu void run() {
    a = scan(map(a, halfValue));
    total = sum(a);
}
cpu void main() {
    for (int i = 0; i < a.length(); ++i) a[i] = 1;
    run();
    print(total);
    print(a[64]);
    print(a[128]);
}
"""
        self.assertEqual(self.compute(code, dispatches=5, waits=1), ["4192.5", "32.5", "64.5"])

    def test_scan_reuses_destination_with_an_observed_branch(self):
        code = """
Array<int> values(SIZE);
Array<int> prefix(SIZE);
Array<int> terms(SIZE);
gpu int add(int x, int y) { return x + y; }
gpu void run() {
    prefix = map(values, values, add);
    terms = map(values, prefix, add);
    prefix = scan(terms);
}
cpu void main() {
    values[0] = 2;
    values[LAST] = 3;
    run();
    print(terms[LAST]);
    print(prefix[LAST]);
}
""".replace("SIZE", str(GROUP_SIZE + 1)).replace("LAST", str(GROUP_SIZE))
        self.assertEqual(self.compute(code, dispatches=3), ["9", "15"])

    def test_unknown_extent_and_in_place_consumer(self):
        code = """
Array<int> a(257);
Array<int> b(257);
gpu int twice(int x) { return x * 2; }
gpu void run(Array<int> x, Array<int>& y) {
    y = scan(x);
    y = map(y, twice);
}
cpu void main() {
    for (int i = 0; i < a.length(); ++i) a[i] = 2;
    run(a, &b);
    print(b[64]);
    print(b[256]);
}
"""
        self.assertEqual(self.compute(code, dispatches=4), ["260", "1028"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(code.replace("b(257)", "b(258)"))
        self.assertIn("equal array lengths", error.exception.stdout)

    def test_parameter_levels(self):
        g = GROUP_SIZE
        sizes = (g*(g+1)+1, g*(g+1), g*g+1, g*g, g+1, g, g-1, 1)
        source = """
gpu void fill(Array<TYPE>& a) { parallel for (int i : range(a.length())) { a[i] = TYPE(i - i / 5 * 5 - 1); } }
gpu void prefix(Array<TYPE> a, Array<TYPE>& b) { b = scan(a); }
cpu void main() { CALLS }
"""
        calls = "".join(f"Array<TYPE> a{n}({n}); Array<TYPE> b{n}({n}); fill(&a{n}); prefix(a{n}, &b{n});"
                        f"for (int i = 0; i < {n}; ++i) print(b{n}[i]);" for n in sizes)
        expected = [x for n in sizes for x in accumulate(i % 5 - 1 for i in range(n))]
        dispatches = sum(2 + 2 * ((n > g) + (n > g*(g+1))) for n in sizes)
        for kind in ("int", "float"):
            with self.subTest(kind=kind):
                code = source.replace("CALLS", calls).replace("TYPE", kind)
                self.assertEqual(list(map(float, self.compute(code, dispatches=dispatches))), expected)

    def test_cross_call_fusion(self):
        code = """
Array<int> a(SIZE);
Array<int> b(SIZE);
Array<int> temp(SIZE);
Array<int> prefix(SIZE);
gpu void add(Array<int> x, Array<int> y, Array<int>& z) {
    parallel for (int i : range(x.length())) { z[i] = x[i] + y[i]; }
}
gpu void run(Array<int> src, Array<int>& dst) { dst = scan(src); }
cpu void main() {
    a[0] = 11;
    b[LAST] = 31;
    add(a, b, &temp);
    run(temp, &prefix);
    print(prefix[LAST]);
}
""".replace("SIZE", str(GROUP_SIZE + 1)).replace("LAST", str(GROUP_SIZE))
        self.assertNotIn("temp", demo.parse(code).arrays)
        self.assertEqual(self.compute(code, dispatches=3, waits=1, arrays=4), ["42"])
