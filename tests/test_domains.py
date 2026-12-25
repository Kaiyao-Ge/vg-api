"""Stage 4: logical extents, library regions and interchangeable GPU collectives."""
from itertools import accumulate
import subprocess
import unittest

import demo
from .gpu import GpuTest
from .shaders import opcodes


BASE = """
Array<int> data(130);
Array<int> selected;
gpu bool keep(int x, int n) { return x <= n; }
gpu int twice(int x) { return x * 2; }
gpu int plus(int x, int y) { return x + y; }
gpu void choose(int n) { selected = filter(data, keep, n); }
"""
FILL = "for (int i = 0; i < data.length(); ++i) data[i] = 130 - i;"
SUM = BASE + """
int total = 0;
Array<int> history(9);
gpu void measure(Array<int> x, int slot) {
    total = sum(x);
    parallel for (int j : range(1)) { history[slot] = total; }
}
cpu void main() {
    FILL
    choose(130); measure(selected, 0);
    choose(0); measure(selected, 1);
    choose(1); measure(selected, 2);
    choose(63); measure(selected, 3);
    choose(64); measure(selected, 4);
    choose(65); measure(selected, 5);
    choose(129); measure(selected, 6);
    measure(data, 7);
    measure(selected, 8);
    for (int i = 0; i < history.length(); ++i) print(history[i]);
}
""".replace("FILL", FILL)

ZIP = BASE + """
Array<int> left;
Array<int> right;
Array<int> result;
gpu void run() {
    left = map(selected, twice);
    right = scan(selected);
    result = map(left, right, plus);
}
cpu void main() {
    FILL
    choose(65); run();
    choose(3);
    print(result.length()); print(result[64]);
    run(); print(result.length()); print(result[2]);
    choose(0); run(); print(result.length());
}
""".replace("FILL", FILL)


class DomainTest(unittest.TestCase):
    def test_liveness_covers_every_definition(self):
        src = BASE + """
Array<int> result;
gpu void run() {
    selected = filter(data, keep, 30);
    result = map(selected, twice);
    selected = filter(data, keep, 50);
}
cpu void main() { run(); print(result[0]); }
"""
        for suffix in ("", "print(selected.length());"):
            ir = demo.parse(src.replace("print(result[0]);", "print(result[0]);" + suffix))
            demo.codegen.lower(ir)
            self.assertIn((None, "selected"), ir.lengths)

    def test_projection_can_feed_a_collective_without_an_array(self):
        src = BASE + """
Array<int> projected;
int total = 0;
gpu void run() { projected = map(selected, twice); total = sum(projected); }
cpu void main() { choose(8); run(); print(total); }
"""
        self.assertNotIn("projected", demo.parse(src).arrays)
        self.assertIn("projected", demo.parse(src, fuse=False).arrays)
        observed = src.replace("print(total);", "print(projected[0]); print(total);")
        self.assertIn("projected", demo.parse(observed).arrays)

    def test_independent_lengths_are_not_equal(self):
        for old, new in [
            ("right = scan(selected);", "right = filter(data, keep, 12);"),
            ("right = scan(selected);", "selected = filter(data, keep, 12); right = scan(selected);"),
            ("right = scan(selected);", "right = map(data, twice);"),
        ]:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "length"):
                demo.parse(ZIP.replace(old, new))

    def test_implementation_selection_preserves_source(self):
        for source in (SUM, ZIP):
            a, b = [demo.parse(source, reference=r) for r in (False, True)]
            self.assertEqual(a.source, b.source)
            self.assertEqual(a.dump().split("definitions")[1].split("\nbatch")[0],
                             b.dump().split("definitions")[1].split("\nbatch")[0])
            for ir, expected in ((a, True), (b, False)):
                _, shaders, _, _, host = demo.codegen.lower(ir)
                self.assertEqual(any("ControlBarrier" in opcodes(s) for s in shaders.values()), expected)
                self.assertNotIn("vg.length(v_x)", host)

    def test_empty_max_and_too_small_output(self):
        with self.assertRaisesRegex(ValueError, "max|fixed-length"):
            demo.parse(BASE + "int peak = 1; gpu void score() { peak = max(selected); } "
                       "cpu void main() { choose(0); score(); }")
        with self.assertRaisesRegex(ValueError, "capacity"):
            demo.parse(ZIP.replace("int> right;", "int> right(65);"))


class DomainGpuTest(GpuTest):
    def test_scatter_must_not_overwrite_its_own_input(self):
        src = BASE + """
Array<int> subset;
gpu void run() {
    subset = filter(selected, keep, 63);
    selected = map(subset, twice);
}
cpu void main() {
    FILL
    choose(130); run();
    for (int j = 0; j < selected.length(); ++j) print(selected[j]);
}
""".replace("FILL", FILL)
        self.assertIn("subset", demo.parse(src).arrays)
        self.assertEqual(list(map(int, self.compute(src))), list(range(126, 0, -2)))

    def test_inline_collectives_with_local_and_global_inputs(self):
        src = """
Array<int> data(130);
Array<int> prefix;
int total = 0;
gpu bool keep(int x) { return x > 0; }
gpu int twice(int x) { return x * 2; }
gpu void run(Array<int> a) {
    total = sum(filter(a, keep));
    prefix = scan(map(filter(a, keep), twice));
}
cpu void main() {
    Array<int> local(3);
    data[65] = 8; data[129] = 3;
    run(data); print(total); print(prefix[1]);
    run(local); print(total); print(prefix.length());
    local[2] = 7;
    run(local); print(total); print(prefix[0]);
}
"""
        for reference in (False, True):
            self.assertEqual(self.compute(src, reference=reference), ["11", "22", "0", "0", "7", "14"])

    def test_shared_length_across_calls_and_reselection(self):
        split = ZIP.replace("    right =", "}\ngpu void nextStep() {\n    right =")
        split = split.replace("    result = map(left, right, plus);",
                              "}\ngpu void join(Array<int> a, Array<int> b) { result = map(a, b, plus);")
        split = split.replace("run();", "run(); nextStep(); join(left, right);")
        self.assertEqual(self.compute(split), ["65", "2147", "3", "8", "0"])
        bad = split.replace("run(); nextStep();", "run(); choose(20); nextStep();")
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            demo.parse(bad)

    def test_reference_names_cannot_capture_the_caller(self):
        src = """
Array<int> i(3);
int acc = 7;
int total = 0;
gpu int add(int x, int offset) { return x + offset; }
gpu void run() { total = sum(map(i, add, acc)); }
cpu void main() { i[1] = 8; run(); print(total); }
"""
        self.assertEqual(self.compute(src, reference=True), ["29"])

    def test_refilter_through_bound_parameter(self):
        src = BASE + """
Array<int> little;
gpu void refine(Array<int> x) { little = filter(x, keep, 3); }
cpu void main() {
    FILL
    choose(80); refine(selected); print(little[0]); print(little.length());
    choose(0); refine(selected); print(little.length());
    refine(data); print(little[2]); print(little.length());
}
""".replace("FILL", FILL)
        self.assertEqual(self.compute(src), ["3", "3", "0", "1", "3"])

    def test_length_without_elements(self):
        count = BASE + """
cpu void main() { FILL choose(65); print(selected.length()); choose(0); print(selected.length()); }
""".replace("FILL", FILL)
        self.assertIn("selected", demo.parse(count).count_only)
        self.assertEqual(self.compute(count, reads=2), ["65", "0"])
        self.assertEqual(self.compute(count, fuse=False, reads=2), ["65", "0"])

    def test_length_only_still_checks_the_destination(self):
        src = BASE + """
Array<int> small(4);
gpu void run(Array<int>& out) {
    parallel for (int j : range(selected.length())) { out[j] = j; }
}
cpu void main() { choose(0); run(&small); }
"""
        self.assertIn("selected", demo.parse(src).count_only)
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(src)
        self.assertIn("E0201  GPU array index out of bounds", error.exception.stdout)

    def test_device_and_fixed_sum_in_one_entry(self):
        expected = ["8515", "0", "1", "2016", "2080", "2145", "8385", "8515", "8385"]
        for reference in (False, True):
            for fuse in (False, True):
                self.assertEqual(self.compute(SUM, reads=9, fuse=fuse, reference=reference), expected)

    def test_common_extent_and_snapshot(self):
        for reference in (False, True):
            self.assertEqual(self.compute(ZIP, reference=reference), ["65", "2147", "3", "8", "0"])

    def test_scan_filter_empty_and_order(self):
        src = BASE + """
Array<int> prefix;
Array<int> small;
Array<int> mapped;
int total = 0;
gpu void run(int limit) {
    prefix = scan(selected);
    small = filter(prefix, keep, limit);
    mapped = map(small, twice);
    total = sum(mapped);
}
cpu void main() {
    FILL
    choose(130); run(8500);
    print(total);
    for (int i = 0; i < mapped.length(); ++i) print(mapped[i]);
    choose(0); run(8500);
    print(total); print(prefix.length()); print(small.length()); print(mapped.length());
    choose(65); run(0); print(total); print(small.length());
    choose(1); run(3); print(mapped[0]);
}
""".replace("FILL", FILL)
        values = [x * 2 for x in accumulate(range(130, 0, -1)) if x <= 8500]
        for fuse in (False, True):
            for reference in (False, True):
                actual = self.compute(src, fuse=fuse, reference=reference)
                self.assertEqual(list(map(int, actual)), [sum(values), *values, *([0] * 6), 2])

    def test_exclusive_is_a_library_function(self):
        src = BASE + """
Array<int> out(130);
gpu void run() { exclusive(selected, &out); }
cpu void main() {
    FILL
    out[65] = -1;
    choose(65); run(); print(out[0]); print(out[64]); print(out[65]);
    choose(0); run(); print(out[64]);
    choose(1); run(); print(out[0]);
}
""".replace("FILL", FILL)
        for reference in (False, True):
            self.assertEqual(self.compute(src, reference=reference), ["0", "2144", "-1", "2144", "0"])

    def test_exclusive_twice_with_alias_and_fixed_input(self):
        src = BASE + """
Array<int> prefix(130);
gpu void run(Array<int>& a) { exclusive(a, &prefix); exclusive(a, &a); }
cpu void main() {
    FILL
    choose(65); run(&selected); print(selected[64]); print(prefix[64]);
    run(&data); print(data[129]); print(prefix[129]);
}
""".replace("FILL", FILL)
        for reference in (False, True):
            self.assertEqual(self.compute(src, reference=reference), ["2144", "2144", "8514", "8514"])
