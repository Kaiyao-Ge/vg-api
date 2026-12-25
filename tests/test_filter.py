"""Stable filtering and GPU-directed work sizes."""
import subprocess
import unittest

import demo
from compiler.collectives import GROUP_SIZE
from .differential import observe
from .gpu import GpuTest
from .shaders import operand
from .test_app import APPLICATIONS
from .test_domains import ZIP


SOURCE = (demo.EXAMPLES / "filter.vg").read_text(encoding="utf-8")
INLINE = SOURCE.replace("Array<Object> visible;", "").replace(
    "visible = filter(objects, isVisible);\n    transformed = map(visible, transform);",
    "transformed = map(filter(objects, isVisible), transform);")


class FilterTest(unittest.TestCase):
    def test_scatter_writes_mapped_values_and_final_count(self):
        for source in (SOURCE, INLINE):
            with self.subTest(inline=source == INLINE):
                program = demo.parse(source)
                self.assertEqual(len(program.batches()), 4)
                self.assertEqual(len(program.arrays), 4)
                self.assertNotIn("visible", program.arrays)
                self.assertEqual(program.arrays["transformed"][1], 130)
                scatter = program.functions["run"].body[-1]
                keep, publish = scatter.body
                store, = keep.body
                self.assertEqual(store.args[0].name, "transformed")
                self.assertEqual(store.args[2].op, "+")  # The formula of transform.
                count = publish.body[-1].args[0]
                self.assertEqual(program.effects(scatter)[count.name], "write")
                self.assertEqual(program.effects(scatter)["objects"], "read")
                self.assertEqual(program.effects(scatter)["transformed"], "write")
                host = demo.codegen.lower(program)[-1]
                self.assertNotIn("vg.read(", host)
                self.assertNotIn("DeviceRange", host)

    def test_unfused_device_length(self):
        program = demo.parse(SOURCE, fuse=False)
        self.assertEqual(program.arrays["visible"][1], 130)
        self.assertEqual(program.arrays["transformed"][1], 130)
        local, offsets, add, scatter, consume = program.functions["run"].body
        self.assertEqual([s.op for s in (local, offsets, add)], ["scan", "scan", "parallel"])
        self.assertEqual(consume.args[1].op, "indirect")
        src, dst = consume.args[1].args
        self.assertEqual(program.effects(scatter)[src.name], "write")
        self.assertEqual(program.effects(consume), {
            "visible": "read", "transformed": "write", src.name: "read", dst.name: "write"})
        _, shaders, _, _, host = demo.codegen.lower(program)
        self.assertNotIn("vg.read(", host)
        self.assertIn("DeviceRange", host)
        shader = shaders["4.comp"]
        self.assertIn(("v_" + src.name, 3), list(zip(operand(shader, "AccessChain", 2),
                                                     operand(shader, "AccessChain", -1))))
        self.assertNotIn("v_visible", operand(shader, "ArrayLength", 2))

    def test_length_observer_needs_only_the_count(self):
        source = SOURCE.replace("    run();", "    run(); print(visible.length());")
        ir = demo.parse(source)
        self.assertIn("visible", ir.count_only)
        self.assertEqual(len(set(ir.packets("run").values())), 2)
        self.assertNotIn("visible", demo.parse(source, fuse=False).count_only)

    def test_observers_and_non_pointwise_helpers_keep_separate_map(self):
        for source in (
            SOURCE.replace("    run();", "    run(); print(visible[0].id);"),
            SOURCE.replace("2 * x.id + 1", "x.id + visible.length()"),
            SOURCE.replace("2 * x.id + 1", "x.id + transformed.length()"),
            SOURCE.replace("Array<int> transformed;", "Array<int> transformed; Array<int> other;")
                  .replace("    transformed =", "    other = map(visible, transform); transformed ="),
        ):
            with self.subTest(source=source):
                program = demo.parse(source)
                self.assertIn("visible", program.arrays)
                self.assertEqual(program.functions["run"].body[-1].args[1].op, "indirect")

    def test_errors(self):
        for before, after, error in [
            ("filter(objects, isVisible)", "filter(objects, transform)", "bool"),
            ("visible = filter", "objects = filter", "in.place"),
            ("transformed = map(visible, transform);", "", "transformed"),
            ("transformed = map(visible, transform);", "visible = filter(visible, isVisible);", "in.place"),
        ]:
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, error):
                demo.parse(SOURCE.replace(before, after))

    def test_too_small_results(self):
        for source, before, after in ((SOURCE, "Object> visible;", "Object> visible(64);"),
                                      (SOURCE, "int> transformed;", "int> transformed(129);"),
                                      (ZIP, "int> right;", "int> right(65);")):
            for target in APPLICATIONS:
                with self.subTest(after=after, target=target):
                    self.assertEqual(observe(source.replace(before, after), target, {}), ([], "E0202"))


class FilterGpuTest(GpuTest):
    def test_no_host_data_flow(self):
        self.assertEqual(self.compute(SOURCE, dispatches=4, arrays=5, indirect=0, reads=0, waits=1), [])
        self.assertEqual(self.compute(SOURCE, dispatches=5, arrays=7, indirect=1, reads=0, waits=1,
                                      fuse=False), [])

    def test_fused_order_and_repeated_lengths(self):
        source = SOURCE.replace("    run();", """
    run();
    print(transformed.length());
    for (int i = 0; i < transformed.length(); ++i) print(transformed[i]);
    limit = 0;
    run();
    print(transformed.length());
    limit = 3;
    run();
    print(transformed.length());
    print(transformed[129]);""")
        expected = [87, *(2 * i + 1 for i in range(130) if i % 3 < 2), 0, 130, 259]
        for fuse in (False, True):
            with self.subTest(fuse=fuse):
                result = self.compute(source, fuse=fuse, dispatches=12 if fuse else 15,
                                      indirect=0 if fuse else 3)
                self.assertEqual(list(map(int, result)), expected)

    def test_gpu_producer_and_chained_maps(self):
        source = """
Array<int> a(SIZE);
Array<int> selected;
Array<int> result;
gpu bool atLeast(int x, int threshold) { return x >= threshold; }
gpu int offset(int x) { return x + selected.length(); }
gpu void run() {
    parallel for (int i : range(a.length())) { a[i] = i; }
    selected = filter(a, atLeast, GROUP);
    result = map(selected, offset);
    result = map(result, offset);
}
cpu void main() {
    run();
    print(result.length());
    print(result[0]);
    print(result[GROUP]);
}
""".replace("SIZE", str(2 * GROUP_SIZE + 1)).replace("GROUP", str(GROUP_SIZE))
        count = GROUP_SIZE + 1
        # Both maps share the last submission. Waiting for its count also retires the data.
        self.assertEqual(self.compute(source, dispatches=7, indirect=2, waits=1, reads=5),
                         [str(count), str(GROUP_SIZE + 2*count), str(2*GROUP_SIZE + 2*count)])

    def test_collectives_over_active_elements(self):
        source = """
Array<int> data(SIZE);
Array<int> kept;
Array<int> prefix;
int total = 0;
gpu bool below(int x, int limit) { return x < limit; }
gpu void run(int limit) {
    kept = filter(data, below, limit);
    prefix = scan(kept);
    total = sum(kept);
}
gpu void again(Array<int> x) { prefix = scan(x); total = sum(x); }
cpu void show() {
    int n = prefix.length();
    print(n); print(total);
    if (n > 0) print(prefix[n-1]);
}
cpu void main() {
    for (int i = 0; i < data.length(); ++i) data[i] = i - i / 7 * 7;
    run(7); show();
    run(0); show(); again(kept); show();
    run(7); show();
    run(3); show(); again(kept); show();
}
"""
        for n in (GROUP_SIZE, GROUP_SIZE + 1, GROUP_SIZE * (GROUP_SIZE + 1) + 1):
            with self.subTest(n=n):
                full, part = ([i % 7 for i in range(n) if i % 7 < k] for k in (7, 3))
                rows = [[len(a), sum(a), sum(a)] for a in (full, part)]
                expected = [*rows[0], 0, 0, 0, 0, *rows[0], *rows[1], *rows[1]]
                self.assertEqual(list(map(int, self.compute(source.replace("SIZE", str(n))))), expected)

    def test_map_can_read_previous_result_length(self):
        source = SOURCE.replace("2 * x.id + 1", "transformed.length() + x.id")
        source = source.replace("    run();", "    run(); limit = 3; run(); print(transformed[129]);")
        self.assertEqual(self.compute(source, indirect=2), ["216"])

    def test_loop_over_active_elements(self):
        source = SOURCE.replace("    transformed = map(visible, transform);", """
    transformed = map(visible, transform);
    parallel for (int i : range(transformed.length())) {
        transformed[i] += i;
    }""").replace("    run();", "    run(); print(transformed[86]);")
        # The scan, scatter and indirect consumer fit in a single submission.
        self.assertEqual(self.compute(source, dispatches=5, indirect=1, reads=2, waits=1), ["345"])
        full = source.replace("range(transformed.length())", "range(objects.length())")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(full)
        self.assertRegex(error.exception.stdout, r"VG E0201.*length 87")
        self.assertRegex(error.exception.stdout, r"\.vg:\d+:\d+ in run\(\)\s+transformed\[i\] \+= i;")
        kept = full.replace("limit = 2", "limit = 3").replace("transformed[86]", "transformed[129]")
        self.assertEqual(self.compute(kept, dispatches=5, indirect=0, reads=2), ["388"])

    def test_cpu_cannot_read_stale_tail(self):
        source = SOURCE.replace("    run();", "    run(); limit = 0; run(); print(transformed[0]);")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(source)
        self.assertIn("index out of bounds", error.exception.stdout)

    def test_one_group_and_exact_boundary(self):
        source = """
Array<int> data(SIZE);
Array<int> result;
gpu bool keep(int x) { return x >= 0; }
gpu int add(int x) { return x + 1; }
gpu void run() { result = map(filter(data, keep), add); }
cpu void main() {
    data[LAST] = 8;
    run();
    print(result.length());
    print(result[LAST]);
}
""".replace("SIZE", str(GROUP_SIZE)).replace("LAST", str(GROUP_SIZE - 1))
        expected = [str(GROUP_SIZE), "9"]
        self.assertEqual(self.compute(source, dispatches=2, indirect=0), expected)
        self.assertEqual(self.compute(source, dispatches=3, indirect=1, fuse=False), expected)

    def test_cardinality_and_order(self):
        source = SOURCE.replace("    run();", """
    run();
    print(visible.length());
    int n = transformed.length();
    print(n);
    for (int i = 0; i < n; ++i) print(transformed[i]);""")
        kept = [i for i in range(130) if i % 3 < 2]
        expected = [len(kept), len(kept), *(2 * i + 1 for i in kept)]
        for fuse in (False, True):
            indirect = 0 if fuse else 1
            self.assertEqual(list(map(int, self.compute(source, indirect=indirect, fuse=fuse))), expected)
            empty = source.replace("limit = 2", "limit = 0")
            self.assertEqual(self.compute(empty, indirect=indirect, fuse=fuse), ["0", "0"])

    def test_repeated_and_separate_calls(self):
        source = SOURCE.replace("    transformed =", "}\ngpu void convertAll() {\n    transformed =")
        source = source.replace("    run();", """
    run();
    convertAll();
    limit = 0;
    run();
    print(visible.length());
    print(transformed.length());
    print(transformed[86]);
    convertAll();
    print(transformed.length());
    limit = 3;
    run();
    convertAll();
    print(transformed.length());
    print(transformed[129]);""")
        self.assertEqual(self.compute(source, indirect=3), ["0", "87", "259", "0", "130", "259"])
