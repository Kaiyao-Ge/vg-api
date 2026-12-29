"""Repeated computations keep their own results and invalidate on writes to either side."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from . import tools
from .differential import observe
from .gpu import APPLICATIONS, GpuTest
from .programs import parse


SUMS = """Array<int> x = {1,2,3,4};
Array<int> a(4); Array<int> b(4);
gpu void first() { parallel for (int i : range(4)) a[i] = i == 0 ? x[i] : x[i]+x[i-1]; }
gpu void second() { parallel for (int i : range(4)) b[i] = i == 0 ? x[i] : x[i]+x[i-1]; }
gpu void edit(int k, int v) { parallel for (int i : range(1)) if (k >= 0) x[k] = v; }
gpu void overwrite() { parallel for (int i : range(1)) a[i] = 0; }
cpu void show(Array<int> y) { for (int i=0; i<y.length(); ++i) print(y[i]); }
"""
FILTER = """Array<int> x = {1,2,-1,3};
Array<int> out;
gpu bool positive(int n) { return n > 0; }
gpu void selectPositives() { out = filter(x,positive); }
gpu void edit(int k, int v) { parallel for (int i : range(1)) if (k >= 0) x[k] = v; }
gpu void reset(int v) { parallel for (int i : range(4)) x[i] = v; }
cpu void show() { print(out.length()); for (int i=0; i<out.length(); ++i) print(out[i]); }
"""


class ReuseTest(GpuTest):
    def compare(self, source, expected, error=None):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {}), (expected, error))
                with patch.dict(os.environ, VG_REUSE="off"):
                    self.assertEqual(observe(source, target, {}), (expected, error))

    def test_interleaved(self):
        source = SUMS + """cpu void main() {
    first(); show(a); second(); show(b); first(); show(a);
    edit(1,9); first(); show(a); edit(3,6); second(); show(b); first(); show(a);
    overwrite(); first(); show(a);
}"""
        initial, changed = [1, 3, 5, 7], [1, 10, 12, 9]
        expected = initial*3 + [1, 10, 12, 7] + changed*3
        self.compare(source, expected)
        for target in ("native", "vulkan"):
            plan = parse(source, target=target)
            self.assertEqual(set(plan.reuse), {"first", "second"})
            self.assertEqual(plan.reuse["first"].writers["overwrite"], 0)
            self.assertNotIn("overwrite", plan.reuse["second"].writers)
        self.assertFalse(parse(source, reference=True).reuse)
        if "vulkan" in APPLICATIONS:
            self.assertEqual(self.compute(source, dispatches=9, indirect=2), list(map(str, expected)))

    def test_prefix_and_empty(self):
        source = FILTER + """cpu void main() {
    selectPositives(); print(out.length()); edit(-1,0); selectPositives(); show();
    edit(0,-1); edit(2,8); selectPositives(); show(); selectPositives(); show();
    reset(-1); selectPositives(); show(); edit(3,7); selectPositives(); show();
}"""
        self.compare(source, [3, 3, 1, 2, 3] + [3, 2, 8, 3]*2 + [0, 1, 7])
        plan = parse(source)
        commands = plan.reuse["selectPositives"].packets
        self.assertEqual(len(commands), len(plan.functions["selectPositives"].body))
        self.assertTrue(commands)

    def test_cpu_and_snapshot(self):
        for edit, expected in (("x[0] = 8;", [8, 10, 5, 7]), ("a[0] = 8;", [1, 3, 5, 7]),
                               ("for (int i=0; i<x.length(); ++i) x[i] = i+5;", [5, 11, 13, 15]),
                               ("edit(0,8);", [8, 10, 5, 7]), ("edit(-1,8);", [1, 3, 5, 7])):
            source = SUMS + """cpu void main() {
    first(); Array<int> old = a; """ + edit + " first(); show(old); show(a); }"
            with self.subTest(edit=edit):
                self.assertIn("first", parse(source).reuse)
                self.compare(source, [1, 3, 5, 7] + expected)

    def test_cpu_store_not_taken(self):
        source = SUMS + """cpu void main() {
    first(); print(a[0]); if (a[0] < 0) x[0] = 7; first(); print(a[0]);
}"""
        self.assertIn("first", parse(source).reuse)
        if "vulkan" in APPLICATIONS:
            self.assertEqual(self.compute(source, dispatches=1), ["1", "1"])

    def test_snapshot_includes_length(self):
        source = FILTER + """cpu void main() {
    selectPositives(); Array<int> saved = out;
    edit(0,-1); selectPositives(); show();
    print(saved.length()); for (int i=0; i<saved.length(); ++i) print(saved[i]);
}"""
        self.assertIn("selectPositives", parse(source).reuse)
        self.compare(source, [2, 2, 3, 3, 1, 2, 3])

    def test_scalar_arguments(self):
        source = """Array<int> x = {2,3}; Array<int> a(2);
gpu void scale(int by, int unused) { parallel for (int i : range(2)) a[i] = x[i]*by; }
cpu void main() {
    scale(2,1); print(a[0]); scale(2,1); print(a[0]); scale(2,1); print(a[1]);
}"""
        self.assertIn("scale", parse(source).reuse)
        self.compare(source, [4, 4, 6])
        global_arg = "int factor=2;\n" + source.replace("scale(2,1)", "scale(factor,1)")
        self.assertIn("scale", parse(global_arg).reuse)
        varying = global_arg.replace("print(a[0]);", "print(a[0]); factor=4;", 1)
        self.assertNotIn("scale", parse(varying).reuse)
        self.compare(varying, [4, 8, 12])
        changed = source.replace("scale(2,1); print(a[1])", "scale(3,1); print(a[1])")
        self.assertIn("argument by", parse(changed).reuse_rejected["scale"])
        self.compare(changed, [4, 4, 9])
        loop = source[:source.index("cpu void main")] + """
cpu void main() { for (int k=0; k<3; ++k) { scale(k,1); print(a[0]); } }"""
        self.assertNotIn("scale", parse(loop).reuse)
        self.compare(loop, [0, 2, 4])

    def test_captured_scalar(self):
        source = """int value = 1; Array<int> x = {2}; Array<int> a(1);
gpu int add(int n) { return n+value; }
gpu void calc() { parallel for (int i : range(1)) a[i] = add(x[i]); }
cpu void main() { calc(); print(a[0]); value = 4; calc(); print(a[0]); }"""
        self.assertFalse(parse(source).reuse)
        self.compare(source, [3, 6])
        fixed = source.replace("value = 4;", "")
        self.assertIn("calc", parse(fixed).reuse)
        self.compare(fixed, [3, 3])
        changed = source.replace("value = 4;", "change();").replace(
            "cpu void main()", "cpu void change() { value=4; } cpu void main()")
        self.assertIn("global scalar", parse(changed).reuse_rejected["calc"])
        self.compare(changed, [3, 6])

    def test_fault_after_change(self):
        source = SUMS + """Array<int> table = {0,1,2,3,4};
gpu void lookup() { parallel for (int i : range(4)) a[i] = table[x[i]]; }
cpu void main() { lookup(); print(a[1]); lookup(); print(42); edit(1,5); lookup(); print(91); }"""
        self.assertIn("lookup", parse(source).reuse)
        self.compare(source, [2, 42], "E0201")

    def test_exported_and_partial(self):
        exported = SUMS + "cpu void step() { first(); first(); }"
        self.assertFalse(parse(exported, exports=["step"]).reuse)
        source = SUMS + """gpu void prefix() { parallel for (int i : range(3)) a[i] = x[i]; }
cpu void main() { prefix(); print(a[0]); prefix(); print(a[3]); }"""
        self.assertFalse(parse(source).reuse)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.vg"
            path.write_text(source, encoding="utf8")
            data = subprocess.check_output([tools.VG, "check", path, "--plan", "--json"], encoding="utf8")
            batch = next(b for b in json.loads(data)["entries"][0]["plan"] if b["function"] == "prefix")
            self.assertIn("complete overwrite of a", batch["reuse_rejected"])
            self.assertEqual(batch["loops"][0]["site"]["line"], SUMS.count("\n") + 1)
            shown = subprocess.check_output([tools.VG, "build", path, "--target", "native", "--dump-plan",
                                             "--out", Path(tmp) / "out"], encoding="utf8")
            self.assertIn("cannot reuse prefix: " + batch["reuse_rejected"], shown)

    def test_single_writer_chain(self):
        source = """Array<int> x(1); Array<int> y(1); Array<int> a(1);
gpu void calc() { parallel for (int i : range(1)) y[i] = x[i]+1; }
gpu void before() { parallel for (int i : range(1)) x[i] = a[i]+1; }
gpu void edit(int k) { parallel for (int i : range(1)) if (k>0) a[0] = k; }
cpu void main() {
    before(); print(x[0]); calc(); print(y[0]);
    edit(4); before(); print(x[0]); calc(); print(y[0]);
    edit(0); before(); print(x[0]); calc(); print(y[0]);
}"""
        program = parse(source)
        self.assertEqual(program.reuse["calc"].writers["before"], 2)
        self.assertFalse(program.fault)
        self.assertFalse(any(batch.owners for batch in program.plan))
        self.compare(source, [1, 2, 5, 6, 5, 6])

    def test_shadowed_parameter_and_borrow(self):
        source = SUMS + """cpu void change(Array<int>& x) { x[0] = 8; }
cpu void forward(Array<int>& q) { change(&q); }
cpu void main() { Array<int> z(4); first(); print(a[0]); forward(&z); first(); print(a[0]); }"""
        self.assertIn("first", parse(source).reuse)
        self.compare(source, [1, 1])
        borrowed = source.replace("forward(&z)", "forward(&x)")
        self.assertFalse(parse(borrowed).reuse)
        self.assertIn("writable borrow", parse(borrowed).reuse_rejected["first"])
        self.compare(borrowed, [1, 8])
