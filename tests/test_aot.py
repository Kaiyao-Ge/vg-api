"""Placement, native code generation and the standalone C ABI."""
from pathlib import Path
import tempfile
import unittest

import demo
from compiler.frontend import analyze, specialize
from .shaders import host_calls, opcodes
from .test_app import HAS_LLVM, build, run
from .test_domains import SUM


INNER = """
float total = 0;
gpu void squares(Array<float> x, Array<float>& out, int n) {
    parallel for (int i:range(out.length())) {
        float s = 0.0;
        for (int j=0; j<x.length(); ++j) s += x[j]*x[j];
        out[i] = s;
    }
    total = dot(x,x);
}
cpu void main() {
    Array<float> a(5); Array<float> b(1);
    a[4]=3; squares(a,&b,5); print(b[0]); print(total);
}
"""


class PlanTest(unittest.TestCase):
    def test_nested_loop_proves_only_its_own_range(self):
        self.assertFalse(demo.parse(INNER, target="vulkan").sites)
        for old, new in (("j<x.length()", "j<n"), ("j<x.length()", "j<out.length()"),
                         ("++j", "--j"), ("j=0", "j=-1"), ("x[j]", "x[j+1]"),
                         ("s += x[j]*x[j];", "{ j=-1; s += x[j]; }")):
            with self.subTest(new=new):
                self.assertTrue(demo.parse(INNER.replace(old, new), target="vulkan").sites)

    def test_matrix_sizes_are_values(self):
        path = demo.HERE / "tests/ports/measure.vg"
        ir = analyze(path.read_text(), source_path=path)
        self.assertFalse({"vg_pairs", "vg_work"} & ir.arrays.keys())
        for target in ("cpu-ref", "vulkan"):
            plan = specialize(ir, target)
            self.assertEqual(sum(b.function == "matrixPair" for b in plan.plan), 1)

    def test_device_count_and_parallel_integer_sum(self):
        ir = demo.parse(SUM, target="vulkan")
        reductions = [i for i, b in enumerate(ir.plan)
                      if b.loops[0].op == "reduce" and b.loops[0].name == "sum"]
        self.assertEqual(len(reductions), 2)
        _, shaders, _, _, host = demo.codegen.lower(ir)
        for i in reductions:
            self.assertIn("ControlBarrier", opcodes(shaders[f"{i}.comp"]))
        self.assertIn("domain", host_calls(host, "measure"))
        self.assertNotIn("length", host_calls(host, "measure"))


@unittest.skipUnless(HAS_LLVM, "requires llvmlite")
class NativeTest(unittest.TestCase):
    def test_examples(self):
        for name, expected in (("arrays",[84]), ("chain",[129,66]), ("cuda-samples/main",[7,3,14,32,32]),
                               ("micrograd/main",[36,33,.9033203125,.6265289])):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                exe = build(Path(folder), demo.EXAMPLES/(name+".vg"), "native")
                self.assertEqual([p.name for p in (exe.parent/"resources").iterdir()], ["app.o"])
                result = run(exe, "native", *["cubic"]*(name == "micrograd/main"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("VG native", result.stdout)
                values = [float(x) for x in result.stdout.splitlines() if not x.startswith("VG ")]
                self.assertEqual(len(values), len(expected))
                for a, b in zip(values, expected):
                    self.assertAlmostEqual(a, b, delta=1e-6)

    def test_dynamic_sum_and_fault(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"check.vg"
            p.write_text(SUM.replace("print(history[i]);",
                                     "print(history[i]); int bad=9; print(history[bad]);"))
            result = run(build(Path(folder), p, "native"), "native")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("E0201", result.stderr)
            self.assertIn("check.vg:", result.stderr)
            self.assertEqual([int(x) for x in result.stdout.splitlines() if x.isdigit()],
                             [n*(n+1)//2 for n in [130,0,1,63,64,65,129,130,129]])
