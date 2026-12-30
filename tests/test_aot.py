"""Placement, native code generation and the standalone C ABI."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from . import tools
from .programs import analyze, parse, products
from .shaders import host_calls, opcodes
from .test_app import build, run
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
        self.assertFalse(parse(INNER, target="vulkan").sites)
        # The sole call proves out.length() <= x.length(). A longer output still needs a check.
        shorter = INNER.replace("j<x.length()", "j<out.length()")
        self.assertFalse(parse(shorter, target="vulkan").sites)
        self.assertTrue(parse(shorter.replace("b(1)", "b(6)"), target="vulkan").sites)
        for old, new in (("j<x.length()", "j<n"),
                         ("++j", "--j"), ("j=0", "j=-1"), ("x[j]", "x[j+1]"),
                         ("s += x[j]*x[j];", "{ j=-1; s += x[j]; }")):
            with self.subTest(new=new):
                self.assertTrue(parse(INNER.replace(old, new), target="vulkan").sites)

    def test_sizes_in_an_entry_are_values(self):
        source = """gpu void pairs(Array<int>& a, int n) {
    int half = (n+1)/2;
    int work = a.length()/n*half;
    parallel for (int i : range(work)) a[i] = i/half;
}
cpu void main() { Array<int> a(6); pairs(&a,3); print(a[3]); }"""
        self.assertFalse({"vg_half", "vg_work"} & analyze(source).arrays.keys())
        for target in ("native", "vulkan"):
            self.assertEqual(sum(b.function == "pairs" for b in parse(source, target=target).plan), 1)

    def test_device_count_and_parallel_integer_sum(self):
        ir = parse(SUM)
        reductions = [i for i, b in enumerate(ir.plan)
                      if b.loops[0].op == "reduce" and b.loops[0].name == "sum"]
        self.assertEqual(len(reductions), 2)
        made = products(SUM)
        for i in reductions:
            self.assertIn("ControlBarrier", opcodes(made.shaders[f"{i}.comp"]))
        self.assertIn("domain", host_calls(made.host, "measure"))
        self.assertNotIn("length", host_calls(made.host, "measure"))


class NativeTest(unittest.TestCase):
    def test_examples(self):
        for name, expected in (("arrays",[84]), ("chain",[129,66]), ("cuda-samples/main",[7,3,14,32]),
                               ("micrograd/main",[36,33,.9033203125,.6265289])):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                exe = build(Path(folder), tools.example(name + ".vg"), "native")
                self.assertEqual([p.name for p in (exe.parent/"resources").iterdir()], [tools.PROGRAM])
                result = run(exe, "native", *["cubic"]*(name == "micrograd/main"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("VG native", result.stdout)
                values = [float(x) for x in result.stdout.splitlines() if not x.startswith("VG ")]
                self.assertEqual(len(values), len(expected))
                for a, b in zip(values, expected):
                    self.assertAlmostEqual(a, b, delta=1e-6)

    def test_damaged_code(self):
        with tempfile.TemporaryDirectory() as folder:
            tools.emit("cpu void main() { print(7); }", folder, target="native")
            path = Path(folder) / tools.PROGRAM
            code = path.read_bytes()
            command = [tools.launcher("native"), "--raw", folder]
            self.assertIn("7\n", subprocess.check_output(command, text=True))
            # A truncated loadable image can kill the process on first page fault. Use malformed headers.
            for data in (b"", code[:4], b"not a shared library"):
                with self.subTest(data=data):
                    path.unlink()
                    path.write_bytes(data)
                    result = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual((result.returncode, result.stdout), (1, ""))
                    self.assertIn("Cannot load", result.stderr)
                    self.assertIn(tools.PROGRAM, result.stderr)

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
