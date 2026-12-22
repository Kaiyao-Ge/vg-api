"""Placement, native code generation and the standalone C ABI."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import demo
from compiler.frontend import analyze, specialize
from .test_app import build, run
from .test_domains import SUM


class PlanTest(unittest.TestCase):
    def test_matrix_sizes_are_values(self):
        path = demo.HERE / "tests/ports/measure.vg"
        ir = analyze(path.read_text(), source_path=path)
        self.assertFalse({"vg_pairs", "vg_work"} & ir.arrays.keys())
        for target in ("cpu-ref", "vulkan", "cuda"):
            plan = specialize(ir, target)
            self.assertEqual(sum(b.function == "matrixPair" for b in plan.plan), 1)

    def test_device_count_and_parallel_integer_sum(self):
        ir = demo.parse(SUM, target="cuda")
        self.assertEqual(sum(b.loops[0].name == "warp_sum" for b in ir.plan), 2)
        _, sources, _, _, host = demo.codegen.lower(ir)
        self.assertIn("__shfl_down_sync", sources["kernels.cu"])
        self.assertNotIn("vg.length(v_x)", host)


NATIVE = ("native", "native-cuda") if os.environ.get("VG_TEST_CUDA") else ("native",)


@unittest.skipUnless(importlib.util.find_spec("llvmlite") or (demo.HERE/"build/llvm/llvmlite").exists(),
                     "requires llvmlite")
class NativeTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VG_TEST_CUDA"), "requires CUDA")
    def test_only_observed_path_moves_data(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_TRACE="1"):
            root = Path(folder)
            path = root / "mixed.vg"
            path.write_text(f'import "{(demo.HERE/"lib/system.vg").as_posix()}";\n' + """
cpu Array<float> make() { Array<float> x(4); x[0]=3; return x; }
gpu void twice(Array<float> a) {
    parallel for (int i:range(a.length())) a[i] *= 2;
}
cpu void main() {
    Array<float> a=make();
    Array<float> b=a;
    if (argumentCount()>0) {
        string path=argument(0);
        if (a[0]>0) path=path+".bin";
        twice(b);
        writeFloats(path,a);
    }
    print(a[0]);
}
""")
            exe = build(root, path, "native-cuda")
            cpu = run(exe, "native-cuda")
            self.assertEqual(cpu.returncode, 0, cpu.stderr)
            self.assertIn("device_allocations=0 uploads=0 bytes=0 downloads=0",cpu.stderr)
            gpu = run(exe, "native-cuda", root/"result")
            self.assertEqual(gpu.returncode, 0, gpu.stderr)
            self.assertIn("uploads=1 bytes=16",gpu.stderr)
            self.assertIn("6\n",gpu.stdout)
            self.assertEqual((root/"result.bin").read_bytes(), b"\x00\x00\xc0\x40"+bytes(12))

    def test_examples(self):
        for target in NATIVE:
            for name, expected in (("arrays",[84]), ("chain",[129,66]), ("cuda-samples/main",[7,3,14,32]),
                                   ("micrograd/main",[36,33,.9033203125,.6265289])):
                with self.subTest(target=target, name=name), tempfile.TemporaryDirectory() as folder:
                    exe = build(Path(folder), demo.EXAMPLES/(name+".vg"), target)
                    self.assertEqual(list(exe.parent.iterdir()), [exe])
                    result = run(exe, target, "cubic")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    values = [float(x) for x in result.stdout.splitlines() if not x.startswith(("VG ", "CUDA:"))]
                    self.assertEqual(len(values), len(expected))
                    for a, b in zip(values, expected):
                        self.assertAlmostEqual(a, b, delta=1e-6)

    def test_dynamic_sum_and_fault(self):
        for target in NATIVE:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                p = Path(folder)/"check.vg"
                p.write_text(SUM.replace("print(history[i]);",
                                         "print(history[i]); int bad=9; print(history[bad]);"))
                result = run(build(Path(folder), p, target), target)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("E0201", result.stderr)
                self.assertIn("check.vg:", result.stderr)
                self.assertEqual([int(x) for x in result.stdout.splitlines() if x.isdigit()],
                                 [n*(n+1)//2 for n in [130,0,1,63,64,65,129,130,129]])
