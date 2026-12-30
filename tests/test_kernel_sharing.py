"""Compute modules and pipelines can be shared without sharing bindings or dispatches."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import tools
from .gpu import GpuTest
from .programs import kernels, products
from .shaders import GROUP_SIZE, instructions


# Three scan levels, followed by two passes adding the carries.
G = GROUP_SIZE
N = G * (G + 1) + 1
SCAN = f"""
Array<int> a({N});
Array<int> b({N});
gpu void run() {{ b = scan(a); }}
cpu void main() {{
    a[0] = 2; a[{G-1}] = 3; a[{G*G}] = 11; a[{N-1}] = -1;
    run();
    print(b[{G}]); print(b[{G*G}]); print(b[{N-1}]);
}}
"""


class KernelTest(unittest.TestCase):
    def test_scans_and_carries(self):
        made = products(SCAN, fuse=False)
        self.assertEqual(kernels(made.plan), [("run", i) for i in (0, 1, 1, 3, 3)])
        self.assertEqual(set(made.shaders), {"0.comp", "1.comp", "3.comp"})
        self.assertEqual(made.plan.count("batch 1 -"), 5)

    def test_source_sites_are_part_of_the_module(self):
        source = """Array<int> x(257); Array<int> y(257);
gpu void run(int k) {
    parallel for (int i : range(257)) x[i] = 1 / (i - k);
    parallel for (int i : range(257)) y[i] = 1 / (i - k);
}
cpu void main() { run(300); print(x[5]); print(y[6]); }"""
        made = products(source, fuse=False)
        self.assertEqual(kernels(made.plan), [("run", 0), ("run", 1)])
        for i in (0, 1):
            lines = [args[1] for op, args in instructions(made.shaders[f"{i}.comp"]) if op == "Line"]
            self.assertIn(3 + i, lines)


class KernelGpuTest(GpuTest):
    def test_shared_pipelines(self):
        values, stats = self.run_program(SCAN, fuse=False)
        self.assertEqual(values, [5, 16, 15])
        self.assertEqual(stats["compute_pipelines"], 3)
        self.assertEqual(stats["dispatches"], 5)

    def test_plan_references(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            tools.emit(SCAN, out, fuse=False)
            plan = out / "plan.txt"
            text = plan.read_text(encoding="utf8")
            command = [tools.launcher("vulkan"), "--raw", ".", "--device", self.device, "--headless"]
            for invalid in ("=2", "=1x", "=0 =1"):
                with self.subTest(invalid=invalid):
                    plan.write_text(text.replace("=1", invalid), encoding="utf8")
                    run = tools.start(command, out)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(b"Invalid compute module reference", run.stdout)

            # Old plans have one module file per step and no references.
            for i, (_, module) in enumerate(kernels(text.splitlines())):
                if module != i:
                    (out / f"{i}.comp.spv").write_bytes((out / f"{module}.comp.spv").read_bytes())
            plan.write_text(text.replace(" =1", "").replace(" =3", ""), encoding="utf8")
            run = tools.start(command, out)
            run.check_returncode()
            self.assertIn(b"compute_pipelines=5", run.stdout)
            self.assertIn(b"dispatches=5", run.stdout)
