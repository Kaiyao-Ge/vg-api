"""The same VG source and host must work without the Vulkan toolchain."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import demo
from compiler import frontend
from .test_access import CROP, STEP
from .test_composition import RETURNS
from .test_domains import BASE, FILL, SUM, ZIP
from .test_modules import reference
from .test_values import ORDER, REGION

PLATE = demo.EXAMPLES / "thermal/plate.vg"
LENGTH_ONLY = BASE + "cpu void main() {" + FILL + """
    choose(65); print(selected.length()); choose(0); print(selected.length());
}"""
TARGETS = ("cpu-ref", "cuda") if os.environ.get("VG_TEST_CUDA") else ("cpu-ref",)


class TargetTest(unittest.TestCase):
    def test_count_only_has_no_element_storage(self):
        for target in ("cpu-ref", "cuda"):
            host = demo.lower(LENGTH_ONLY, target=target)[-1]
            self.assertNotRegex(host, r"v_selected = .*vg\.array")

    def test_logical_program_is_independent_of_target_order(self):
        cases = [(PLATE, ("measure", "advance"))]
        cases.extend((demo.EXAMPLES / (n + ".vg"), ()) for n in ("filter", "scan", "reduce"))
        for path, entries in cases:
            ir = frontend.analyze(path.read_text(encoding="utf8"), source_path=path, exports=entries)
            before = ir.dump()
            self.assertNotRegex(before, "vgFault|vgGroup|vgPartial|indirect|device_length|vgCount_")
            self.assertFalse(ir.plan)
            for target in ("vulkan", "cuda", "cpu-ref", "vulkan"):
                backend = frontend.specialize(ir, target)
                self.assertEqual(ir.dump(), before)
                self.assertTrue(backend.plan)
                if target != "vulkan":
                    self.assertNotRegex(backend.dump(), "vgGroup|vgPartial|indirect|device_length")
            if entries:
                self.assertFalse(ir.graphics)

    def test_only_reachable_graphics_require_a_graphics_target(self):
        for target in ("cpu-ref", "cuda"):
            with self.assertRaisesRegex(ValueError, target + ".*display.*graphics"):
                frontend.parse(PLATE.read_text(encoding="utf8"), source_path=PLATE,
                               exports=["measure", "advance", "display"], target=target)


class ComputeTest(unittest.TestCase):
    def run_vg(self, source, expected=None, *, error=None, flags=()):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.vg"
            path.write_text(source, encoding="utf8")
            for target in TARGETS:
                with self.subTest(target=target):
                    out = Path(tmp) / target
                    p = subprocess.run([sys.executable, "-B", demo.__file__, path, "--target", target,
                                        "--out", out, *flags], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
                    if error:
                        self.assertNotEqual(p.returncode, 0, p.stdout)
                        self.assertRegex(p.stdout, error)
                        continue
                    self.assertEqual(p.returncode, 0, p.stdout)
                    self.assertIn("CUDA:" if target == "cuda" else "VG cpu-ref", p.stdout)
                    self.assertNotIn("Vulkan:", p.stdout)
                    self.assertEqual([int(x) for x in p.stdout.splitlines() if x.lstrip("-").isdigit()],
                                     expected, p.stdout)
                    self.assertFalse(list(out.glob("*.spv")))
                    self.assertFalse((out/"plan.txt").exists())
                    self.assertEqual((out/"kernels.ptx").exists(), target == "cuda")

    def test_portable_scalar_math(self):
        self.run_vg("""
gpu void math(Array<float> a) {
    parallel for (int i : range(a.length())) {
        float x = a[i];
        a[i] = floor(exp(x)) + abs(x) + sqrt(x*x);
    }
}
cpu void main(){
    Array<float> a(3);
    a[0] = -1.5; a[1] = 1.0;
    math(a);
    print(int(a[0])); print(int(a[1])); print(int(a[2])); print(int(abs(-2.5)));
}
""", [3, 4, 1, 2])

    def test_fixed_arrays_and_compound_updates(self):
        for example, values in [("arrays", [84]), ("chain", [129, 66]), ("graph", [32]),
                                ("scan", [1, 2080, 2145, 8515]), ("reduce", [12299, 3, 8202])]:
            self.run_vg((demo.EXAMPLES / (example + ".vg")).read_text(encoding="utf8"), values)

    def test_dynamic_lengths_snapshots_empty_and_partial_groups(self):
        self.run_vg(LENGTH_ONLY, [65, 0])
        self.run_vg(ORDER.replace("CALL", "show(total, change());"), [307])
        self.run_vg(REGION, [17, 1, 0])
        self.run_vg(RETURNS, [108, 1, 2, 2])
        self.run_vg(ZIP, [65, 2147, 3, 8, 0])
        self.run_vg(SUM, [n*(n+1)//2 for n in [130, 0, 1, 63, 64, 65, 129, 130, 129]])
        src = (demo.EXAMPLES / "filter.vg").read_text(encoding="utf8").replace(
            "    run();", "    run(); print(transformed.length()); print(transformed[86]);")
        for flags in ((), ("--no-fuse",)):
            self.run_vg(src, [87, 259], flags=flags)

    def test_same_bounds_and_parallel_contract(self):
        self.run_vg(CROP, [11])
        alias = STEP.replace("step(data, other)", "step(data, data)").replace("other[0]", "data[3]")
        self.run_vg(alias.replace("BODY", "dst[i] = src[i]+1;"), [92])
        self.run_vg(alias.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;"), error="parallel access conflict")
        self.run_vg(STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];"), error="out of bounds")


class ThermalComputeTest(unittest.TestCase):
    def test_external_host(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = {}
            for w, h in ((1, 1), (7, 3), (129, 65)):
                pixels = [(i*37+4)%256 for i in range(w*h)]
                path = root / f"{w}x{h}.png"
                demo.save_png(path, w, h, b"".join(bytes((v,v,v,255)) for v in pixels))
                expected = reference(w, h, pixels, 5)
                images[path] = f"P5\n{w} {h}\n65535\n".encode() + struct.pack(f">{w*h}H", *expected)
            # Compare every byte, including every intermediate feedback decision.
            baseline = None
            device = os.environ.get("VG_TEST_VULKAN")
            for target in TARGETS + (("vulkan",) if device else ()):
                build = root / target
                subprocess.run(["cmake", "-S", PLATE.parent, "-B", build, "-G", "Ninja",
                                "-DCMAKE_BUILD_TYPE=Release", "-DVG_TARGET="+target,
                                f"-DPython3_EXECUTABLE={sys.executable}"], check=True)
                if target != "vulkan":
                    self.assertNotIn("Vulkan_LIBRARY:", (build/"CMakeCache.txt").read_text(encoding="utf8"))
                subprocess.run(["cmake", "--build", build, "--target", "thermal_compute"], check=True)
                app = build / ("thermal_compute" + demo.EXE.suffix)
                args = [app, "--out", build]
                if target == "vulkan":
                    args += ["--device", device]
                subprocess.run([*args, *images, "--frames", "5"], check=True)
                for path, expected in images.items():
                    self.assertEqual((build / (path.stem+".pgm")).read_bytes(), expected)
                assets = demo.HERE / "assets"
                result = subprocess.run([*args, assets/"views.png", assets/"coffee.png", "--frames", "42"],
                                        capture_output=True, text=True, check=True)
                self.assertNotRegex(result.stdout + result.stderr, "VUID-|SYNC-HAZARD|Validation Error")
                counter = {"cpu-ref": "frames=84", "cuda": "kernels=336", "vulkan": "dispatches=336"}
                self.assertIn(counter[target], result.stdout)
                trace = (build/"feedback.csv").read_text().splitlines()
                self.assertEqual(len(trace), 85)
                self.assertEqual(trace[42], "1,42,22674,44866")
                self.assertEqual(trace[-1], "2,42,20081,42664")
                files = ["feedback.csv", "views.pgm", "coffee.pgm"]
                if baseline is None:
                    baseline = build
                for name in files:
                    self.assertTrue((build/name).read_bytes() == (baseline/name).read_bytes(),
                                    f"{name} differs for {target}")
                from .test_app import build as package, run
                standalone = package(root, PLATE.with_name("main.vg"), target)
                for inputs, count in [([assets/"views.png", assets/"coffee.png"], "42"), (images, "5")]:
                    out = build / "VG 输出"
                    p = run(standalone, target, *inputs, "--frames", count, "--out", out)
                    self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                    self.assertNotRegex(p.stdout + p.stderr, "VUID-|SYNC-HAZARD|Validation Error")
                    if count == "42":
                        for name in files:
                            self.assertTrue((out/name).read_bytes() == (build/name).read_bytes(),
                                            f"{name} differs between VG and C++ on {target}")
                    else:
                        for path, expected in images.items():
                            self.assertEqual((out/(path.stem+".pgm")).read_bytes(), expected)
                p = run(standalone, target, "--frames", "0", *images)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("positive frame count", p.stderr)
                self.assertIn("simulation.vg:", p.stderr)
                p = run(standalone, target, "missing.png", "--out", out)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("missing.png", p.stderr)
                self.assertIn("VG E0301", p.stderr)
                if os.environ.get("VG_TEST_ALL_FRAMES"):
                    # Neither application needs instrumentation. Stopping after each
                    # prefix exposes the complete temperature field of that frame.
                    reference_dir = build / "prefix"
                    for frame in range(1, 42):
                        inputs = [assets/"views.png", assets/"coffee.png", "--frames", str(frame)]
                        old = subprocess.run([app, "--out", reference_dir, *args[3:], *inputs],
                                             capture_output=True, text=True, check=True)
                        p = run(standalone, target, *inputs, "--out", out)
                        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                        self.assertNotRegex(old.stdout + old.stderr + p.stdout + p.stderr,
                                            "VUID-|SYNC-HAZARD|Validation Error")
                        for name in files:
                            self.assertTrue((out/name).read_bytes() == (reference_dir/name).read_bytes(),
                                            f"{target} frame {frame} differs in {name}")
                    print(target, "all 84 frames match (feedback and every temperature)", flush=True)
