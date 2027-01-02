"""The same VG source and host must work without the Vulkan toolchain."""
from functools import cache
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import observe
from .programs import parse, products, text
from .test_access import CROP, STEP
from .test_app import APPLICATIONS, DEVICE, build, run
from .test_composition import RETURNS
from .test_domains import BASE, FILL, SUM, ZIP
from .test_modules import reference
from .test_values import ORDER, REGION

PLATE = tools.example("thermal/plate.vg")
DIGEST = "adce39497309f841dac98ce60a4210c4fbb2583cb2a18abd00cc52fbbb3366d0"  # Of the feedback and the last pictures.
LENGTH_ONLY = BASE + "cpu void main() {" + FILL + """
    choose(65); print(selected.length()); choose(0); print(selected.length());
}"""
FILTERED = tools.example("filter.vg").read_text(encoding="utf8")
ALIAS = STEP.replace("step(data, &other)", "step(data, &data)").replace("other[0]", "data[3]")


class TargetTest(unittest.TestCase):
    def test_compiler_targets(self):
        with self.assertRaisesRegex(ValueError, "The target is vulkan or native"):
            parse("cpu void main() {}", target="unknown")

    def test_count_only_has_no_element_storage(self):
        host = products(LENGTH_ONLY, target="native").host
        self.assertRegex(host, r'(%\S+) = call i8\* %"vg_prefix".*\n *store i8\* \1, i8\*\* %"g\.selected"')

    def test_logical_program_is_independent_of_the_target(self):
        cases = [(PLATE, ("measure", "advance"))]
        cases.extend((tools.example(n + ".vg"), ()) for n in ("filter", "scan", "reduce"))
        for path, entries in cases:
            logical, native = (text(path, place, exports=entries, target="native") for place in ("logical", "plan"))
            self.assertEqual(text(path, "logical", exports=entries), logical)
            self.assertNotRegex(logical, "vgFault|vgGroup|vgPartial|indirect|device_length|vgCount_|\nplan ")
            self.assertNotRegex(native, "vgGroup|vgPartial|indirect|device_length")
            self.assertRegex(native, "\nplan ")

    def test_only_reachable_graphics_require_a_graphics_target(self):
        with self.assertRaisesRegex(ValueError, "native.*display.*graphics"):
            parse(PLATE.read_text(encoding="utf8"), source_path=PLATE,
                  exports=["measure", "advance", "display"], target="native")

    def test_only_gpu_work_needs_a_gpu(self):
        loop = "Array<int> a(4); gpu void fill() { parallel for (int i : range(4)) a[i] = i; } cpu void main() { CALL }"
        for source, target in ((loop.replace("CALL", ""), "native"), (loop.replace("CALL", "fill();"), "vulkan"),
                               ("gpu float half(float x) { return x/2; } cpu void main() { print(half(3)); }", "native"),
                               ("cpu void main() { Image<vec4> c(4,4); clear(c,vec4(1)); }", "vulkan"),
                               ("struct V { vec4 at; }; cpu void main() { Array<V> v(3); Mesh<V> m = mesh(v); }", "vulkan"),
                               ("cpu void main() { while (nextFrame()) print(seconds()); }", "native")):
            with self.subTest(source):
                self.assertEqual(parse(source).target, target)
        module = parse("cpu int one() { return 1; }", exports=["one"])
        self.assertEqual(module.target, "vulkan")  # The target of the runtime that the project has built.

    def test_unsupported_gpu_types(self):
        for kind, value in (("ivec2", "vec2(ivec2(i,2)).x"), ("mat4", "mat4(vec4(i),vec4(2),vec4(3),vec4(4)).x.x")):
            source = """Array<float> a(4);
gpu void fill() { parallel for (int i : range(4)) a[i] = VALUE; }
cpu void main() { fill(); print(a[0]); }""".replace("VALUE", value)
            with self.subTest(kind), self.assertRaisesRegex(ValueError, f"E0102.*native: main uses unsupported type {kind}"):
                parse(source, target="native")


class ComputeTest(unittest.TestCase):
    def test_vector_rows_are_values(self):
        source = """gpu void change(Array<vec3>& row) {
    parallel for (int i : range(row.length())) row[i].yx = row[i].xy;
}
cpu void main() {
    Array<vec3,2> grid(3,5);
    grid[1,4] = vec3(1,2,3);
    grid[2,0] = vec3(7,8,9);
    Array<vec3> saved = grid[1];
    change(&grid[1]);
    print(saved[4].x); print(grid[1,4].x); print(grid[1,4].y); print(grid[1,4].z); print(grid[2,0].x);
}"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {}), ([1,2,1,3,7], None))

    def test_portable_scalar_math(self):
        source = """
gpu void math(Array<float>& a) {
    parallel for (int i : range(a.length())) {
        float x = a[i];
        a[i] = floor(exp(x)) + abs(x) + sqrt(x*x);
    }
}
cpu void main(){
    Array<float> a(3);
    a[0] = -1.5; a[1] = 1.0;
    math(&a);
    print(int(a[0])); print(int(a[1])); print(int(a[2])); print(int(abs(-2.5)));
}
"""
        self.assertEqual(observe(source, "native", {}), ([3, 4, 1, 2], None))

    @each({"arrays": [84], "chain": [129, 66], "graph": [32], "scan": [1, 2080, 2145, 8515],
           "reduce": [12299, 3, 8202]})
    def test_fixed_arrays_and_compound_updates(self, example, *values):
        source = tools.example(example + ".vg").read_text(encoding="utf8")
        self.assertEqual(observe(source, "native", {}), (list(values), None))

    @each({"lengths": (LENGTH_ONLY, [65, 0]), "snapshots": (ORDER.replace("CALL", "show(total, change());"), [307]),
           "region": (REGION, [17, 1, 0]), "returns": (RETURNS, [108, 1, 2, 2]), "zip": (ZIP, [65, 2147, 3, 8, 0]),
           "sums": (SUM, [n*(n+1)//2 for n in [130, 0, 1, 63, 64, 65, 129, 130, 129]]),
           "filter": (FILTERED, [87, 259]), "filter without fusion": (FILTERED, [87, 259], False)})
    def test_dynamic_lengths_snapshots_empty_and_partial_groups(self, name, source, expected, fuse=True):
        self.assertEqual(observe(source, "native", {"fuse": fuse}), (expected, None))

    @each({"crop": (CROP, [11]), "same place": (ALIAS.replace("BODY", "dst[i] = src[i]+1;"), [92]),
           "neighbour": (ALIAS.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;"), [0]),
           "outside": (STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];"), [], "E0201")})
    def test_same_bounds_and_parallel_contract(self, name, source, expected, error=None):
        self.assertEqual(observe(source, "native", {}), (expected, error))


@cache
def applications(target):
    """The C++ host and the standalone program for the same simulation. Each process builds them once."""
    folder = tempfile.TemporaryDirectory()  # Deleted when the process ends.
    root = Path(folder.name)
    without = ["-DVulkan_INCLUDE_DIR=OFF"]*(target != "vulkan")  # As on a computer without the SDK.
    targets = "thermal_compute" + " thermal"*(target == "vulkan")  # test_modules.py runs the second one.
    tools.cmake(PLATE.parent, root/"build", targets, "-DVG_TARGET="+target, *without)
    host = [root / "build" / ("thermal_compute" + tools.EXE)] + (["--device", DEVICE] if target == "vulkan" else [])
    return folder, host, build(root, PLATE.with_name("main.vg"), target)


class ThermalComputeTest(unittest.TestCase):
    photos = tools.HERE / "assets/views.png", tools.HERE / "assets/coffee.png"
    files = "feedback.csv", "views.pgm", "coffee.pgm"

    def simulate(self, target, out, frames, *images):
        """Let both programs write the same files."""
        _, host, standalone = applications(target)
        flags = "--frames", str(frames), "--out"
        old = subprocess.run([*host, *images, *flags, out/"host"], capture_output=True, text=True)
        new = run(standalone, target, *images, *flags, out/"VG 输出")
        for p in (old, new):
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotRegex(p.stdout + p.stderr, "VUID-|SYNC-HAZARD|Validation Error")
        return old.stderr

    @each(APPLICATIONS)
    def test_external_host(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = {}
            for w, h in ((1, 1), (7, 3), (129, 65)):
                pixels = [(i*37+4)%256 for i in range(w*h)]
                path = root / f"{w}x{h}.png"
                tools.save_png(path, w, h, b"".join(bytes((v,v,v,255)) for v in pixels))
                expected = reference(w, h, pixels, 5)
                images[path] = f"P5\n{w} {h}\n65535\n".encode() + struct.pack(f">{w*h}H", *expected)
            self.simulate(target, root, 5, *images)
            # Compare every byte, including every intermediate feedback decision.
            for path, expected in images.items():
                for out in ("host", "VG 输出"):
                    self.assertEqual((root/out/(path.stem+".pgm")).read_bytes(), expected)
            log = self.simulate(target, root, 42, *self.photos)
            self.assertIn({"native": "frames=84", "vulkan": "dispatches=252"}[target], log)
            trace = (root/"host/feedback.csv").read_text()
            lines = trace.splitlines()
            self.assertEqual((len(lines), lines[42], lines[-1]), (85, "1,42,22674,44866", "2,42,20081,42664"))
            # Both targets draw the same pictures.
            pictures = [(root/"host"/name).read_bytes() for name in self.files[1:]]
            self.assertEqual(hashlib.sha256(b"".join([trace.encode(), *pictures])).hexdigest(), DIGEST)
            for name in self.files:
                self.assertTrue((root/"VG 输出"/name).read_bytes() == (root/"host"/name).read_bytes(),
                                f"{name} differs between VG and C++ on {target}")
            *_, standalone = applications(target)
            p = run(standalone, target, "--frames", "0", *images)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("positive frame count", p.stderr)
            self.assertIn("simulation.vg:", p.stderr)
            p = run(standalone, target, "missing.png", "--out", root)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("missing.png", p.stderr)
            self.assertIn("VG E0301", p.stderr)

    @each({f"{target} from {first}": (target, first) for target in APPLICATIONS for first in range(1, 42, 4)})
    @unittest.skipUnless("VG_TEST_ALL_FRAMES" in os.environ, "set VG_TEST_ALL_FRAMES")
    def test_every_frame(self, name, target, first):
        """Stop both applications after each frame and compare their temperature fields. Neither needs extra output."""
        with tempfile.TemporaryDirectory() as folder:
            for frame in range(first, min(first+4, 42)):
                self.simulate(target, Path(folder), frame, *self.photos)
                for file in self.files:
                    host, standalone = ((Path(folder)/out/file).read_bytes() for out in ("host", "VG 输出"))
                    self.assertTrue(host == standalone, f"{target} frame {frame} differs in {file}")
