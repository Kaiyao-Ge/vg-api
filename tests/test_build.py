"""Prebuilt launchers, the objects they load, and the C++ hosts of the reference target."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import demo
from .test_app import APPLICATIONS, CLI, HAS_LLVM, build, run


class HostBuildTest(unittest.TestCase):
    def test_switching_programs_preserves_both_native_builds(self):
        demo.build("cpu-ref")
        a, b = [(demo.EXAMPLES / name).read_text(encoding="utf-8")
                for name in ("arrays.vg", "chain.vg")]

        def executable(source):
            return demo.host_executable(demo.lower(source, target="cpu-ref")[-1])

        first = executable(a)
        stamp = first.stat().st_mtime_ns
        second = executable(b)
        self.assertNotEqual(first, second)
        self.assertTrue(second.is_file())
        self.assertEqual(executable(a), first)
        self.assertEqual(first.stat().st_mtime_ns, stamp)

    def test_missing_launcher_names_what_is_needed(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "LAUNCHERS", Path(folder)), \
                patch.object(demo, "cmake", side_effect=FileNotFoundError("cmake")):
            path = Path(folder) / ("native" + demo.EXE.suffix)
            for old in (False, True):
                demo.build.cache_clear()
                if old:
                    path.touch()
                    self.assertEqual(demo.launcher("native"), path)
                    os.utime(path, (0, 0))
                with self.assertRaisesRegex(ValueError, "native.*is missing or old. Building it needs CMake"):
                    demo.launcher("native")


WALK = """
cpu void main() {
    Array<int> a(40000);
    int at = 3;
    for (int i = at; i < a.length(); ++i) a[i] = i;
    int total = 0;
    for (int i = 0; i < a.length(); ++i) total += a[i] % 7;
    print(total);
    print(a[2]);
    print(a[39999]);
    for (int i = 39998; i < 40002; ++i) print(a[i]);
}
""".replace("a[i] % 7", "a[i] - a[i] / 7 * 7")

MATH = """
cpu void main() {
    vec3 a = vec3(1, 2, 3);
    vec3 b = cross(a, vec3(0, 1, 0));
    print(b.x);
    print(b.z);
    print(dot(a, b.zyx));
    print(length(vec2(3, 4)));
    print(normalize(vec3(0, 0, 2)).z);
    vec4 c = mix(vec4(a, 1), vec4(3.0), 0.5);
    print(c.y + c.w);
    print(fract(2.75) + mod(-1.0, 4.0));
    print(smoothstep(0.0, 2.0, 1.0) + step(1.0, 0.5));
    print(max(a, vec3(2.0)).x * min(a.x, a.z));
}
"""


@unittest.skipUnless(HAS_LLVM, "requires llvmlite")
class LauncherTest(unittest.TestCase):
    targets = [t for t in APPLICATIONS if t != "cpu-ref"]

    def program(self, folder, target, text):
        source = Path(folder) / f"{target} 程序.vg"
        source.write_text(text, encoding="utf8")
        return build(Path(folder), source, target)

    def values(self, text, targets):
        for target in targets:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                result = run(self.program(folder, target, text), target)
                lines = [x for x in result.stdout.splitlines() if x.lstrip("-").replace(".", "", 1).isdigit()]
                yield result, [float(x) for x in lines]

    def test_loops_over_whole_arrays(self):
        for result, values in self.values(WALK, self.targets):
            self.assertEqual(values, [119992, 0, 39999, 39998, 39999])
            self.assertIn("VG E0201", result.stderr)
            self.assertIn("(index 40000, length 40000)", result.stderr)

    @unittest.skipUnless("vulkan" in APPLICATIONS, "vectors need the Vulkan target")
    def test_vector_math(self):
        for result, values in self.values(MATH, ["vulkan"]):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values, [-3, 1, -8, 5, 1, 4.5, 3.75, .5, 2])

    def test_object_and_launcher_agree(self):
        ir = demo.parse("cpu void main() { print(1); }", target="cpu-ref")
        demo.compile_object(ir)  # Finds the bundled llvmlite.
        from compiler import aot
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "native", "cpu void main() { print(1); }")
            newer = Path(folder) / "symbols.def"
            newer.write_text(aot.SYMBOLS.read_text().replace("VG_ABI ", "VG_ABI 9"))
            code = exe.parent / "resources/app.o"
            with patch.object(aot, "SYMBOLS", newer):
                code.write_bytes(demo.compile_object(ir))
            self.assertIn("different VG versions", run(exe, "native").stderr)
            newer.write_text(aot.SYMBOLS.read_text().replace("VG(vg_print_i32)", ""))
            with patch.object(aot, "SYMBOLS", newer), \
                    self.assertRaisesRegex(ValueError, "does not provide vg_print_i32"):
                demo.compile_object(ir)
            code.write_bytes(demo.compile_object(ir).replace(b"vg_print_i32", b"vg_print_old"))
            self.assertIn("different VG versions", run(exe, "native").stderr)
            code.unlink()
            self.assertIn("Cannot read the application code", run(exe, "native").stderr)

    def test_output_folder(self):
        """Every argument reaches the program, and a folder of the user is not replaced."""
        with tempfile.TemporaryDirectory() as folder:
            source = f'import "{(demo.LIB / "system.vg").as_posix()}";\ncpu void main() {{ print(argument(0)); }}'
            exe = self.program(folder, "native", source)
            self.assertIn("--raw", run(exe, "native", "--raw", "photo").stdout.splitlines())
            photo = Path(folder) / "package-native/resources/photo.txt"
            shutil.rmtree(photo.parent)
            photo.parent.mkdir()
            photo.write_text("mine")
            with self.assertRaises(subprocess.CalledProcessError):
                self.program(folder, "native", source)
            self.assertEqual(photo.read_text(), "mine")

    def test_missing_definition(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "app.vg"
            source.write_text("extern cpu int answer(); cpu void main() { print(answer()); }")
            result = subprocess.run([*CLI, "build", source, "--target", "native", "--out", folder],
                                    capture_output=True, encoding="utf8")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("extern cpu answer has no definition", result.stderr)
            other = Path(folder) / "other.c"
            other.write_text("int unrelated;")
            result = subprocess.run([*CLI, "build", source, "--target", "native", "--out", folder, "--native", other],
                                    capture_output=True, encoding="utf8", errors="replace")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("vg_ext_answer", result.stderr)

    def test_no_build_tools_are_started(self):
        demo.launcher("native")
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, PATH="")
            command = [*CLI, "run", demo.EXAMPLES / "chain.vg", "--target", "native", "--out", folder]
            result = subprocess.run(command, capture_output=True, encoding="utf8", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("129", result.stdout.splitlines())
