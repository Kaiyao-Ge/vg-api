"""Prebuilt launchers, the objects they load, and the C++ hosts of the reference target."""
from contextlib import redirect_stderr
import io
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import demo
import package
from .cases import each
from .test_app import APPLICATIONS, CLI, DEVICE, HAS_LLVM, build, run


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

    def test_unused_names_print_no_warning(self):
        """The author of the VG program cannot change the C++ code that g++ would complain about."""
        source = """struct P { int a; }; Array<int> a(4);
gpu int same(int i, int unread) { int z = i; z += 1; return i; }
gpu void run(int unread) { parallel for (int i : range(4)) { int k = 3; P p = P{i}; p.a = 3; a[i] = same(i,2); } }
cpu int one(int unread) { int k = 2; float x = 3; return 1; }
cpu void main() { bool b = true; b = false; string s = "s"; run(one(1)); print(a[1]); }"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unused.vg"
            path.write_text(source)
            result = subprocess.run([sys.executable, "-B", demo.__file__, path, "--target", "cpu-ref", "--out", folder],
                                    capture_output=True, text=True, env=os.environ | {"VG_BUILD_DIR": folder})
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertNotIn("warning", result.stdout)

    def test_builds_take_turns(self):
        """Two processes must never write the same launcher, application cache or output folder at once."""
        code = """
import os, shutil, sys, time, demo, vg
from pathlib import Path
def step(*args):
    for pause in (0.2, 0):
        with open(sys.argv[1], "a") as log: print(os.getpid(), file=log)
        time.sleep(pause)
demo.cmake = shutil.copy2 = os.replace = step
out = Path(sys.argv[1]).parent / "out"
def publish(): demo.publish({"a": demo.__file__}, out, "app")
def app():
    demo.publish = lambda *args: None
    vg.build(demo.EXAMPLES / "chain.vg", "cpu-ref", out, [])
"""
        # Each step writes two lines.
        cases = [("demo.build('cpu-ref')", 2), ("publish()", 2), ("app()", 3)]
        for call, steps in cases:
            with self.subTest(call), tempfile.TemporaryDirectory() as folder:
                log = Path(folder) / "log"
                jobs = [subprocess.Popen([sys.executable, "-c", code + call, log], cwd=demo.HERE,
                                         env=os.environ | {"VG_BUILD_DIR": folder}) for _ in range(3)]
                self.assertEqual([job.wait() for job in jobs], [0]*3)
                self.assertEqual([len(list(lines)) for _, lines in groupby(log.read_text().split())], [2*steps]*3)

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

    def test_launcher_is_older_than_any_of_its_sources(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "HERE", Path(folder)), \
                patch.object(demo, "LAUNCHERS", Path(folder)), \
                patch.object(demo, "build", side_effect=FileNotFoundError("cmake")):
            path = Path(folder) / ("native" + demo.EXE.suffix)
            path.touch()
            names = ("symbols.def", "app/CMakeLists.txt", "app/main.cpp")
            sources = [Path(folder) / "runtime" / name for name in names]
            for source in sources:
                source.parent.mkdir(parents=True, exist_ok=True)
                source.touch()
                os.utime(source, (0, 0))
            self.assertEqual(demo.launcher("native"), path)
            for source in sources:
                newer = path.stat().st_mtime + 10
                os.utime(source, (newer, newer))
                with self.subTest(source.name), self.assertRaisesRegex(ValueError, "missing or old"):
                    demo.launcher("native")
                os.utime(source, (0, 0))

    def test_a_source_saved_during_a_build_asks_for_another_one(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "HERE", Path(folder)), \
                patch.object(demo, "BUILD", Path(folder) / "build/vg"), \
                patch.object(demo, "LAUNCHERS", Path(folder) / "launchers"):
            source, built = Path(folder) / "runtime/main.cpp", []
            source.parent.mkdir()
            source.touch()

            def cmake(*args):
                if args[0] == "--build":
                    built.append(args[1])
                    (args[1] / ("application" + demo.EXE.suffix)).touch()
                    if len(built) == 1:
                        later = source.stat().st_mtime_ns + 10**9
                        os.utime(source, ns=(later, later))

            (Path(folder) / "build").mkdir()
            with patch.object(demo, "cmake", cmake):
                for count in (1, 2, 2):
                    demo.build.cache_clear()
                    demo.launcher("native")
                    self.assertEqual(len(built), count)
            demo.build.cache_clear()


    def test_a_source_saved_during_a_build_marks_no_host(self):
        """The commands name the host as a file. The folder of the checkout may have the same name."""
        lines = ["c++ -c /vg_host/vg_host.cpp -o CMakeFiles/vg_host.dir/vg_host.cpp.obj",
                 "c++ CMakeFiles/vg_host.dir/vg_host.cpp.obj -o vg_host" + demo.EXE.suffix]
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "HERE", Path(folder)), \
                patch.object(demo, "BUILD", Path(folder) / "build/vg"):
            source, texts, started = Path(folder) / "runtime/main.cpp", ["new", "new"], []
            source.parent.mkdir()
            source.write_text("old")
            demo.build_dir("cpu-ref").joinpath("CMakeFiles").mkdir(parents=True)

            def run(command, cwd, **_):
                started.append(command)
                (cwd / command.split()[-1]).touch()

            hosts = []
            with patch.object(demo, "build", lambda target: source.write_text(texts.pop())), \
                    patch.object(subprocess, "check_output", return_value="\n".join(lines)), \
                    patch.object(subprocess, "run", run):
                for _ in range(2):
                    demo.host_commands.cache_clear()
                    hosts.append(demo.host_executable(""))
            demo.host_commands.cache_clear()
            self.assertNotEqual(*hosts)
            own = started[1].split()[-1].removesuffix(demo.EXE.suffix)
            self.assertEqual(started[:2], [
                f"c++ -c /vg_host/{own}.cpp -o CMakeFiles/{own}.dir/{own}.cpp.obj",
                f"c++ CMakeFiles/{own}.dir/{own}.cpp.obj -o {own}{demo.EXE.suffix}"])


class RunnerTest(unittest.TestCase):
    def test_a_dying_program_is_named(self):
        for code, text in ((0xC0000005, "0xC0000005"), (-11, "-11"), (0, None), (1, None)):
            with self.subTest(code), redirect_stderr(io.StringIO()) as log:
                demo.explain(code)
                self.assertEqual(log.getvalue(), f"The program ended abnormally with code {text}\n" if text else "")
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as log, \
                patch.object(demo, "host_executable", return_value=sys.executable), \
                self.assertRaises(subprocess.CalledProcessError):
            demo.render("cpu void main() {}", Path(folder), "--unknown", target="cpu-ref")
        self.assertIn("ended abnormally with code 2", log.getvalue())

    def test_damaged_times_of_the_tests(self):
        """They are only a cache."""
        name = "test_build.HostBuildTest.test_launcher_is_older_than_any_of_its_sources"
        for text in ("", '{"a": 1'):
            with self.subTest(text), tempfile.TemporaryDirectory() as folder:
                times = Path(folder) / "test-times.json"
                times.write_text(text)
                result = subprocess.run([sys.executable, "-B", "-m", "tests", "-j", "1", name], cwd=demo.HERE,
                                        capture_output=True, text=True, env=os.environ | {"VG_BUILD_DIR": folder})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(list(json.loads(times.read_text())), ["tests." + name])
                self.assertEqual(list(Path(folder).glob("test-times*")), [times])

    def test_text_is_utf8(self):
        """In the sources and in the output, whatever the code page is. Editors may add a byte order mark."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "part.vg").write_text('cpu string part() { return "温度"; }', encoding="utf-8-sig")
            app = root / "app.vg"
            app.write_text('import "part.vg";\ncpu void main() { print(part()); print("中"); }', encoding="utf-8-sig")
            env = os.environ | {"PYTHONUTF8": "0", "PYTHONIOENCODING": "gbk"}
            for command in ([demo.HERE / "demo.py"], [demo.HERE / "vg.py", "run"]):
                with self.subTest(command[0].name):
                    result = subprocess.run([sys.executable, "-B", *command, app, "--target", "cpu-ref",
                                             "--out", root / "out"], capture_output=True, env=env)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines()[:2], ["温度".encode(), "中".encode()])

    @unittest.skipUnless("vulkan" in APPLICATIONS, "images need the Vulkan target")
    def test_the_output_folder_gets_only_the_image(self):
        """Programs that run at the same time must not read each other's files."""
        with tempfile.TemporaryDirectory() as folder:
            mine = [Path(folder) / name for name in ("app.o", "plan.txt", "globals.bin", "frame.rgba")]
            for path in mine:
                path.write_text("mine")
            result = subprocess.run([sys.executable, "-B", demo.HERE / "demo.py", "lanterns.vg", "--headless",
                                     "--device", DEVICE or "RTX", "--out", folder], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            image = Path(folder) / "lanterns.png"
            self.assertEqual(set(Path(folder).iterdir()), {*mine, image})
            self.assertTrue(image.read_bytes().startswith(b"\x89PNG"))
            self.assertEqual([path.read_text() for path in mine], ["mine"] * len(mine))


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

# The user's own hasWindow() is not the one in lib/system.vg, and argument() leaves the options of a program alone.
OWN = """
extern cpu int hasWindow();
extern cpu int argument();
cpu void main() { print(hasWindow() + argument()); }
"""
OWN_C = """#include "vg_native.h"
#include <stdlib.h>
int32_t vg_ext_hasWindow(vg_context* c, int32_t* r) { *r = 40; return 0; }
int32_t vg_ext_argument(vg_context* c, int32_t* r) { *r = 2; return 0; }
"""


def vg(command, source, target, out, *flags):
    return subprocess.run([*CLI, command, source, "--target", target, "--out", out, *flags],
                          capture_output=True, encoding="utf8", errors="replace")


class OutputTest(unittest.TestCase):
    @each(APPLICATIONS)
    def test_a_build_replaces_only_its_own_files(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out"
            for name, value in (("one", 11), ("two", 22), ("again/one", 33)):
                source = root / (name + ".vg")
                source.parent.mkdir(exist_ok=True)
                source.write_text(f"cpu void main() {{ print({value}); }}")
            one = out / ("one" + demo.EXE.suffix)

            def printed():
                return run(one, target).stdout.splitlines()

            result = vg("build", root / "one.vg", target, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            (out / "resources").mkdir(exist_ok=True)
            mine = [out / "mine.txt", out / "resources/mine.txt"]
            for path in mine:
                path.write_text("mine")
            before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
            result = vg("build", root / "two.vg", target, out)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(out), result.stderr)
            self.assertIn("--out", result.stderr)
            (root / "broken").mkdir()
            (root / "broken/one.vg").write_text("cpu void main() { print(x); }")
            self.assertNotEqual(vg("build", root / "broken/one.vg", target, out).returncode, 0)
            self.assertEqual({p: p.read_bytes() for p in out.rglob("*") if p.is_file()}, before)
            self.assertIn("11", printed())
            result = vg("build", root / "again/one.vg", target, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("33", printed())
            self.assertEqual([p.read_text() for p in mine], ["mine"] * 2)

    def test_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out"
            for name in "abc":
                (root / name).write_text(name)

            def publish(*names, owner="app"):
                demo.publish({name: root / name[-1] for name in names}, out, owner)

            def files():
                return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {demo.MANIFEST}

            publish("a", "sub/b")
            publish("a", "sub/c")
            self.assertEqual(files(), {"a", "sub/c"})
            (out / "sub/b").write_text("mine")
            for names, owner in ((("a", "sub/b"), "app"), (("a",), "other")):
                with self.assertRaisesRegex(ValueError, "Choose another"):
                    publish(*names, owner=owner)

            def contents():
                return {p.relative_to(out).as_posix(): p.read_text() for p in out.rglob("*") if p.is_file()}

            (root / "a").write_text("new")
            (out / "res").write_text("mine")
            (out / "folder/mine").mkdir(parents=True)
            (out / (demo.MANIFEST + ".new")).mkdir()
            (out / (demo.MANIFEST + ".new") / "notes.txt").write_text("mine")
            before = contents()
            for bad, error in (("res/b", ValueError), ("folder", ValueError), ("sub/missing", OSError)):
                with self.subTest(bad), self.assertRaises(error):
                    publish("a", bad)
                self.assertEqual(contents(), before)
            replace = os.replace

            def fail(source, target):
                if target == out / "sub/c":
                    raise PermissionError
                replace(source, target)

            with patch.object(os, "replace", fail), self.assertRaises(PermissionError):
                publish("a", "b", "sub/c", "sub/new/a")
            self.assertEqual(contents(), before | {"a": "new", "b": "b", demo.MANIFEST: "app\na\nsub/c\nb"})
            # A program that has just ended may still be in use for a moment.
            with patch.object(os, "replace", side_effect=[PermissionError, PermissionError, None]) as busy:
                demo.move("a", "b")
            self.assertEqual(busy.call_count, 3)
            (out / "sub/new").mkdir(exist_ok=True)
            (out / "sub/new/a").write_text("mine")
            publish("a", "sub/c")
            self.assertEqual(contents(), before | {"a": "new", "sub/new/a": "mine"})
            code = "import os, shutil, sys; from pathlib import Path; import demo\n" \
                   "shutil.copy2 = lambda source, target: (Path(target).write_text('half'), os._exit(3))\n" \
                   "demo.publish({'a': demo.__file__}, Path(sys.argv[1]), 'app')"
            before = contents()
            self.assertEqual(subprocess.run([sys.executable, "-c", code, out], cwd=demo.HERE).returncode, 3)
            self.assertEqual((out / demo.STAGE / "a").read_text(), "half")
            publish("a", "sub/c")
            self.assertEqual(contents(), before)
            self.assertFalse((out / demo.STAGE).exists())
            (out / demo.STAGE).mkdir()
            with self.assertRaisesRegex(ValueError, "Choose another"):
                publish("a")
            (out / demo.STAGE).rmdir()
            (out / demo.MANIFEST).unlink()
            with self.assertRaisesRegex(ValueError, "Choose another"):
                publish("a")

    def test_package(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*package.FILES, *(f"{name}/x/kept.vg" for name in package.FOLDERS), "lib/image.cpp",
                         "build/llvm/llvmlite/a.py", "build/launchers/native.exe", "lib/__pycache__/a.pyc"):
                (root / "vg" / name).parent.mkdir(parents=True, exist_ok=True)
                (root / "vg" / name).write_text(name)
            out = root / "out"
            (root / "python").mkdir()
            with patch.object(demo, "HERE", root / "vg"), patch.object(demo, "build"), \
                    patch.object(demo, "LAUNCHERS", root / "vg/build/launchers"), \
                    patch.object(package.sys, "base_prefix", str(root / "python")):
                for name in ("Lib", "DLLs"):
                    (root / "python" / name).mkdir()
                for name in ("python.exe", "LICENSE.txt"):
                    (root / "python" / name).touch()
                package.package(out)
                for name in ("vg.py", "lib/x/kept.vg", "build/launchers/native.exe", "runtime/symbols.def"):
                    self.assertEqual((out / name).read_text(), name)
                self.assertFalse((out / "lib/image.cpp").exists() or (out / "lib/__pycache__").exists())
                mine = [out / "mine.txt", out / "build/mine.txt"]
                for path in mine:
                    path.write_text("mine")
                (root / "vg/vg.py").write_text("newer")
                (root / "vg/lib/x/kept.vg").unlink()
                package.package(out)
                self.assertEqual((out / "vg.py").read_text(), "newer")
                self.assertFalse((out / "lib/x/kept.vg").exists())
                self.assertEqual([p.read_text() for p in mine], ["mine"] * 2)
                for bad in (root / "vg", root / "vg/lib/new", root):
                    with self.assertRaisesRegex(ValueError, "Choose another"):
                        package.package(bad)
                self.assertFalse((root / "vg/lib/new").exists())

    def test_a_package_has_no_reference_target(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "HERE", Path(folder)), \
                self.assertRaisesRegex(ValueError, "cpu-ref needs the VG source tree"):
            demo.cmake("--version")


class ExternTest(unittest.TestCase):
    @each(APPLICATIONS)
    def test_a_declaration_names_its_owner(self, target):
        """The runtime has functions of these names. They belong to lib/ only."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            own, library, hooks = root / "own.vg", root / "library.vg", root / "own.c"
            own.write_text(OWN)
            library.write_text(f'import "{(demo.LIB / "input.vg").as_posix()}";\n' +
                               "cpu void main() { print(windowWidth() + keyDown(65)); }")
            hooks.write_text(OWN_C)
            result = run(build(root, own, target, "--native", hooks), target, "--frames", "3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("42", result.stdout.splitlines())
            hooks.write_text(OWN_C.replace("*r = 40; return 0;", "_Exit(77);"))
            result = vg("run", own, target, root / "run", "--native", hooks)
            self.assertEqual(result.returncode, 77)
            self.assertIn("ended abnormally with code 77", result.stderr)
            hooks.write_text(OWN_C)
            result = vg("build", own, target, root / "none")
            self.assertIn("has no definition. Pass its C or C++ file with --native", result.stderr)
            self.assertFalse((root / "none").exists())
            shutil.rmtree(root / ("package-" + target))
            shutil.rmtree(root / ("detached " + target))
            result = run(build(root, library, target, "--native", hooks), target, "--size", "640x480")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("640", result.stdout.splitlines())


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

    def test_arguments_reach_the_program(self):
        with tempfile.TemporaryDirectory() as folder:
            source = f'import "{(demo.LIB / "system.vg").as_posix()}";\ncpu void main() {{ print(argument(0)); }}'
            exe = self.program(folder, "native", source)
            self.assertIn("--raw", run(exe, "native", "--raw", "photo").stdout.splitlines())

    def test_only_known_options(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "native", "cpu void main() { while (nextFrame()) print(7); }")
            self.assertEqual(run(exe, "native", "--frames", "5").stdout.splitlines().count("7"), 5)
            for options in (("--frames", "5abc"), ("--frames", "1.5"), ("--frames", "abc"), ("--frames", "0"),
                            ("--frames", "99999999999"), ("--bogus",), ("word",)):
                with self.subTest(options):
                    result = run(exe, "native", *options)
                    self.assertEqual(result.returncode, 1)
                    self.assertNotIn("7\n", result.stdout)
                    self.assertIn(options[-1], result.stderr)
                    self.assertIn("--frames expects" if options[1:] else "takes no argument", result.stderr)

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
