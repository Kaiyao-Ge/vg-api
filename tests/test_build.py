"""Prebuilt launchers, the libraries they load and the folders of finished programs."""
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from . import tools
from .cases import each
from .differential import launched
from .test_app import APPLICATIONS, DEVICE, build, run

run = partial(run, timeout=60)
execute = partial(subprocess.run, timeout=60)
CODE = "resources/" + tools.PROGRAM


class RunnerTest(unittest.TestCase):
    def test_program_output_is_separate_from_statistics(self):
        for target in APPLICATIONS:
            with self.subTest(target), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                source = root / "src" / (root.name + ".vg")
                source.parent.mkdir()
                source.write_text("""Array<int> a(1);
gpu void fill() { parallel for (int i : range(1)) a[i] = 84; }
cpu void main() { fill(); print(a[0]); }""")
                args = ["--headless", "--device", DEVICE or "RTX"] if target == "vulkan" else []
                out = Path("dist") / target / source.stem
                exe = root / out / (source.stem + tools.EXE)
                for command in ([tools.VG, "run", source, "--target", target, "--"], [exe]):
                    result = execute([*command, *args], cwd=root, capture_output=True, text=True, check=True)
                    self.assertEqual(result.stdout, "84\n")
                    for tag in (["Vulkan:", "program_us=", "storage=", "dispatches="] if target == "vulkan"
                                else ["VG native frames="]):
                        self.assertIn(tag, result.stderr)
                    self.assertTrue(exe.is_file())
                    self.assertFalse((tools.HERE / out).exists())

    def test_a_dying_program_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            source, hooks = Path(folder) / "app.vg", Path(folder) / "die.c"
            source.write_text("extern cpu void die(); cpu void main() { die(); }")
            for code, text in (0, None), (1, None), (77, "77"), *[(0xC0000005, "0xC0000005")] * (os.name == "nt"):
                with self.subTest(code):
                    hooks.write_text(f'#include <stdlib.h>\n#include "vg_native.h"\nint vg_ext_die(vg_context* c) {{ _Exit({code}); }}')
                    result = vg("run", source, "native", Path(folder) / "out", "--native", hooks)
                    self.assertEqual((result.returncode, result.stderr),
                                     (code, f"The program ended abnormally with code {text}\n" if text else ""))

    def test_damaged_times_of_the_tests(self):
        """The times are only a cache, so a damaged file is ignored."""
        name = "test_build.OutputTest.test_missing_launcher"
        code = """import sys
from pathlib import Path
from tests import __main__ as runner
runner.TIMES, runner.tools.build = Path(sys.argv.pop(1)), lambda: None
runner.main()"""
        for text in ("", '{"a": 1'):
            with self.subTest(text), tempfile.TemporaryDirectory() as folder:
                times = Path(folder) / "test-times.json"
                times.write_text(text)
                result = execute([sys.executable, "-B", "-c", code, times, "-j", "1", name], cwd=tools.HERE,
                                 capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(list(json.loads(times.read_text())), ["tests." + name])
                self.assertEqual(list(Path(folder).iterdir()), [times])

    def test_text_is_utf8(self):
        """Sources and output are UTF-8 on every code page. Editors may add a byte order mark."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "part.vg").write_text('cpu string part() { return "温度"; }', encoding="utf-8-sig")
            app = root / "app.vg"
            app.write_text('import "part.vg";\ncpu void main() { print(part()); print("中"); }', encoding="utf-8-sig")
            result = vg("run", app, "native", root / "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines()[:2], ["温度", "中"])


WALK = launched("""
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
""".replace("a[i] % 7", "a[i] - a[i] / 7 * 7"))

MATH = launched("""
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
    print(1E-400 + 1E-3);
    Array<int> n = {5};
    print(pow(2.0, float(n[0])));  // LLVM calls ldexp.
}
""")

# The user's own hasWindow() is not the one in lib/system.vg, and argument() leaves the options of a program alone.
OWN = launched("""
extern cpu int hasWindow();
extern cpu int argument();
cpu void main() { print(hasWindow() + argument()); }
""")
OWN_C = """#include "vg_native.h"
#include <stdlib.h>
int32_t vg_ext_hasWindow(vg_context* c, int32_t* r) { *r = 40; return 0; }
int32_t vg_ext_argument(vg_context* c, int32_t* r) { *r = 2; return 0; }
"""


def vg(command, source, target, out, *flags):
    return execute([tools.VG, command, source, "--target", target, "--out", out, *flags],
                   capture_output=True, encoding="utf8", errors="replace")


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# A console without a window, with the code page of China. The program presses Ctrl+C there while vg waits for it.
CONSOLE = """import ctypes, signal, subprocess, sys
kernel = ctypes.windll.kernel32
kernel.SetConsoleCtrlHandler(None, False)
signal.signal(signal.SIGINT, lambda *_: None)
assert kernel.SetConsoleOutputCP(936)
code = subprocess.run(sys.argv[1:]).returncode
print(hex(code & 0xFFFFFFFF), "then", kernel.GetConsoleOutputCP())"""
PAGE_C = r"""#include <stdio.h>
#include <windows.h>
struct vg_context;
int vg_ext_page(struct vg_context* c) {
    printf("program %u\n", GetConsoleOutputCP()), fflush(stdout);
    GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0);
    Sleep(20000);
    return 0;
}
int main(void) { printf("compiler %u\n", GetConsoleOutputCP()); return 1; }
"""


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
            one = out / ("one" + tools.EXE)

            def printed():
                return run(one, target).stdout.splitlines()

            result = vg("build", root / "one.vg", target, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            (out / "resources").mkdir(exist_ok=True)
            mine = [out / "mine.txt", out / "resources/mine.txt"]
            for path in mine:
                path.write_text("mine")
            before = files(out)
            result = vg("build", root / "two.vg", target, out)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(out.as_posix(), result.stderr)
            self.assertIn("--out", result.stderr)
            (root / "broken").mkdir()
            (root / "broken/one.vg").write_text("cpu void main() { print(x); }")
            self.assertNotEqual(vg("build", root / "broken/one.vg", target, out).returncode, 0)
            self.assertEqual(files(out), before)
            self.assertIn("11", printed())
            result = vg("build", root / "again/one.vg", target, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("33", printed())
            self.assertEqual([p.read_text() for p in mine], ["mine"] * 2)

    def test_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "app.vg", Path(folder) / "out"
            manifest, stage, code = out / "vg-files.txt", out / "vg-files.new", out / CODE
            program, busy = out / ("app" + tools.EXE), ". Is it in use or read-only? Another folder can be chosen with --out"
            source.write_text(WALK)

            def publish(target="native", error=""):
                before = files(out)
                result = vg("build", source, target, out)
                self.assertEqual(result.returncode, bool(error), result.stderr)
                if error:
                    self.assertIn(error, result.stderr)
                    self.assertTrue(files(out) == before)  # assertEqual would compare megabytes for minutes.
                else:
                    self.assertFalse(stage.exists())
                    self.assertNotIn(stage.name, manifest.read_text())
                    self.assertTrue(os.access(program, os.X_OK))

            publish()
            native = files(out)
            # Vulkan needs this name too, but it belongs to the user.
            mine = out / "resources/plan.txt"
            mine.write_text("mine")
            publish("vulkan", "Choose another")
            mine.unlink()
            mine.mkdir()
            publish("vulkan", "Choose another")
            mine.rmdir()
            if os.name != "nt":
                mine.symlink_to("nowhere")
                publish("vulkan", "Choose another")
                self.assertTrue(mine.is_symlink())
                mine.unlink()
            publish("vulkan")
            self.assertTrue(mine.is_file())
            publish()
            self.assertEqual(files(out), native)
            changed = WALK.replace("print(total)", "print(total+1)")
            source.write_text(changed)
            if os.name == "nt":  # Elsewhere a file can be replaced while a program uses it.
                for path in program, code, manifest:
                    with self.subTest(path.name), path.open("rb"):
                        publish("vulkan", path.name + busy)
                program.chmod(0o444)
                publish(error=program.name + busy)
                program.chmod(0o666)
                publish()
                used = code.open("rb")
                threading.Timer(1, used.close).start()
                publish()  # It waits for a file that is in use for a moment.
                source.write_text(WALK)
                publish("vulkan")
                source.write_text(changed)
                for target in "vulkan", "native":  # One replaces the file, the other removes it.
                    with self.subTest(target), mine.open("rb"):
                        publish(target, mine.name + busy)
            elif os.geteuid():  # The user root ignores the permissions.
                code.parent.chmod(0o555)
                publish(error=busy)
                code.parent.chmod(0o755)
            publish()
            self.assertEqual(files(out).keys(), native.keys())
            self.assertNotEqual(code.read_bytes(), native[CODE])
            manifest.unlink()
            publish(error="Choose another")
            shutil.rmtree(out)
            out.mkdir()
            (out / "resources").write_text("mine")  # A file where a folder is needed.
            publish(error="Choose another")
            shutil.rmtree(out)
            out.write_text("mine")
            result = vg("build", source, "native", out)
            self.assertEqual((result.returncode, out.read_text()), (1, "mine"))
            self.assertIn("Choose another", result.stderr)
            out.unlink()
            for built in False, True:
                for name in "", manifest.name, tools.PROGRAM:  # A file or a folder of the user.
                    with self.subTest(name, built=built):
                        shutil.rmtree(out, ignore_errors=True)
                        out.mkdir()
                        if built:
                            publish()
                        own = stage / name
                        own.parent.mkdir(exist_ok=True)
                        own.write_text("mine")
                        publish(error="Choose another")
            own.unlink()
            publish()  # An empty folder can be used.
            with program.open("rb"):
                publish()  # The same program can start again while it runs.
            shutil.rmtree(out)
            stage.mkdir(parents=True)
            code.parent.mkdir()
            (stage / manifest.name).touch()
            publish()  # A stopped build may leave these files.

    def waiting(self, source, out):
        """Start a build that waits for the program library, which this test has open. Its main file is gone then."""
        job = subprocess.Popen([tools.VG, "build", source, "--target", "native", "--out", out],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        while (out / "app.exe").exists() and job.poll() is None:
            time.sleep(.01)
        self.assertIsNone(job.poll())
        self.assertTrue((out / "vg-files.new/old" / CODE).exists())
        return job

    @unittest.skipUnless(os.name == "nt", "Only Windows waits for a file that is in use")
    def test_a_killed_build(self):
        """The main file is removed first, so a killed build leaves no program that mixes two versions."""
        with tempfile.TemporaryDirectory() as folder:
            source, out, other = Path(folder) / "app.vg", Path(folder) / "out", Path(folder) / "other"
            source.write_text("cpu void main() {}")
            self.assertEqual(vg("build", source, "native", out).returncode, 0)
            source.write_text(WALK)
            mine = out / "resources/mine.txt"
            mine.write_text("mine")
            with (out / CODE).open("rb"), self.waiting(source, out) as job:
                job.kill()
            self.assertFalse((out / "app.exe").exists())
            self.assertIn(CODE, (out / "vg-files.txt").read_text().splitlines())
            shutil.copytree(out / "vg-files.new", other / "vg-files.new")  # Killed before it wrote its first list.
            for place in out, other:
                result = vg("build", source, "native", place)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("119992", run(place / "app.exe", "native").stdout.splitlines())
                self.assertFalse((place / "vg-files.new").exists())
            self.assertEqual(mine.read_text(), "mine")

    @unittest.skipUnless(os.name == "nt", "Only Windows waits for a file that is in use")
    def test_the_list_is_in_use_at_the_end(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "app.vg", Path(folder) / "out"
            source.write_text(WALK)
            self.assertEqual(vg("build", source, "native", out).returncode, 0)
            before = files(out)
            source.write_text(WALK.replace("print(total)", "print(total+1)"))
            with (out / CODE).open("rb") as code, self.waiting(source, out) as job:
                with (out / "vg-files.txt").open("rb"):
                    code.close()
                    error = job.communicate(timeout=60)[1]
            self.assertEqual(job.returncode, 1)
            self.assertIn("vg-files.txt. Is it in use or read-only?", error)
            after = {name: data for name, data in files(out).items() if not name.startswith("vg-files.new/")}
            self.assertLessEqual(before.keys() - {"vg-files.txt"}, set(after.pop("vg-files.txt").decode().split("\n")))
            del before["vg-files.txt"]
            self.assertTrue(before == after)
            self.assertIn("119992", run(out / "app.exe", "native").stdout.splitlines())
            self.assertEqual(vg("build", source, "native", out).returncode, 0)
            self.assertIn("119993", run(out / "app.exe", "native").stdout.splitlines())
            self.assertFalse((out / "vg-files.new").exists())

    def test_a_first_build_that_fails(self):
        """It leaves no files, so any other program can use the folder."""
        with tempfile.TemporaryDirectory() as folder:
            source, out, options = Path(folder) / "app.vg", Path(folder) / "out", {}
            source.write_text("cpu void main() {}")
            if os.name == "nt":  # The path of the list fits here, the longer paths in the stage do not.
                out = out / ("a" * (229 - len(str(out))))
            else:
                import resource
                # Let the linker write the program library, then fail while publishing the larger launcher.
                limit = tools.launcher("native").stat().st_size - 1
                options = {"restore_signals": False,  # With the signal ignored, the write only fails.
                           "preexec_fn": lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))}
            result = execute([tools.VG, "build", source, "--out", out], capture_output=True, **options)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(list(out.iterdir()), [])

    def test_modules_own_their_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            source, other, out = Path(folder) / "app.vg", Path(folder) / "other.vg", Path(folder) / "out"
            code = "Array<int> a(4); gpu void fill() { parallel for (int i : range(4)) a[i] = i; }"
            source.write_text(code)
            other.write_text(code)

            def module(target="vulkan", error="", source=source):
                before = files(out)
                result = vg("module", source, target, out, "--export", "fill")
                self.assertEqual(result.returncode, bool(error), result.stderr)
                self.assertIn(error, result.stderr)
                if error:
                    self.assertTrue(files(out) == before)

            out.mkdir()
            (out / "plan.txt").write_text("mine")
            module(error="Choose another")
            (out / "plan.txt").unlink()
            module()
            self.assertEqual((out / "vg-files.txt").read_text().splitlines()[0], "vg module")
            module(source=other)
            (out / "mine.txt").write_text("mine")
            module("native")
            self.assertEqual(files(out).keys(), {tools.PROGRAM, "module.d", "vg_module.hpp", "vg_native.h", "vg-files.txt",
                                                 "mine.txt"})
            source.write_text(code.replace("= i;", "= i + 1;"))
            if os.name == "nt":
                with (out / "vg_module.hpp").open("rb"):
                    module("native", "vg_module.hpp. Is it in use or read-only?")
            else:
                self.assertFalse(os.access(out / tools.PROGRAM, os.X_OK))

    def test_a_pattern_is_no_file(self):
        """The C library of MinGW would expand the pattern to file names."""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "app.vg").write_text("cpu void main() {}")
            result = execute([tools.VG, "build", "*.vg", "--out", "out"], cwd=folder, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("*.vg", result.stderr)

    @unittest.skipUnless(os.name == "nt", "Only the consoles of Windows have a code page")
    def test_the_console_keeps_its_page(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "page.c").write_text(PAGE_C)
            (root / "app.vg").write_text("extern cpu void page(); cpu void main() { page(); }")
            execute(["gcc", root / "page.c", "-o", root / "cc.exe"], check=True)
            for compiler, expected in (("gcc", ["program 65001", "0xc000013a then 936"]),
                                       (root / "cc.exe", ["compiler 936", "cc.exe failed", "0x1 then 936"])):
                with self.subTest(compiler):
                    result = execute([sys.executable, "-c", CONSOLE, tools.VG, "run", root / "app.vg", "--out",
                                      root / "out", "--native", root / "page.c"], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, env=os.environ | {"CC": str(compiler)},
                                     creationflags=subprocess.CREATE_NO_WINDOW)
                    self.assertEqual(result.stdout.splitlines(), expected)

    def test_package(self):
        with tempfile.TemporaryDirectory(prefix="vg 包 ") as folder:
            for part in (), ("--component", "package"):
                execute(["cmake", "--install", tools.HERE / "build/cmake", "--prefix", folder, *part],
                        stdout=subprocess.DEVNULL, check=True)
            root = Path(folder) / "vg"
            for implementation in tools.LIB.glob("*.cpp"):
                self.assertEqual((root / "lib" / implementation.name).read_bytes(), implementation.read_bytes())
            self.assertFalse(list((root / "examples").rglob("*.cpp")))
            self.assertFalse(list((root / "examples").rglob("CMakeLists.txt")))
            packaged = partial(execute, cwd=root, env=os.environ | {"PATH": ""}, capture_output=True, text=True)
            program = root / ("vg" + tools.EXE)
            result = packaged([program, "run", root / "examples/compute/chain.vg", "--target", "native"])
            self.assertEqual(result.stdout.splitlines()[:2], ["129", "66"], result.stderr)
            version = re.search(r"^project\(vg VERSION (\S+)", (tools.HERE / "CMakeLists.txt").read_text(), re.M)[1]
            self.assertEqual(packaged([program, "--version"]).stdout, f"VG {version}\n")

    def test_builds_take_turns(self):
        """Several builds with their own temporary folders write one folder. Its files must all come from one build."""
        with tempfile.TemporaryDirectory() as folder:
            root, found = Path(folder), []
            sources = [root / name / "app.vg" for name in "abc"]
            for value, source in enumerate(sources):
                source.parent.mkdir()
                source.write_text(MATH.replace("launches[i] = 1", f"launches[i] = {value}")
                                  .replace("2.75", f"{value}.75"))
                vg("build", source, "vulkan", source.parent / "out")
            temps = [Path(tempfile.mkdtemp(dir=root)) for _ in sources]
            jobs = [subprocess.Popen([tools.VG, "build", source, "--out", f"{root}/{out}"], stdout=subprocess.DEVNULL,
                                     env=os.environ | dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp)))
                    for source, temp, out in zip(sources, temps, ("out", "out/", "none/../out"))]
            self.assertEqual([job.wait(60) for job in jobs], [0]*3)
            self.assertEqual([list(temp.iterdir()) for temp in temps], [[]]*3)
            for out in (root / "out", *(source.parent / "out" for source in sources)):
                found.append(files(out))
            self.assertIn(found[0], found[1:])

    def test_missing_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "app.vg").write_text("cpu void main() {}")
            with tools.library():
                result = vg("build", root / "app.vg", "native", root / "out")
            self.assertEqual(result.returncode, 1)
            self.assertRegex(result.stderr, "native.* is missing. docs/install.md says how to build it")
            self.assertFalse((root / "out").exists())


class ExternTest(unittest.TestCase):
    @each(APPLICATIONS)
    def test_a_declaration_names_its_owner(self, target):
        """The runtime has functions with these names for lib/. A program can declare its own."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            own, library, hooks = root / "own.vg", root / "library.vg", root / "own.c"
            own.write_text(OWN)
            library.write_text(f'import "{(tools.LIB / "input.vg").as_posix()}";\n' +
                               launched("cpu void main() { print(windowWidth() + keyDown(65)); }"))
            hooks.write_text(OWN_C)
            result = run(build(root, own, target, "--native", hooks), target, "--frames", "3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("42", result.stdout.splitlines())
            result = vg("build", own, target, root / "none")
            self.assertIn("has no definition. Pass its C or C++ file with --native", result.stderr)
            self.assertFalse((root / "none").exists())
            shutil.rmtree(root / ("package-" + target))
            shutil.rmtree(root / ("detached " + target))
            result = run(build(root, library, target, "--native", hooks), target, "--size", "640x480")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("640", result.stdout.splitlines())

    def test_the_last_program_survives_a_mistake(self):
        with tempfile.TemporaryDirectory() as folder:
            source, hooks, out = Path(folder) / "own.vg", Path(folder) / "own.c", Path(folder) / "out"
            source.write_text(OWN)
            for code, error in ((OWN_C, ""), (OWN_C.replace("40;", "41"), "own.c")):
                hooks.write_text(code)
                result = vg("build", source, "native", out, "--native", hooks)
                self.assertEqual(result.returncode, bool(error))
                self.assertIn(error, result.stderr)
                self.assertIn("42", run(out / ("own" + tools.EXE), "native").stdout.splitlines())


class LauncherTest(unittest.TestCase):
    def program(self, folder, target, text):
        source = Path(folder) / f"{target} 程序.vg"
        source.write_text(text, encoding="utf8")
        return build(Path(folder), source, target)

    def values(self, text):
        for target in APPLICATIONS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                result = run(self.program(folder, target, text), target)
                lines = [x for x in result.stdout.splitlines() if x.lstrip("-").replace(".", "", 1).isdigit()]
                yield result, [float(x) for x in lines]

    def test_loops_over_whole_arrays(self):
        for result, values in self.values(WALK):
            self.assertEqual(values, [119992, 0, 39999, 39998, 39999])
            self.assertIn("VG E0201", result.stderr)
            self.assertIn("(index 40000, length 40000)", result.stderr)

    def test_vector_math(self):
        for result, values in self.values(MATH):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values, [-3, 1, -8, 5, 1, 4.5, 3.75, .5, 2, .001, 32])

    def test_library_and_launcher_agree(self):
        symbols = (tools.HERE / "runtime/symbols.def").read_text()
        abi = int(re.search(r"VG_ABI (\d+)", symbols)[1])
        before_rows = len(re.findall(r"^VG(?:_NATIVE_ONLY)?\(", symbols.split("VG_NATIVE_ONLY(vg_rows)")[0], re.M))
        # ABI 23 had 99 services. Changing its version tag alone cannot make that table compatible.
        old_table = "sizeof(vg::Descriptor), 0, 0, 0, 8, 99, 0, 0, 0, 0, nullptr, nullptr, nullptr, +[](void*){}"
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "native", "cpu void main() { print(1); }")
            code = exe.parent / CODE

            def rejected(message):
                result = run(exe, "native")
                self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
                self.assertIn(message, result.stderr)
                self.assertIn("Build it again" if message.startswith(("different", "Wrong", "Invalid")) else tools.PROGRAM,
                              result.stderr)

            # Use real libraries. Patching bytes of a signed Mach-O image can kill the process before VG runs.
            other = Path(folder) / "other.cpp"
            for symbol, version, size, message in (
                    ("vg_program", abi-1, "sizeof(vg::Descriptor)", "different VG versions"),
                    ("vg_program", abi, old_table, "Invalid VG program descriptor"),
                    ("vg_program", abi, "8", "different VG versions"),
                    ("vg_program", abi, f"sizeof(vg::Descriptor), 0, 0, 0, 8, {before_rows}, "
                     "0, 0, 0, 0, nullptr, nullptr, nullptr, +[](void*){}", "Invalid VG program descriptor"),
                    ("unrelated", abi, "sizeof(vg::Descriptor)", "has no symbol vg_program")):
                other.write_text(f"""#include "program.hpp"
extern "C" {{
#ifdef _WIN32
__declspec(dllexport)
#endif
extern const vg::Descriptor {symbol} = {{{version}, {size}}};
}}
""")
                code.unlink()
                execute([os.environ.get("CXX", "g++" if os.name == "nt" else "c++"), "-std=c++20",
                         "-dynamiclib" if sys.platform == "darwin" else "-shared", "-I", tools.HERE / "runtime",
                         other, "-o", code], check=True)
                rejected(message)
            code.unlink()
            tools.emit(tools.example("arrays.vg"), code.parent)
            rejected("Wrong VG application target")
            code.unlink()
            rejected("Cannot load")

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires a GPU")
    def test_rebuild_in_a_running_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, out = root / "again.vg", root / "raw"
            launcher = tools.launcher("vulkan")
            command = [launcher, "--raw", out, "--headless", "--device", os.environ.get("VG_TEST_VULKAN", "")]
            server = None
            for value, factor, padding in ((7, 2, 0), (11, 3, 4), (7, 2, 0)):
                src.write_text("\n"*padding + f"""int initial = {value};
Array<int> a(1);
gpu void fill() {{ parallel for (int i : range(1)) a[i] = initial * {factor}; }}
cpu void main() {{
    fill(); print(a[0]); print({value+1});
    int bad = 3; print(a[bad]);
}}
""")
                tools.emit(src, out)
                result = tools.start(command)
                text = result.stdout.decode()
                self.assertEqual(result.returncode, 1, text)
                self.assertEqual([int(n) for n in text.splitlines() if n.isdigit()], [value*factor, value+1], text)
                self.assertIn("VG E0201", text)
                self.assertIn(f"again.vg:{6+padding}:", text)
                self.assertNotRegex(text, "VUID-|SYNC-HAZARD|Validation Error")
                current = tools.servers[tools.server_key(tools.SERVERS[launcher])]
                if server is not None:
                    self.assertIs(current, server)
                server = current

    def test_arguments_reach_the_program(self):
        with tempfile.TemporaryDirectory() as folder:
            source = f'import "{(tools.LIB / "system.vg").as_posix()}";\ncpu void main() {{ print(argument(0)); }}'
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
            result = execute([tools.VG, "build", source, "--target", "native", "--out", folder],
                             capture_output=True, encoding="utf8")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("extern cpu answer has no definition", result.stderr)
            other = Path(folder) / "other.c"
            other.write_text("int unrelated;")
            result = execute([tools.VG, "build", source, "--target", "native", "--out", folder,
                              "--native", other], capture_output=True, encoding="utf8", errors="replace")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("vg_ext_answer", result.stderr)

    @each({"vectors": ("cpu void main() { while (nextFrame()) print(cross(vec3(1,2,3),vec3(0,1,0)).z); }", ["1"]*3),
           "an unused gpu function": ("Array<int> a(4); gpu void fill() { parallel for (int i : range(4)) a[i] = i; }"
                                      "cpu void main() { print(a[3] + 7); }", ["7"])})
    def test_a_program_without_gpu_work_needs_no_vulkan(self, name, source, expected):
        env = os.environ | {"PATH": "", "VK_DRIVER_FILES": "none", "VK_ICD_FILENAMES": "none"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "app.vg"
            path.write_text(source)
            execute([tools.VG, "build", path, "--out", folder + "/out"], check=True, env=env)
            result = execute([Path(folder) / "out" / ("app" + tools.EXE), "--device", "none",
                              "--storage", "device", "--headless", "--frames", "3"],
                             capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), expected)
            self.assertRegex(result.stderr, r"VG native frames=\d\n$")

    def test_a_missing_driver_is_named(self):
        env = os.environ | {"VK_DRIVER_FILES": "none", "VK_ICD_FILENAMES": "none"}
        with tempfile.TemporaryDirectory() as folder:
            result = execute([tools.VG, "run", tools.example("arrays.vg"), "--out", folder],
                             capture_output=True, encoding="utf8", env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stderr, "No Vulkan driver was found for a GPU. Install the driver of the GPU.\n")

    def test_no_build_tools_are_started(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, PATH="")
            command = [tools.VG, "run", tools.example("chain.vg"), "--target", "native", "--out", folder]
            result = execute(command, capture_output=True, encoding="utf8", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("129", result.stdout.splitlines())
