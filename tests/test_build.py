"""Prebuilt launchers, the objects they load and the folders of finished programs."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from . import tools
from .cases import each
from .differential import launched
from .test_app import APPLICATIONS, build, run


class RunnerTest(unittest.TestCase):
    def test_a_dying_program_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            source, hooks = Path(folder) / "app.vg", Path(folder) / "die.c"
            source.write_text("extern cpu void die(); cpu void main() { die(); }")
            for code, text in (0, None), (1, None), (77, "77"), *[(0xC0000005, "0xC0000005")] * (os.name == "nt"):
                with self.subTest(code):
                    hooks.write_text(f"#include <stdlib.h>\nint vg_ext_die(void* c) {{ _Exit({code}); }}")
                    result = vg("run", source, "native", Path(folder) / "out", "--native", hooks)
                    self.assertEqual((result.returncode, result.stderr),
                                     (code, f"The program ended abnormally with code {text}\n" if text else ""))

    def test_damaged_times_of_the_tests(self):
        """They are only a cache."""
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
                result = subprocess.run([sys.executable, "-B", "-c", code, times, "-j", "1", name], cwd=tools.HERE,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(list(json.loads(times.read_text())), ["tests." + name])
                self.assertEqual(list(Path(folder).iterdir()), [times])

    def test_text_is_utf8(self):
        """In the sources and in the output, whatever the code page is. Editors may add a byte order mark."""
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
    return subprocess.run([tools.VG, command, source, "--target", target, "--out", out, *flags],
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
            one = out / ("one" + tools.EXE)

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
            self.assertIn(out.as_posix(), result.stderr)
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
            source, out = Path(folder) / "app.vg", Path(folder) / "out"
            manifest, stage, code = out / "vg-files.txt", out / "vg-files.new", out / "resources/app.o"
            source.write_text(WALK)

            def files():
                return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}

            def publish(target="native", error=""):
                before = files()
                result = vg("build", source, target, out)
                self.assertEqual(result.returncode, bool(error), result.stderr)
                if error:
                    self.assertIn(error, result.stderr)
                    self.assertEqual(files(), before)

            publish()
            native = files()
            # Vulkan needs this name too, but it belongs to the user.
            mine = out / "resources/plan.txt"
            mine.write_text("mine")
            publish("vulkan", "Choose another")
            mine.unlink()
            mine.mkdir()
            publish("vulkan", "Choose another")
            mine.rmdir()
            publish("vulkan")
            self.assertTrue(mine.is_file())
            publish()
            self.assertEqual(files(), native)
            source.write_text(WALK.replace("print(total)", "print(total+1)"))
            if os.name == "nt":  # Elsewhere a file can be replaced while a program uses it.
                for path in (out / "app.exe", code):
                    with self.subTest(path.name), path.open("rb"):
                        publish(error=path.name)
                busy = code.open("rb")
                threading.Timer(1, busy.close).start()
                publish()  # It waits for a file that is in use for a moment.
            # A build that was killed while it wrote its new files leaves this.
            stage.mkdir()
            (stage / "app.o").write_text("half")
            publish()
            self.assertFalse(stage.exists())
            self.assertEqual(files().keys(), native.keys())
            self.assertNotEqual(code.read_bytes(), native["resources/app.o"])
            manifest.unlink()
            publish(error="Choose another")
            shutil.rmtree(out)
            out.mkdir()
            (out / "resources").write_text("mine")  # A file where a folder is needed.
            publish(error="Choose another")

    def test_package(self):
        with tempfile.TemporaryDirectory(prefix="vg 包 ") as folder:
            for part in (), ("--component", "package"):
                subprocess.run(["cmake", "--install", tools.HERE / "build/cmake", "--prefix", folder, *part],
                               stdout=subprocess.DEVNULL, check=True)
            root = Path(folder) / "vg"
            command = [root / ("vg" + tools.EXE), "run", root / "examples/chain.vg", "--target", "native"]
            result = subprocess.run(command, cwd=root, env=os.environ | {"PATH": ""}, capture_output=True, text=True)
            self.assertEqual(result.stdout.splitlines()[:2], ["129", "66"], result.stderr)

    def test_builds_take_turns(self):
        """Several builds write one folder at the same time. It gets all files of the same one."""
        with tempfile.TemporaryDirectory() as folder:
            root, found = Path(folder), []
            sources = [root / name / "app.vg" for name in "abc"]
            for value, source in enumerate(sources):
                source.parent.mkdir()
                source.write_text(MATH.replace("launches[i] = 1", f"launches[i] = {value}")
                                  .replace("2.75", f"{value}.75"))
                vg("build", source, "vulkan", source.parent / "out")
            jobs = [subprocess.Popen([tools.VG, "build", source, "--out", f"{root}/{out}"], stdout=subprocess.DEVNULL)
                    for source, out in zip(sources, ("out", "out/", "none/../out"))]
            self.assertEqual([job.wait() for job in jobs], [0]*3)
            for out in (root / "out", *(source.parent / "out" for source in sources)):
                found.append({p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()})
            self.assertIn(found[0], found[1:])

    def test_missing_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "app.vg").write_text("cpu void main() {}")
            with tools.library():
                result = vg("build", root / "app.vg", "native", root / "out")
            self.assertEqual(result.returncode, 1)
            self.assertRegex(result.stderr, "native.* is missing. README.md says how to build it")
            self.assertFalse((root / "out").exists())


class ExternTest(unittest.TestCase):
    @each(APPLICATIONS)
    def test_a_declaration_names_its_owner(self, target):
        """The runtime has functions of these names. They belong to lib/ only."""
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

    def test_object_and_launcher_agree(self):
        abi = int(re.search(r"VG_ABI (\d+)", (tools.HERE / "runtime/symbols.def").read_text())[1]).to_bytes(4, "little")
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "native", "cpu void main() { print(1); }")
            code = exe.parent / "resources/app.o"
            data = code.read_bytes()
            at = data.index(abi + bytes(8))  # vg_abi, then usesArguments and defaultMode.
            for other in (data[:at] + b"\xff" + data[at+1:], data.replace(b"vg_print_i32", b"vg_print_old")):
                code.write_bytes(other)
                self.assertIn("different VG versions", run(exe, "native").stderr)
            code.unlink()
            self.assertIn("Cannot read the application code", run(exe, "native").stderr)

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
            result = subprocess.run([tools.VG, "build", source, "--target", "native", "--out", folder],
                                    capture_output=True, encoding="utf8")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("extern cpu answer has no definition", result.stderr)
            other = Path(folder) / "other.c"
            other.write_text("int unrelated;")
            result = subprocess.run([tools.VG, "build", source, "--target", "native", "--out", folder,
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
            subprocess.run([tools.VG, "build", path, "--out", folder + "/out"], check=True, env=env)
            result = subprocess.run([Path(folder) / "out" / ("app" + tools.EXE), "--device", "none",
                                     "--storage", "device", "--headless", "--frames", "3"],
                                    capture_output=True, text=True, env=env)
            self.assertEqual((result.returncode, result.stderr), (0, ""))
            self.assertEqual(result.stdout.splitlines()[:-1], expected)
            self.assertRegex(result.stdout, r"VG native frames=\d\n$")

    def test_no_build_tools_are_started(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, PATH="")
            command = [tools.VG, "run", tools.EXAMPLES / "chain.vg", "--target", "native", "--out", folder]
            result = subprocess.run(command, capture_output=True, encoding="utf8", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("129", result.stdout.splitlines())
