"""Public module boundaries: imports and a C++ program that owns its main loop."""
from contextlib import nullcontext
from functools import cache
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .gpu import APPLICATIONS, DEVICE, GpuTest
from .programs import parse, products, text


class ModuleTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def load(self, code, *entries):
        self.put("app.vg", code)
        return parse(self.root / "app.vg", exports=entries)

    def put(self, file, code):
        path = self.root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(code if isinstance(code, bytes) else code.encode())

    def test_diamond_imports_and_multiple_roots(self):
        self.put("math/add.vg", "cpu int add(int x) { x += 1; return x; }")
        self.put("math/a.vg", 'import "add.vg"; cpu int a() { return add(3); }')
        self.put("b.vg", 'import "math/add.vg"; cpu int b() { return add(4); }')
        src = 'import "math/a.vg"; import "b.vg"; // import "missing.vg";'
        ir = self.load(src, "a", "b")
        self.assertTrue({"a", "b", "add"} <= ir.functions.keys())
        self.assertIn("add", self.load(src + "\ncpu void main(){ print(b()); }").functions)

    def test_import_errors_include_the_file_and_line(self):
        self.put("a.vg", '\nimport "b.vg";')
        self.put("b.vg", 'import "a.vg";')
        for code, error in (
            (None, '^VG E0101  b.vg:1:1  Cyclic import of a.vg\n    import "a.vg";\n    \\^$'),
            ('\n import "../missing.vg";',
             '^VG E0101  b.vg:2:2  Cannot read ../missing.vg.*relative to.*\n     import "../missing.vg";\n     \\^$'),
            ('import "a\0b.vg";', "^VG E0101  b.vg:1:8  Expected a UTF-8 string without NUL\n    import \"a b.vg\";\n"),
            (f'import "{"a"*40000}.vg";', "^VG E0101  b.vg:1:1  Cannot read aaa"),
            ('import missing;', '^VG E0101  b.vg:1:1  Expected import "path.vg";\n'),
            ('import ".";', "^VG E0101  b.vg:1:1  Cannot read .*relative to"),
            (b'// \xff', '^VG E0101  a.vg:2:1  b.vg is not UTF-8\n    import "b.vg";\n'),
            ('int 变;', "^VG E0101  b.vg:1:5  Only comments and strings can contain 变"),
            ('cpu int bad() {\n return missing;\n}', "^VG E0101  b.vg:2:9 in bad.*missing"),
            ("cpu int a(){return 2;}", "^VG E0101  app.vg:2:12  Duplicate declaration a")):
            if code is not None:
                self.put("b.vg", code)
            with self.subTest(error[:60]), self.assertRaisesRegex(ValueError, error):
                self.load('import "a.vg";\ncpu int a(){return 1;} cpu void main(){}')

    def test_missing_library_import_suggests_a_path_from_the_importer(self):
        self.put("nested/helper.vg", 'import "system.vg";')
        main = 'import "nested/helper.vg"; cpu void main() {}'
        with self.assertRaisesRegex(ValueError, "Cannot read system.vg.*relative to") as error:
            self.load(main)
        suggestion = re.search(r'import "([^"]+/system.vg)"', str(error.exception))
        self.assertIsNotNone(suggestion)
        self.put("nested/helper.vg", suggestion[0] + ";")
        self.load(main)

    def test_names_of_files_do_not_depend_on_the_folder(self):
        """File names appear in messages and in the finished program."""
        texts = []
        for folder, compiler in (("one", nullcontext()), ("two/deeper", tools.library())):
            path = self.root / folder / "app/app.vg"
            self.put(folder + "/part.vg", b"\xef\xbb\xbfArray<int> a(4);\r\ncpu void put(int k) { a[k] = 1; }\r\n")
            self.put(path, 'import "../part.vg"; cpu void main() { put(4); print(normalize(vec2(3,4)).x); }')
            self.put(path.with_name("wrong.vg"), "cpu void main() { print(normalize(true)); }")
            with compiler:
                texts.append(re.sub("(?m)^files .*\n", "", text(path, "plan")))
                with self.assertRaisesRegex(ValueError, r"(?s)^VG E0101  wrong.vg:1:.*\n  inside vg/lib/math.vg:\d+:"):
                    parse(path.with_name("wrong.vg"))
        self.assertEqual(*texts)
        self.assertIn("../part.vg:2:23 in put()", products(path).host)

    def test_messages_name_other_files_by_their_place(self):
        self.put("part.vg", "int r = 1;\ncpu void put(int k) {}")
        for code, message in (("put(vec2(1));", r"put\(i32\) at ../part.vg:2"), ("int r = 1;", "see ../part.vg:1")):
            with self.subTest(code), self.assertRaisesRegex(ValueError, message):
                self.put("app/app.vg", 'import "../part.vg"; cpu void put(vec4 v) {} cpu void main() { ' + code + " }")
                parse(self.root / "app/app.vg")

    def test_a_loop_of_links(self):
        try:
            (self.root / "part.vg").symlink_to("part.vg")
        except OSError:
            self.skipTest("Windows lets only developers make links")
        with self.assertRaisesRegex(ValueError, "^VG E0101  app.vg:1:1  Cannot read part.vg"):
            self.load('import "part.vg"; cpu void main() {}')

    def test_a_source_that_is_not_utf8(self):
        self.put("app.vg", "cpu void main() { print(1); } // é".encode("latin1"))
        with self.assertRaisesRegex(ValueError, "^VG E0101  app.vg is not UTF-8$"):
            parse(self.root / "app.vg")

    def test_reject_bad_exports(self):
        for func, entry in (("cpu int f(){return 0;}", "other"),
                            ("gpu int f(int x){return x;}", "f"),
                            ("cpu void f(Array<vec3> x){}", "f"),
                            ("struct S{int x;}; gpu S operator+(S a, S b){return a;}", "operator+")):
            with self.assertRaisesRegex(ValueError, "export.*" + re.escape(entry)):
                self.load(func, entry)

        with self.assertRaisesRegex(ValueError, r"name of its own, there is f\(i32\) at app.vg:1, f\(f32\)"):
            self.load("cpu void f(int x){} cpu void f(float x){}", "f")

    def test_names_of_exports(self):
        """An export becomes a method of a C++ class."""
        for name in "class template co_await xor Session Module values".split():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^VG E0101  .*Invalid export " + name):
                self.load(f"cpu int {name}() {{ return 1; }}", name)
        names = """f a frames context program identity resolve make Resident bind pass finish run load execute call std vg body
                   options name folder code arg0 v_a import module final override Frames ObjectCode Program""".split()
        self.put("app.vg", "".join(f"cpu int {name}(Array<int> a, Array<int>& b) {{ return 1; }}" for name in names))
        subprocess.run([tools.VG, "module", self.root / "app.vg", "--target", "native", "--export", *names,
                        "--out", self.root / "out"], check=True)
        calls = "".join(f"m.{name}(a, b);" for name in names)
        self.put("main.cpp", f"""
#include "vg_module.hpp"
int main() {{
    vg::run({{}}, [](vg::Module& m) {{
        std::vector<int> a{{1}};
        auto b = m.array(a);
        {calls}
        return m.nextFrame() && m.values(b)[0];
    }});
}}
""")
        subprocess.run(["g++", "-std=c++20", "-fsyntax-only", "-I", tools.HERE / "runtime", "-I", self.root / "out",
                        self.root / "main.cpp"], check=True)

    def test_an_export_that_is_a_macro(self):
        self.put("app.vg", "cpu int EOF() { return 1; } cpu int stdin() { return 1; } cpu int plain() { return 1; }")
        subprocess.run([tools.VG, "module", self.root / "app.vg", "--target", "native",
                        "--export", "EOF", "plain", "stdin", "--out", self.root / "out"], check=True)
        result = subprocess.run(["g++", "-std=c++20", "-fsyntax-only", "-I", tools.HERE / "runtime",
                                 self.root / "out/vg_module.hpp"], capture_output=True, encoding="utf8",
                                errors="replace")
        self.assertEqual(re.findall(r'error: (?:#error )?("vg: .*")', result.stderr), [
            f'"vg: {name} is a macro in this program, give the export another name"' for name in ("EOF", "stdin")])

    def test_a_changed_import_compiles_the_module_again(self):
        """Rebuild the client after changing only the imported GPU function or removing a shader."""
        self.put("CMakeLists.txt", f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app app.vg scale first second)
""")
        self.put("main.cpp", """
#include "vg_module.hpp"
extern "C" int32_t vg_ext_one(vg_context*, int32_t* result) { *result = 11; return 0; }
extern "C" int32_t vg_ext_two(vg_context*, int32_t* result) { *result = 22; return 0; }
int main(int, char** argv) {
    vg::run({.device=argv[1]}, [](vg::Module& m) {
        std::cout << m.scale(3) << " " << m.first() << " " << m.second() << '\\n';
    });
}
""")
        scale = """import "ops.vg";
cpu int scale(int x) { Array<int> a(1); a[0] = x; apply(&a); return a[0]; }
"""
        first = "extern cpu int one(); cpu int first() { return 100 + one(); }"
        second = "extern cpu int two(); cpu int second() { return 200 + two(); }"
        self.put("app.vg", scale + first + second)
        for target in APPLICATIONS:
            folder = self.root / target
            def check(value, pair="111 222"):
                p = subprocess.run([folder / ("app" + tools.EXE), DEVICE or ""], text=True, capture_output=True)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
                self.assertIn(f"{value} {pair}", p.stdout.splitlines())
            def rebuild(value):
                tools.cmake(self.root, folder, "app", f"-DVG_TARGET={target}")
                check(value)

            for factor in (5, 7):
                self.put("ops.vg", "gpu void apply(Array<int>& a) { parallel for (int i : range(1)) "
                         f"a[i] *= {factor}; }}")
                rebuild(3 * factor)
            if target == "vulkan":
                (folder / "app.vg/0.comp.spv").unlink()
                rebuild(21)
            # Same signatures and different slot orders. Keep the host compiled above.
            self.put("new.vg", scale + second.replace("200", "400") + first.replace("100", "300"))
            subprocess.run([tools.VG, "module", self.root / "new.vg", "--target", target, "--export",
                            "second", "first", "scale", "--out", folder / "app.vg"], check=True)
            check(21, "311 422")

    def test_module_diagnostics_preserve_import_location(self):
        self.put("sub.vg", "\ncpu void api(Array<vec3> a){}")
        with self.assertRaisesRegex(ValueError, r"sub\.vg.*2.*api"):
            self.load('import "sub.vg";', "api")


@cache
def msvc():
    """The environment of the Visual C++ compiler, if this computer has one."""
    where = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not where.is_file():
        return None
    folder = subprocess.check_output([where, "-latest", "-products", "*", "-requires",
                                      "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                      "-property", "installationPath"], encoding="utf8").strip()
    if not folder:
        return None
    text = subprocess.check_output(f'"{folder}/VC/Auxiliary/Build/vcvars64.bat" > nul && set', shell=True,
                                   encoding="oem")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def host_output(run):
    # MoltenVK 1.4.2 advertises portability_subset, removed from the 1.4.370 registry.
    # Validation can insert this warning in the middle of a line. Keep the complete log for error checks.
    return re.sub(r"Validation Warning: \[ WARNING-CreateDevice-extension-not-found \] \| MessageID = 0x297ec5be\n"
                  r"vkCreateDevice\(\): [^\n]* VK_KHR_portability_subset is not a known extension string\.[^\n]*\n\n",
                  "", run.stdout)


class HostArrayTest(unittest.TestCase):
    """A host array has the value semantics of the language in every kind of storage."""

    def test_host_arrays_are_values(self):
        for backend in APPLICATIONS:
            for storage in ("mapped", "device", "auto") if backend == "vulkan" else ("mapped",):
                with self.subTest(backend=backend, storage=storage):
                    p = subprocess.run([tools.host("arrays", backend), DEVICE or "", storage],
                                       text=True, capture_output=True, env=dict(os.environ, VG_TRACE="1"))
                    self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                    self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
                    lines = [line for line in host_output(p).splitlines() if ": " in line and "Vulkan" not in line]
                    self.assertEqual(len(lines), 36, p.stdout)
                    self.assertRegex(p.stderr, r"vg_steady name=answer requests=7 hits=1 misses=6")
                    self.assertFalse([line for line in lines if len(set(line.split(": ")[1:])) > 1])


SESSION = """pick: pick: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:17:45 in inner()
  called from app.vg:20:12 in pick()
pick: pick: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:17:45 in inner()
  called from app.vg:20:12 in pick()
pick: 4
total: total: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:24:34 in total()
total: total: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:24:34 in total()
total: 10
gather: gather: VG E0201  Array index out of bounds (index 9, length 4)
  app.vg:27:80 in gather()
  iteration 0
gather: gather: VG E0201  Array index out of bounds (index 9, length 4)
  app.vg:27:80 in gather()
  iteration 0
kept: 1 4
gather: 2
native: native: VG E0301  extern twice: too small
  called from app.vg:28:47 in native()
native: native: VG E0301  extern twice: too small
  called from app.vg:28:47 in native()
kept: 2 4
native: 4
kept: 14 4
words: words: VG E0301  extern fail: negative
  called from app.vg:30:54 in words()
words: 42
big: 504
lose: tryIt: VG E0301  extern lose: lost
  called from app.vg:44:42 in tryIt()
shared: 17 19 17
lose: done
shared: 1 3 17
zip: zip: VG E0202  Expected equal array lengths (3 vs 2)
  app.vg:46:59 in zip()
zip: zip: VG E0202  Expected equal array lengths (3 vs 2)
  app.vg:46:59 in zip()
kept: 1 3
shrink: shrink: VG E0202  host output length changed
empty: 0
empty: 0
empty: 0
empty: 0
empty: 0
empty: 0
empty: 0
stop: stop: VG E0301  extern fail: status 3
  called from app.vg:57:27 in stop()
"""


class SessionTest(unittest.TestCase):
    @each({f"{backend} {compiler}": (backend, compiler) for backend in APPLICATIONS for compiler in ("default", "msvc")})
    def test_calls_after_failures(self, name, backend, compiler):
        """One program with three modules."""
        app = tools.host("calls", backend)
        with tempfile.TemporaryDirectory() as folder:
            if compiler == "msvc":
                if not (env := msvc()):
                    self.skipTest("requires Visual C++")
                root = Path(folder) / "项目 é"  # MinGW can only open file names in the code page.
                code = Path(shutil.copytree(tools.HERE / "tests/hosts", root / "hosts")) / "calls/app.vg"
                code.write_text(code.read_text().replace("../../../lib", tools.LIB.as_posix()))
                (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_subdirectory(hosts)
""")
                tools.cmake(root, root / "build", app.stem, "-DCMAKE_CXX_COMPILER=cl", env=env)
                app = root / "build/hosts" / app.name
            p = subprocess.run([app, DEVICE or ""], text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
            lines = [line for line in host_output(p).replace("GPU array", "Array").splitlines()
                     if not line.startswith("    ")]
            self.assertEqual("\n".join(lines) + "\n", "left 101 right 201\nA B A 107 107 208\n"
                             "foreign: pick: Array belongs to another VG session\n"
                             "session 1 1640\n" + SESSION + "session 2 1440\n" + SESSION +
                             "B A 208 309 18\nA 410\n")


class ExternalTest(GpuTest):
    def test_a_second_vulkan_instance_leaves_the_first_one_usable(self):
        subprocess.run([tools.host("instances", "vulkan")], check=True)

    def test_cpp_owns_data_and_reuses_one_runtime(self):
        app = tools.host("external", "vulkan")
        for mode in ("device", "auto"):
            p = subprocess.run([app, self.device, mode], text=True, capture_output=True)
            log = p.stdout + p.stderr
            self.assertEqual(p.returncode, 0, log)
            self.assertNotRegex(log, "SYNC-HAZARD|VUID-|Validation Error")
            self.assertIn("12 6\n3 11 2\n9 33\n3 11 4\n9 33\n3 11 6\n9 33\n26\noverlap\nempty", log)
            self.assertEqual(log.count("Vulkan:"), 1)
            self.assertIn("sum=32\ncorner=3109\npieces=27203\nbasics=782.75\norder=779\n", log)
            self.assertIn("VG E0202  cube expects six square images, got [5, 2, 2]", log)
            self.assertIn("\nsky=3\n", log)
            self.assertIn("dispatches=21 ", log)
        p = subprocess.run([app, self.device, "device", "fail"], text=True, capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("escaped", p.stdout)
        self.assertIn("retained=5", p.stdout)
        self.assertIn("VG E0201", p.stderr)
        self.assertRegex(p.stderr, r"scatter: .*out of bounds.*\n  app\.vg:\d+:\d+ in scatter\(\)")


def reference(w, h, pixels, frames):
    a = [[pixels[y*w+x]*257 for x in range(w)] for y in range(h)]
    power, r = 55000, min(128, max(1, min(w,h)//18))
    for frame in range(frames):
        x = (w-1)*(90-abs((frame+15)%180-90))//90
        y = (h-1)*(60-abs((frame+30)%120-60))//60
        mean = sum(a[y])//w
        power = (3*power + min(65535, max(24000, 49000 + 2*(18000-mean))))//4
        for step in range(2):
            wall = [0]*(w+2)
            b = [wall] + [[0]+row+[0] for row in a] + [wall]
            a = [[(4*b[j][i]+b[j][i-1]+b[j][i+1]+b[j-1][i]+b[j+1][i])//8
                  for i in range(1,w+1)] for j in range(1,h+1)]
            if step == 0:
                for u,v,t in ((x,y,power), (w-1-x,h-1-y,3*power//4)):
                    for j in range(max(0,v-r), min(h,v+r+1)):
                        for i in range(max(0,u-r), min(w,u+r+1)):
                            d = (i-u)**2+(j-v)**2
                            if d<r*r:
                                a[j][i] = max(a[j][i], t*(r*r-d)//(r*r))
    return [t for row in a for t in row]


class ThermalTest(GpuTest):
    def test_multi_image_host(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = tools.host("thermal", "vulkan")
            inputs = {}
            for w,h in ((7,3), (1,1), (97,65), (2,31)):
                path = root / f"{w}x{h}.png"
                grey = [(i*37+4)%256 for i in range(w*h)]
                tools.save_png(path, w, h, b"".join(bytes((v,v,v,255)) for v in grey))
                inputs[path] = (w, h, reference(w, h, grey, 5))
            previous = None
            for mode in ("auto", "device"):
                out = root / mode
                p = subprocess.run([app,"--device",self.device,"--storage",mode,"--headless","--frames","5",
                                    "--out",out,*inputs], text=True, capture_output=True)
                log = p.stdout + p.stderr
                self.assertEqual(p.returncode, 0, log)
                self.assertNotRegex(log, "SYNC-HAZARD|VUID-|Validation Error")
                self.assertEqual(log.count("Vulkan:"), 1)
                self.assertIn("frames=20,", log)
                for path, (w,h,expected) in inputs.items():
                    data = (out / (path.stem + ".pgm")).read_bytes()
                    hdr = f"P5\n{w} {h}\n65535\n".encode()
                    self.assertTrue(data.startswith(hdr))
                    self.assertEqual(list(struct.unpack(f">{w*h}H",data[len(hdr):])), expected)
                image = (out / "preview.png").read_bytes()
                self.assertTrue(image.startswith(b"\x89PNG"))
                if previous:
                    self.assertEqual(image, previous)
                previous = image

            from .test_app import build, run
            viewer = build(root, tools.example("thermal/viewer.vg"), "vulkan")
            out = root / "viewer"
            p = run(viewer, "vulkan", "--headless", "--frames", "5", "--out", out, *inputs)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotRegex(p.stdout + p.stderr, "VUID-|SYNC-HAZARD|Validation Error")
            self.assertIn("frames=20,", p.stderr)
            self.assertTrue(previous == (out/"preview.png").read_bytes())
            for path in inputs:
                name = path.stem + ".pgm"
                self.assertEqual((root/"auto"/name).read_bytes(), (out/name).read_bytes())

    def test_stencil_import_in_standalone_vg(self):
        src = """import "diffusion.vg";
cpu void main() {
    Array<int,2> a(2,2); Array<int,2> b(2,2);
    a[0,0]=40; diffuse(a,&b);
    for (int i=0; i<4; ++i) print(b[i/2,i-i/2*2]);
}"""
        values, _ = self.run_program(src, source_path=tools.example("thermal") / "other.vg")
        self.assertEqual(values, [20,5,5,0])
