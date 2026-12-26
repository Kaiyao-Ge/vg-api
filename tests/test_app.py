"""Build and move a real application. No compiler or project directory at run time."""
import importlib.util
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import demo
from .cases import each
from .test_domains import BASE, FILL

DEVICE = os.environ.get("VG_TEST_VULKAN")
BACKENDS = ("cpu-ref", "vulkan") if DEVICE else ("cpu-ref",)
HAS_LLVM = importlib.util.find_spec("llvmlite") is not None or (demo.HERE / "build/llvm/llvmlite").is_dir()
APPLICATIONS = tuple(os.environ.get("VG_TEST_TARGETS", "").split()) or BACKENDS + (("native",) if HAS_LLVM else ())
CLI = [sys.executable, "-B", demo.HERE / "vg.py"]


def build(root, source, target, *flags):
    if target != "cpu-ref":
        demo.build(target)  # A launcher from before a runtime edit would hide it.
    out = root / ("package-" + target)
    subprocess.run([*CLI, "build", source, "--target", target, "--out", out, *flags], check=True)
    moved = root / ("detached " + target)
    shutil.copytree(out, moved)
    return moved / (source.stem + demo.EXE.suffix)


def run(exe, target, *args, timeout=None):
    device = ["--device", DEVICE or "RTX"] if target == "vulkan" else []
    env = dict(os.environ, PATH=os.path.join(os.environ.get("SystemRoot", ""), "System32") if os.name == "nt" else "")
    for key in ("VG_PYTHON", "VULKAN_SDK"):
        env.pop(key, None)
    return subprocess.run([exe, *device, *args], cwd=exe.parent.parent, env=env,
                          capture_output=True, text=True, encoding="utf8", errors="replace", timeout=timeout)


NATIVE = r"""
#include "vg_native.h"
#include <stdio.h>
int32_t vg_ext_update(vg_context* c, int32_t* x, int32_t n, float* y, int32_t m, int32_t* r) {
    if (m!=1) return vg_error(c,"bad length");
    *y = 1.25f;
    for (int i=0; i<n; ++i) x[i] += 10;
    *r = n;
    return 0;
}
int32_t vg_ext_check(vg_context* c, const int32_t* x, int32_t n, int32_t* b, int32_t m) {
    puts("entered check");
    if (n && m) *b = x[0];
    return vg_error(c,"rejected");
}
"""
SOURCE = BASE + r"""
extern cpu int update(inout Array<int> x, out Array<float> y);
extern cpu void check(in Array<int> a, out Array<int> b);
gpu void bad(Array<int>& a, int k) { parallel for (int i:range(1)) { a[i] = a[k]; } }
gpu void apply(Array<int>& a) { parallel for (int i:range(a.length())) { a[i] += 2; } }
cpu string echo(string s) { return "你好 " + s; }
cpu void main() {
    FILL
    Array<float> result(1);
    choose(3);
    print(update(selected,result));
    apply(&selected);
    print(selected[2]);
    print(result[0]);
    choose(0);
    print(update(selected,result));
    string op = argument(0);
    print(echo(op));
    if (op==op || parseInt("unused")==1) {
        if (op!=op && parseInt("unused")==1) fail("wrong arm");
    }
    if (op=="alias") { Array<int> saved=data; check(data,data); print(saved[0]); }
    if (op=="fail") check(data,selected);
    if (op=="bounds") { bad(&data,200); writeText("should-not-exist","bad"); }
}
""".replace("FILL", FILL)


class ApplicationTest(unittest.TestCase):
    def test_binary_float_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "binary.vg"
            src.write_text(f'import "{(demo.HERE/"lib/system.vg").as_posix()}";\n' + """
cpu void main() {
    string file = argument(0);
    if (argumentCount() == 2) {
        Array<float> a(2);
        a[0] = 1.25;
        writeFloats(file,a);
        a[0] = -0.5;
        appendFloats(file,a);
    }
    Array<float> b = loadFloats(file,4);
    print(b[0]+b[2]);
}
""", encoding="utf8")
            exe = build(root, src, "cpu-ref")
            path = root / "values.bin"
            p = run(exe, "cpu-ref", path, "write")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("0.75", p.stdout)
            self.assertEqual(path.read_bytes(), bytes.fromhex("0000a03f00000000000000bf00000000"))
            for bad in (b"", b"abc", bytes(20), bytes.fromhex("0000807f") + bytes(12)):
                path.write_bytes(bad)
                p = run(exe, "cpu-ref", path)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("E0301", p.stderr)

    def test_run_text_round_trip_and_malformed_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, out = root/"text.vg", root/"program"
            src.write_text(f'import "{(demo.HERE/"lib/system.vg").as_posix()}";\n' + r"""
cpu void main() {
    string path = argument(0);
    if (argumentCount() > 1) {
        string text = "a\u001ab\r\nc\rd\n\n";
        writeText(path,text);
        if (readText(path) != text) fail("changed");
        writeText(path,argument(1));
        appendText(path,"\n\"VG\"");
    }
    print(readText(path));
}
""", encoding="utf8")
            file = root / "input.txt"
            result = subprocess.run([*CLI, "run", src, "--target", "cpu-ref", "--out", out,
                                     "--", file, "文件内容"], capture_output=True, encoding="utf8", errors="replace")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('文件内容\n"VG"', result.stdout)
            exe = out / ("text"+demo.EXE.suffix)
            file.write_bytes(("ab\x1acd" + os.linesep + "ef").encode())
            self.assertIn("ab\x1acd\nef\n", run(exe, "cpu-ref", file).stdout)
            for bad in (b"bad\x00text", b"\xed\xa0\x80", b"\xf0\x90", b"\xc0\x80"):
                file.write_bytes(bad)
                result = run(exe, "cpu-ref", file)
                self.assertNotEqual(result.returncode, 0, bad)
                self.assertIn("VG E0301  extern readText", result.stderr)

    @each(APPLICATIONS)
    def test_every_text_knows_its_length(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, file = root/"length.vg", root/"long.txt"
            src.write_text(f'import "{(demo.HERE/"lib/system.vg").as_posix()}";\n' + """
cpu string twice(string s) { s += s; return s; }
cpu string either(int n, string s) { if (n > 0) return s; return "é\\n"; }
cpu void show(string s) { print(s.length()); if (s.length() > 0) print(s[s.length()-1]); }
cpu void main() {
    show("né"); show(""); show(argument(1)); show("a" + argument(1)); show(twice("né")); show(twice(""));
    show(either(1,"abc")); show(either(0,"abc")); show(argumentCount() > 5 ? "x" : intString(-120));
    print(parseInt("4" + intString(2))); print(startsWith(twice("ab"),"aba"));
    string s = "old and longer"; string kept = s; s = "new"; show(s); show(kept); s = s; show(s);
    string text = readText(argument(0));
    int n = 0;
    for (int i=0; i<text.length(); ++i) n += text[i];
    print(text.length()); print(n);
}
""", encoding="utf8")
            text = "4 é\n" * 110000
            file.write_text(text, encoding="utf8")
            result = run(build(root, src, target), target, file, "文字", timeout=20)  # One look at each byte.
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([int(x) for x in re.findall(r"(?m)^-?\d+$", result.stdout)],
                             [3, 169, 0, 6, 151, 7, 151, 6, 169, 0, 3, 99, 3, 10, 4, 48, 42, 1, 3, 119, 14, 114, 3, 119,
                              550000, sum(text.encode())])

    @each(BACKENDS)
    def test_cpp_calls_vg_calls_native_and_failure_does_not_publish(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(bridge LANGUAGES CXX)
add_subdirectory("{demo.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(bridge main.cpp)
vg_add_module(bridge ops.vg change)
""")
            (root/"ops.vg").write_text("""
extern cpu float scale(inout Array<int> x, float k);
cpu float change(Array<int>& data, float k) { return scale(data,k); }
""")
            (root/"main.cpp").write_text(r"""
#include "vg_module.hpp"
#include "vg_native.h"
extern "C" int32_t vg_ext_scale(vg_context* ctx, int32_t* x, int32_t n, float k, float* result) {
    for (int i=0; i<n; ++i) x[i] = int(x[i]*k);
    if (k < 0) return vg_error(ctx, "bad scale");
    *result = float(x[n-1]);
    return 0;
}
int main() {
    vg::run({}, [](auto& m) {
        auto a = m.array(std::vector<int>{3,4});
        std::cout << m.change(a, 2.5f) << '\n';
        try { m.change(a, -1); }
        catch (const std::exception& e) { std::cout << e.what() << '\n'; }
        std::cout << "retained=" << m.values(a)[0] << '\n';
    });
}
""")
            out = root/target
            demo.cmake("-S", root, "-B", out, "-G", "Ninja", "-DVG_TARGET="+target,
                       "-DPython3_EXECUTABLE="+sys.executable, "-DCMAKE_BUILD_TYPE=Release")
            demo.cmake("--build", out, "--target", "bridge")
            log = subprocess.check_output([out/("bridge"+demo.EXE.suffix)], text=True)
            self.assertIn("10\n", log)
            self.assertIn("VG E0301  extern scale: bad scale", log)
            self.assertIn("ops.vg:3:", log)
            self.assertIn("retained=7", log)

    @each(BACKENDS)
    def test_c_abi_and_prior_faults(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, c = root/"app.vg", root/"hooks.c"
            src.write_text(f'import "{(demo.HERE/"lib/system.vg").as_posix()}";\n'+SOURCE, encoding="utf8")
            c.write_text(NATIVE)
            exe = build(root, src, target, "--native", c)
            for op, error in [("文字", ""), ("alias", "VG E0302"),
                              ("fail", "rejected"), ("bounds", "VG E0201")]:
                result = run(exe, target, op)
                msg = f"exit {result.returncode}\n" + result.stdout + result.stderr
                self.assertNotRegex(msg, "VUID-|SYNC-HAZARD|Validation Error")
                self.assertIn("3\n13\n1.25\n0\n你好 "+op, msg, msg)
                self.assertEqual(result.returncode != 0, bool(error), msg)
                if error:
                    self.assertIn(error, msg)
                    self.assertIn("app.vg:", msg)
                self.assertEqual("entered check" in msg, op == "fail", msg)
                self.assertFalse((root/"should-not-exist").exists())
