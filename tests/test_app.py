"""Build and move a real application. No compiler or project directory at run time."""
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import launched
from .gpu import APPLICATIONS, DEVICE
from .test_domains import BASE, FILL


def build(root, source, target, *flags):
    out = root / ("package-" + target)
    subprocess.run([tools.VG, "build", source, "--target", target, "--out", out, *flags], check=True, timeout=60)
    moved = root / ("detached " + target)
    shutil.copytree(out, moved)
    return moved / (source.stem + tools.EXE)


def run(exe, target, *args, timeout=None):
    device = ["--device", DEVICE or "RTX"] if target == "vulkan" else []
    env = dict(os.environ, PATH=os.path.join(os.environ.get("SystemRoot", ""), "System32") if os.name == "nt" else "")
    env.pop("VULKAN_SDK", None)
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
    @each(APPLICATIONS)
    def test_preview_without_present(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "app.vg"
            source.write_text(f'import "{(tools.LIB / "image.vg").as_posix()}";\n'
                              'cpu void main() { previewPath("old.png"); print(42); }', encoding="utf8")
            app = build(root, source, target)
            old = root / "old.png"
            old.write_bytes(b"keep")
            result = run(app, target, "--headless")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("No image presented", result.stderr)
            self.assertEqual(old.read_bytes(), b"keep")
            self.assertFalse((root / "preview.png").exists())

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan")
    def test_raw_programs_load_their_own_native_functions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, hook = root/"app.vg", root/"hook.c"
            src.write_text(launched("extern cpu int answer(); cpu void main() { print(answer()); }"))
            # Rebuild in place, then change directories without restarting the launcher.
            service = tools.SERVERS[tools.launcher("vulkan")]
            server = None
            for name, value in (("one", 11), ("one", 22), ("one", 11), ("two", 22)):
                hook.write_text(f'''#include "vg_native.h"
int32_t vg_ext_answer(vg_context* ctx, int32_t* result) {{ *result = {value}; return 0; }}
''')
                out = root / name
                subprocess.run([tools.VG, "build", src, "--target", "vulkan", "--native", hook, "--out", out],
                               check=True)
                path = out / "resources" if value == 11 else "resources"
                cmd = [tools.launcher("vulkan"), "--raw", path, "--device", DEVICE or "RTX", "--headless"]
                p = tools.start(cmd, out)
                self.assertEqual(p.returncode, 0, p.stdout)
                self.assertNotRegex(p.stdout, b"VUID-|SYNC-HAZARD|Validation Error")
                self.assertIn(str(value).encode(), p.stdout.splitlines())
                current = tools.servers[tools.server_key(service)]
                if server is not None:
                    self.assertIs(server, current)
                server = current

    def test_binary_float_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "binary.vg"
            src.write_text(f'import "{(tools.HERE/"lib/system.vg").as_posix()}";\n' + """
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
            exe = build(root, src, "native")
            path = root / "values.bin"
            p = run(exe, "native", path, "write")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("0.75", p.stdout)
            self.assertEqual(path.read_bytes(), bytes.fromhex("0000a03f00000000000000bf00000000"))
            for bad in (b"", b"abc", bytes(20), bytes.fromhex("0000807f") + bytes(12)):
                path.write_bytes(bad)
                p = run(exe, "native", path)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("E0301", p.stderr)

    def test_run_text_round_trip_and_malformed_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, out = root/"text.vg", root/"program"
            src.write_text(f'import "{(tools.HERE/"lib/system.vg").as_posix()}";\n' + r"""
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
            result = subprocess.run([tools.VG, "run", src, "--target", "native", "--out", out,
                                     "--", file, "文件内容"], capture_output=True, encoding="utf8", errors="replace")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('文件内容\n"VG"', result.stdout)
            exe = out / ("text"+tools.EXE)
            file.write_bytes(("ab\x1acd" + os.linesep + "ef").encode())
            self.assertIn("ab\x1acd\nef\n", run(exe, "native", file).stdout)
            # The C library of MinGW would expand this to file names.
            self.assertIn("Cannot open *.txt", run(exe, "native", "*.txt").stderr)
            for bad in (b"bad\x00text", b"\xed\xa0\x80", b"\xf0\x90", b"\xc0\x80"):
                file.write_bytes(bad)
                result = run(exe, "native", file)
                self.assertNotEqual(result.returncode, 0, bad)
                self.assertIn("VG E0301  extern readText", result.stderr)

    @each(APPLICATIONS)
    def test_every_text_knows_its_length(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, file = root/"length.vg", root/"long.txt"
            src.write_text(f'import "{(tools.HERE/"lib/system.vg").as_posix()}";\n' + launched("""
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
"""), encoding="utf8")
            text = "4 é\n" * 110000
            file.write_text(text, encoding="utf8")
            result = run(build(root, src, target), target, file, "文字", timeout=20)  # Reads each byte only once.
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([int(x) for x in re.findall(r"(?m)^-?\d+$", result.stdout)],
                             [3, 169, 0, 6, 151, 7, 151, 6, 169, 0, 3, 99, 3, 10, 4, 48, 42, 1, 3, 119, 14, 114, 3, 119,
                              550000, sum(text.encode())])

    @each(APPLICATIONS)
    def test_cpp_calls_vg_calls_native_and_failure_does_not_publish(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            module = Path(shutil.copytree(tools.host("bridge", target).with_suffix(".vg"), root/"bridge.vg"))
            log = subprocess.check_output([tools.host("bridge", target), module, DEVICE or "RTX"], text=True)
            self.assertIn("10\n", log)
            self.assertIn("VG E0301  extern scale: bad scale", log)
            self.assertIn("app.vg:2:", log)
            self.assertIn("retained=7", log)
            self.check_other_modules(root, module, target)

    def check_other_modules(self, root, module, target):
        """The same host runs a newer module if its functions have the same signatures."""
        program = tools.host("bridge", target)
        def run(code, target=target):
            (root/"newer.vg").write_text(code)
            subprocess.run([tools.VG, "module", root/"newer.vg", "--target", target, "--export", "change",
                            "--out", module], check=True)
            return subprocess.run([program, module, DEVICE or "RTX"], capture_output=True, text=True)

        extern = "extern cpu float scale(inout Array<int> x, float k);"
        change = "cpu float change(Array<int>& data, float k) { return scale(data,k); }"
        moved = "\n\ncpu float change(Array<int>& a, float by) { if (by < 0) return a[9]; return twice(scale(a,by)); }\n\n"
        moved += "cpu float twice(float x) { return 2*x; }\n" + extern.replace("x, float k", "list, float factor")
        result = run(moved)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("20\n", result.stdout)
        self.assertIn("change: VG E0201", result.stdout)
        self.assertIn("newer.vg:3:", result.stdout)
        self.assertNotIn("app.vg", result.stdout)
        for name, code in {
            "result": extern + "cpu int change(Array<int>& data, float k) { scale(data,k); return 1; }",
            "parameter": extern + "cpu float change(Array<int>& data, int k) { return scale(data,k); }",
            "read-only": extern + "cpu float change(Array<int> a, float k) { Array<int> x = a; return scale(x,k); }",
            "extern result": extern.replace("float scale", "int scale") + change,
            "extern parameter": extern.replace("float k", "int k") + change.replace("(data,k)", "(data,1)"),
            "another extern": extern + "extern cpu int more(); " + change.replace("data,k)", "data,k)*more()"),
            "extern access": extern.replace("inout", "out") + change,
        }.items():
            with self.subTest(name):
                result = run(code)
                self.assertEqual((result.returncode, result.stdout), (1, ""))
                self.assertIn("The module in bridge.vg has other functions than this program was compiled for. "
                              "Compile the program again.", result.stderr)
        with self.subTest("target"):
            other = "native" if target == "vulkan" else "vulkan"
            self.assertIn("has other functions", run(extern + change, other).stderr)

    @each(APPLICATIONS)
    def test_c_abi_and_prior_faults(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, c = root/"app.vg", root/"hooks.c"
            src.write_text(f'import "{(tools.HERE/"lib/system.vg").as_posix()}";\n'+SOURCE, encoding="utf8")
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
