"""Public module boundaries: imports and a C++ program that owns its main loop."""
from contextlib import nullcontext
from functools import cache
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .gpu import GpuTest
from .programs import parse, products, text
from .test_app import APPLICATIONS, DEVICE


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
             '^VG E0101  b.vg:2:2  Cannot read ../missing.vg\n     import "../missing.vg";\n     \\^$'),
            ('import "a\0b.vg";', "^VG E0101  b.vg:1:8  Expected a UTF-8 string without NUL\n    import \"a b.vg\";\n"),
            (f'import "{"a"*40000}.vg";', "^VG E0101  b.vg:1:1  Cannot read aaa"),
            ('import missing;', '^VG E0101  b.vg:1:1  Expected import "path.vg";\n'),
            ('import ".";', "^VG E0101  b.vg:1:1  Cannot read .\n"),
            (b'// \xff', '^VG E0101  a.vg:2:1  b.vg is not UTF-8\n    import "b.vg";\n'),
            ('int 变;', "^VG E0101  b.vg:1:5  Only comments and strings can contain 变"),
            ('cpu int bad() {\n return missing;\n}', "^VG E0101  b.vg:2:9 in bad.*missing"),
            ("cpu int a(){return 2;}", "^VG E0101  app.vg:2:12  Duplicate declaration a")):
            if code is not None:
                self.put("b.vg", code)
            with self.subTest(error[:60]), self.assertRaisesRegex(ValueError, error):
                self.load('import "a.vg";\ncpu int a(){return 1;} cpu void main(){}')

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
        self.assertEqual(re.findall("error: #error (.*)", result.stderr), [
            f'"vg: {name} is a macro in this program, give the export another name"' for name in ("EOF", "stdin")])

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


def build_app(project, out, target="app", backend="vulkan", env=None):
    compiler = ["-DCMAKE_CXX_COMPILER=cl"] if env else []
    tools.cmake(project, out, target, f"-DVG_TARGET={backend}", *compiler, env=env)
    return out / (target + tools.EXE)


class HostArrayTest(unittest.TestCase):
    """A host array has the value semantics of the language in every kind of storage."""

    def test_host_arrays_are_values(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_project(root)
            for backend in APPLICATIONS:
                app = build_app(root, root / backend, backend=backend)
                for storage in ("mapped", "device", "auto") if backend == "vulkan" else ("mapped",):
                    with self.subTest(backend=backend, storage=storage):
                        p = subprocess.run([app, DEVICE or "", storage], text=True, capture_output=True)
                        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                        self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
                        lines = [line for line in p.stdout.splitlines() if ": " in line and "Vulkan" not in line]
                        self.assertEqual(len(lines), 32, p.stdout)
                        self.assertFalse([line for line in lines if len(set(line.split(": ")[1:])) > 1])

    def write_project(self, root):
        (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app ops.vg copy keep put first keepPut mirror turn pick both exchange select total heavy)
""")
        (root / "ops.vg").write_text("""
Array<int> saved(2);
Array<int> row(2);
cpu void copy(Array<int> a, Array<int>& b) { b = a; }
cpu void keep(Array<int> a) { saved = a; }
cpu void put(Array<int>& a, int v) { a[0] = v; }
cpu int first() { return saved[0]; }
cpu void keepPut(Array<int>& a, int v) { saved = a; a[0] = v; }
cpu void exchange(Array<int>& a) { Array<int> t = a; a = saved; saved = t; }
cpu void mirror(Array<int> a, Array<int>& b) { for (int i=0; i<b.length(); ++i) b[i] = a[a.length()-1-i]; }
gpu void turn(Array<int>& b, Array<int> a) {
    parallel for (int i : range(b.length())) b[i] = a[a.length()-1-i];
}
gpu bool good(int x) { return x > 2; }
gpu void large(Array<int>& b) { b = filter(row, good); }
cpu void pick(Array<int> a, Array<int>& b) { row = a; large(&b); }
Array<int> source = {0,1,2,3,4,5,6,7};
Array<int> chosen(8);
gpu bool high(int x) { return x > 4; }
gpu void choose() { chosen = filter(source, high); }
cpu void select(Array<int>& a) { choose(); a = chosen; }
gpu int added(Array<int> a) { return sum(a); }
cpu int total(Array<int> a) { return added(a); }
gpu int weigh(Array<int> a, int n) {
    Array<int> kept = filter(a, good);
    Array<int> twice(2*n);
    parallel for (int i : range(kept.length())) twice[n+i] = kept[i];
    return sum(twice);
}
cpu int heavy(Array<int> a, int n) { return weigh(a, n); }
cpu void both(Array<int> a, Array<int>& b, Array<int>& c) { b = a; pick(a, &c); }
""")
        (root / "main.cpp").write_text(r"""
#include "vg_module.hpp"
#include <iostream>
using Ints = std::vector<int>;
std::string show(const Ints& a) {
    std::string s;
    for (size_t i = 0; i < std::min(a.size(), size_t(5)); ++i) s += std::to_string(a[i]) + " ";
    return s;
}
void expect(const char* name, const Ints& got, const Ints& want) {
    std::cout << name << ": " << (got == want ? show(want) : show(got) + "(wrong)") << ": " << show(want) << "\n";
}
void refuse(const char* name, auto body) {
    std::string got = "accepted";
    try { body(); } catch (const std::exception& e) { got = e.what(); }
    const bool refused = got.find("VG E0202  host output length changed") != got.npos;
    std::cout << name << ": " << (refused ? "E0202" : got) << ": E0202\n";
}
int main(int, char** argv) try {
    vg::run({.device=argv[1], .storage=argv[2]}, [](vg::Module& m) {
        for (int n : {2, 20000}) {
            const Ints a(n, 1);
            Ints b(n, 8);
            m.copy(a, b);
            expect("copy between spans", b, a);
            auto r = m.array(a), s = m.array(Ints(n, 8)), t = s;
            m.copy(r, s);
            m.put(r, 9);
            expect("copy between persistent arrays", m.values(s), a);
            expect("copied handle", m.values(t), a);
            expect("temporaries as long as a span", {m.heavy(Ints(n, 3), n)}, {3*n});
        }
        auto r = m.array(Ints{1,2});
        m.keep(r);
        m.put(r, 9);
        expect("saved from a persistent array", {m.first()}, {1});
        expect("persistent array after the save", m.values(r), {9,2});
        Ints a{3,4};
        m.keepPut(a, 9);
        expect("saved from a span", {m.first()}, {3});
        expect("span after the save", a, {9,4});

        Ints next{5,6};
        m.exchange(a);
        m.exchange(next);
        expect("swapped with stored values", {a[0], a[1], next[0], next[1], m.first()}, {3,4,9,4,5});
        auto held = m.array(Ints{7,8});
        m.exchange(held);
        m.put(held, 1);
        expect("persistent array swapped with stored values", {m.values(held)[0], m.values(held)[1], m.first()}, {1,6,7});

        Ints b{1,2,3}, c{1,2,3};
        auto p = m.array(b), q = m.array(b);
        m.mirror(b, b);
        m.turn(c, c);
        m.mirror(p, p);
        m.turn(q, q);
        expect("same span, CPU", b, {3,2,1});
        expect("same span, GPU", c, {3,2,1});
        expect("same persistent array, CPU", m.values(p), {3,2,1});
        expect("same persistent array, GPU", m.values(q), {3,2,1});

        const Ints all{5,6}, some{1,5};
        Ints x{7,8}, y{7,8};
        auto z = m.array(x);
        m.pick(all, x);
        m.pick(all, z);
        expect("filter result that fits", x, all);
        expect("filter result that fits a persistent array", m.values(z), all);
        Ints three(3);
        auto same = m.array(three);
        m.select(three);
        m.select(same);
        expect("filter result of a larger array", three, {5,6,7});
        expect("filter result of a larger array in a persistent one", m.values(same), {5,6,7});
        // Its length is fixed again, and no longer the one of the filter.
        expect("sum of that array", {m.total(same)}, {18});
        m.turn(three, same);
        expect("length of that array in a shader", three, {7,6,5});
        m.turn(same, same);
        expect("that array as both arguments", m.values(same), {7,6,5});
        m.keep(same);
        m.put(same, 9);
        expect("that array after a save", {m.first(), m.total(same)}, {7,20});
        m.exchange(same);
        expect("that array swapped with a stored value", {m.total(same), m.first()}, {18,9});
        x = y;
        refuse("short filter result", [&] { m.pick(some, x); });
        refuse("second of two results", [&] { m.both(some, x, y); });
        expect("spans after an error", {x[0], x[1], y[0], y[1]}, {7,8,7,8});
        refuse("short filter result in a persistent array", [&] { m.pick(some, z); });
        expect("sum after an error", {m.total(z)}, {5});
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
""")


FAILURES = """
import "LIB/system.vg"; import "LIB/input.vg";
extern cpu int twice(int x, inout Array<int> a);
struct Big { FIELDS };
int calls = 0;
Array<int> saved = {5,6};
Array<Big> many(2);
cpu int count(int x) { calls += x; saved[1] += x; return calls*100 + saved[1]; }
cpu int inner(Array<int> a, int i) { return a[i]; }
cpu int pick(Array<int> a, int i) {
    Array<int> copy = a;
    return inner(copy, i);
}
cpu int total(Array<int> a, int n) {
    int s = 0;
    for (int i=0; i<n; ++i) s += a[i];
    return s;
}
gpu void gather(Array<int>& a, int k) { parallel for (int i : range(2)) a[i] = a[i+k]; }
cpu int native(Array<int>& a, int x) { return twice(x, a); }
cpu int words(int n) {
    if (startsWith("vg" + intString(n), "vg-") == 1) fail("negative");
    return parseInt(intString(n)) + 1;
}
cpu int big(int x) {
    many[0].f999 = x;
    Big b = many[0];
    b.f2 = b.f999 + 1;
    many[1] = b;
    return many[1].f2*100 + many[1].f999;
}
extern cpu void lose(out Array<int> a, int bad);
Array<int> shared = {1,2,3};
cpu void share(Array<int> a) { shared = a; }
cpu int first() { return shared[0]; }
cpu void tryIt(Array<int>& a, int bad) { lose(a, bad); }
gpu int plus(int x, int y) { return x + y; }
gpu void zip(Array<int> a, Array<int> b, Array<int>& r) { r = map(a, b, plus); }
gpu bool high(int x) { return x > 2; } gpu void keepHigh(Array<int> a, Array<int>& r) { r = filter(a, high); }
cpu void shrink(Array<int>& a) { Array<int> old = a; keepHigh(old, &a); }
gpu void addAll(Array<int>& a) { parallel for (int i : range(a.length())) a[i] += 1; }
cpu void addEach(Array<int>& a) { for (int i=0; i<a.length(); ++i) a[i] += 1; }
gpu void twofold(Array<int>& a) { Array<int> w(a.length()); Array<int> s = scan(a); w = map(a, s, plus); a = map(w, a, plus); }
Array<int> few(4); gpu void flip(Array<int>& a) { parallel for (int i : range(a.length())) a[i] = a[a.length()-1-i]; }
cpu void vary(Array<int> a) { keepHigh(a, &few); flip(&few); }
Array<int> keys = {1,0}; gpu void scatter(Array<int>& a) { parallel for (int i : range(a.length())) a[keys[i]] = i; }
cpu int input(int code) { return 1000*keyDown(code) + windowWidth() + hasWindow(); }
extern cpu void fail(int code);
cpu void stop(int code) { fail(code); }
""".replace("FIELDS", " ".join(f"int f{i};" for i in range(1200)))
FAILURES_HOST = r"""
#include "vg_module.hpp"
extern "C" int32_t vg_ext_twice(vg_context* ctx, int32_t x, int32_t* a, int32_t n, int32_t* result) {
    a[0] = 2*x;
    *result = n;
    return x < 0 ? vg_error(ctx, "too small") : 0;
}
extern "C" int32_t vg_ext_lose(vg_context* ctx, int32_t* a, int32_t n, int32_t bad) {
    for (int i = 0; i < n; ++i) a[i] = i + 1;
    return bad ? vg_error(ctx, "lost") : 0;
}
extern "C" int32_t vg_ext_fail(vg_context*, int32_t code) { return code; }
int left(const char* device), right(const char* device);
void attempt(const char* name, auto body) {
    std::cout << name << ": ";
    try { std::cout << body() << "\n"; }
    catch (const std::exception& e) { std::cout << e.what() << "\n"; }
}
int main(int, char** argv) try {
    std::cout << "left " << left(argv[1]) << " right " << right(argv[1]) << "\n";
    vg::Input keys;
    keys.down[65] = true;
    keys.width = 640;
    for (int session : {1, 2}) {
        vg::run({.device=argv[1], .input=session == 1 ? &keys : nullptr}, [&](vg::Module& m) {
            std::cout << "session " << session << " " << m.input(65) << "\n";
            auto a = m.array(std::vector<int>{1,2,3,4});
            std::vector<int> b{1,2,3,4};
            auto gather = [&](int k) { m.gather(b, k); return b[0]; };
            auto kept = [&] { std::cout << "kept: " << b[0] << " " << m.values(a)[3] << "\n"; };
            attempt("count", [&] { return m.count(1); });
            for (int i : {4, 4, 3}) attempt("pick", [&] { return m.pick(a, i); });
            for (int n : {5, 5, 4}) attempt("total", [&] { return m.total(a, n); });
            for (int k : {9, 9}) attempt("gather", [&] { return gather(k); });
            kept();
            attempt("gather", [&] { return gather(1); });
            for (int x : {-1, -1}) attempt("native", [&] { return m.native(b, x); });
            kept();
            attempt("native", [&] { return m.native(b, 7); });
            kept();
            for (int n : {-3, 41}) attempt("words", [&] { return m.words(n); });
            attempt("big", [&] { return m.big(4); });
            attempt("count", [&] { return m.count(2); });
            auto c = m.array(std::vector<int>{17,18,19});
            m.share(c);
            for (int bad : {1, 0}) {
                attempt("lose", [&] { m.tryIt(c, bad); return "done"; });
                std::cout << "shared: " << m.values(c)[0] << " " << m.values(c)[2] << " " << m.first() << "\n";
            }
            attempt("zip", [&] { m.zip(std::vector<int>{4,4,4}, std::vector<int>{4,4}, c); return "done"; });
            m.share(c);
            attempt("zip", [&] { m.zip(std::vector<int>{4,4,4}, std::vector<int>{4,4}, c); return "done"; });
            std::cout << "kept: " << m.values(c)[0] << " " << m.values(c)[2] << "\n";
            auto none = m.array(std::vector<int>{1,2});
            attempt("shrink", [&] { m.shrink(none); return "done"; });
            for (int k = 0; k < 7; ++k) {
                m.share(none);
                attempt("empty", [&] {
                    k == 0 ? m.addAll(none) : k == 1 ? m.addEach(none) : k == 2 ? m.scatter(none) :
                    k == 3 ? m.tryIt(none, 0) : k == 4 ? m.shrink(none) : k == 5 ? m.twofold(none) : m.flip(none);
                    return m.values(none).size();
                });
            }
            attempt("stop", [&] { m.stop(3); return "done"; });
        });
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
"""
SESSION = """count: 107
pick: pick: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:9:45 in inner()
  called from app.vg:12:12 in pick()
pick: pick: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:9:45 in inner()
  called from app.vg:12:12 in pick()
pick: 4
total: total: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:16:34 in total()
total: total: VG E0201  Array index out of bounds (index 4, length 4)
  app.vg:16:34 in total()
total: 10
gather: gather: VG E0201  Array index out of bounds (index 9, length 4)
  app.vg:19:80 in gather()
  iteration 0
gather: gather: VG E0201  Array index out of bounds (index 9, length 4)
  app.vg:19:80 in gather()
  iteration 0
kept: 1 4
gather: 2
native: native: VG E0301  extern twice: too small
  called from app.vg:20:47 in native()
native: native: VG E0301  extern twice: too small
  called from app.vg:20:47 in native()
kept: 2 4
native: 4
kept: 14 4
words: words: VG E0301  extern fail: negative
  called from app.vg:22:54 in words()
words: 42
big: 504
count: 309
lose: tryIt: VG E0301  extern lose: lost
  called from app.vg:36:42 in tryIt()
shared: 17 19 17
lose: done
shared: 1 3 17
zip: zip: VG E0202  Expected equal array lengths (3 vs 2)
  app.vg:38:59 in zip()
zip: zip: VG E0202  Expected equal array lengths (3 vs 2)
  app.vg:38:59 in zip()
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
  called from app.vg:49:27 in stop()
"""
# Both modules have the same functions, and both callbacks have the same type.
SIDE = """
#include "vg_module.hpp"
#include <functional>
int NAME(const char* device) {
    int result = 0;
    std::function<void(vg::Module&)> body = [&](vg::Module& m) { result = m.step(1); };
    vg::run({.device=device}, body);
    return result;
}
"""


class SessionTest(unittest.TestCase):
    @each({f"{backend} {compiler}": (backend, compiler) for backend in APPLICATIONS for compiler in ("default", "msvc")})
    def test_calls_after_failures(self, name, backend, compiler):
        """One program with three modules."""
        env = None
        if compiler == "msvc" and not (env := msvc()):
            self.skipTest("requires Visual C++")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / ("项目 é" if env else "project")  # MinGW can only open file names in the code page.
            root.mkdir()
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
add_library(left STATIC left.cpp)
vg_add_module(left left.vg step)
add_library(right STATIC right.cpp)
vg_add_module(right right.vg step)
add_executable(app main.cpp "{tools.LIB.as_posix()}/system.cpp" "{tools.LIB.as_posix()}/input.cpp")
target_link_libraries(app PRIVATE left right)
vg_add_module(app app.vg count pick total gather native words big share first tryIt
    zip shrink addAll addEach scatter twofold flip vary input stop)
""")
            for side, k in (("left", 100), ("right", 200)):
                (root / f"{side}.vg").write_text(f"cpu int step(int k) {{ return {k} + k; }}")
                (root / f"{side}.cpp").write_text(SIDE.replace("NAME", side))
            (root / "app.vg").write_text(FAILURES.replace("LIB", tools.LIB.as_posix()))
            (root / "main.cpp").write_text(FAILURES_HOST)
            app = build_app(root, root / "build", backend=backend, env=env)
            if os.name == "nt":  # The frame of big needs more than one page of the stack.
                self.assertIn(b"___chkstk_ms", (root / "build/app.vg/app.o").read_bytes())
            p = subprocess.run([app, DEVICE or ""], text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
            lines = [line for line in p.stdout.replace("GPU array", "Array").splitlines() if not line.startswith("    ")]
            self.assertEqual("\n".join(lines) + "\n", "left 101 right 201\n"
                             "session 1 1640\n" + SESSION + "session 2 1440\n" + SESSION)


class ExternalTest(GpuTest):
    def test_a_second_vulkan_instance_leaves_the_first_one_usable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
target_compile_features(app PRIVATE cxx_std_20)
target_include_directories(app PRIVATE $<TARGET_PROPERTY:vg_vulkan,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(app PRIVATE ${{CMAKE_DL_LIBS}})
""")
            (root / "main.cpp").write_text("""
#include "vk.hpp"
int main() {
  loadVulkan();
  const char* surface = VK_KHR_SURFACE_EXTENSION_NAME;
  auto open = [&](uint32_t extensions) {
    auto instance = vk::createInstanceUnique({.enabledExtensionCount = extensions,
                                              .ppEnabledExtensionNames = &surface});
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
    return instance;
  };
  const auto window = open(1), compute = open(0);
  return VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySurfaceKHR ? 0 : 1;
}
""")
            subprocess.run([build_app(root, root / "build", backend="vulkan")], check=True)

    def test_cpp_owns_data_and_reuses_one_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app app.vg scale bump nextValue order scatter total corner pieces basics sky)
""")
            (root / "app.vg").write_text("""
import "ops.vg";
int n=0;
cpu int nextValue(int delta) { n+=delta; return n; }
cpu int two(int a, int b) { return a*10+b; }
Array<int> marks = {1,2};
cpu int mark(Array<int>& a) { a[1]=9; return 1; }
gpu void keep(Array<int>& a, int x) { parallel for (int i:range(1)) a[i]=x; }
cpu int order() {
    Array<int> old = marks;
    keep(&old,marks[mark(&marks)]);
    return two(two(nextValue(1),n),old[0]);
}
cpu void bump(Array<int>& a) { a[0]+=7; }
gpu int sumOf(Array<int> a) { return sum(a); }
cpu int total(Array<int> a) { return sumOf(a); }
Array<float> seen(1);
gpu void ramp(Image<float>& p) {
    parallel for (int y, int x : range(p.length(0),p.length(1))) p[y,x] = 10*y+x;
}
gpu void look(Image<float> p) { parallel for (int i : range(1)) seen[i] = p[1,2]; }
gpu void lookUp(Images<float> m) { parallel for (int i : range(1)) seen[i] = cube(m,vec3(0,1,0)); }
gpu void lookLayer(Images<float> m) { parallel for (int i : range(1)) seen[i] = m[i+1][9,18]; }
cpu float sky(int layers) { Images<float> m(layers,2,2); clear(m,3); lookUp(m); return seen[0]; }
Array<int> table = {4,-5,6};
mat4 camera;
struct Look { float near; mat4 view; };
Array<Look> looks(1);
Array<mat4> turns(2);
cpu float columns() {
    looks[0].view.y = vec4(1,2,3,4); looks[0].view.y.w += 1; turns[1].z.x = 6;
    mat4 m = looks[0].view; m.x = m.y; m.x.zw = vec2(7,8);
    return m.x.z*100 + looks[0].view.y.w*10 + turns[1].z.x - (turns[1]*m).x.x;
}
gpu float shade(vec3 v) { return mix(1,3,fract(v.x))+smoothstep(0,1,v.y)+step(0.5,v.z)+max(v.x,0); }
cpu float basics(int k) {
    string s = "abc"; bool late = false;
    Array<int> list = {k,max(k,table[2]),abs(table[1])};
    camera = perspective(vec3(0,0,2),vec3(0),1,1.5,1,9);
    vec4 p = inverse(camera)*(camera*vec4(0.25,1,0.5,1));
    for (int i=0; i<s.length(); ++i) late = late || s[i] == 99;
    return late ? shade(vec3(p.x,p.y,p.z))+float(list[1]*10+list[2])+columns() : 0;
}
Image<vec4> paper(vec4(1));
gpu void lookPaper(Image<vec4> c) { parallel for (int i : range(1)) seen[i] = c[0,0].x; }
cpu float corner(int n) {
    Image<vec4> page = paper;
    clear(paper,vec4(0));
    lookPaper(paper);
    float black = seen[0];
    lookPaper(page);
    float white = seen[0];
    Image<float> p(n+8,n+17);
    Image<float> q = p;
    ramp(&q);
    look(p);
    float before = seen[0];
    Images<float> m(2,n+8,n+17);
    m[1] = q;
    m = mipmaps(m);
    lookLayer(m);
    float layer = seen[0];
    Images<float> sky(6,1,2);
    sky = mipmaps(sky);
    clear(sky.level(1),3);
    lookUp(sky.level(1));
    return 100*before+layer+1000*seen[0]+white-black;
}
gpu void below(Image<float> a, Image<float>& b) {
    parallel for (int y, int x : range(b.length(0),b.length(1))) b[y,x] = a[a.length(0)-1-y,x]+1;
}
cpu int second() { return 1; }
cpu float pieces() {
    Images<float> m(3,2,3);
    m = mipmaps(m);
    ramp(&m[second()].level(0));
    Images<float> old = m;
    below(m[1].level(0), &m.level(second()-1)[second()]);
    m[2].level(0) = m[1].level(0);
    clear(m[2].level(1), 5);
    m[0].level(1) = m[2].level(second());
    below(m[0].level(1), &m[1].level(1));
    look(m[2].level(0));
    float sum = seen[0];
    look(old.level(second()-1)[second()]);
    sum += 100*seen[0];
    lookSmall(m[1].level(1));
    return sum + 1000*seen[0] + 10000*m.levels();
}
gpu void lookSmall(Image<float> p) { parallel for (int i : range(1)) seen[i] = p[0,0]; }
gpu void scatter(Array<int>& x, int k) {
    parallel for(int i:range(1)) { x[0]=99; x[k]=77; }
}
""")
            (root / "ops.vg").write_text("""
gpu void scale(Array<float> src, Array<float>& dst, float factor) {
    parallel for (int i:range(src.length())) { dst[i]=factor*src[i]; }
}
""")
            (root / "main.cpp").write_text(r'''
#include "vg_module.hpp"
#include <iostream>
int main(int argc, char** argv) try {
    vg::run({.device="RTX", .storage=argv[1], .report=true}, [&](auto& app) {
        std::vector<int> a{5,6};
        if (argc>2) {
            try { app.scatter(a,3); }
            catch (...) { std::cout << "retained=" << a[0] << "\n"; throw; }
            std::cout << "escaped\n"; return;
        }
        app.bump(a);
        std::cout << a[0] << " " << a[1] << "\n";
        for (int n : {3, 20000, 2}) {
            const std::vector<float> v(n,1.5f);
            std::vector<float> out(n+1,11);
            app.scale(v, out, 2.f);
            std::cout << out[n-1] << " " << out[n] << " " << app.nextValue(2) << "\n";
            app.scale(out, out, 3.f);
            std::cout << out[0] << " " << out[n] << "\n";
        }
        auto state=app.array(a);
        app.bump(state);
        app.bump(state);
        std::cout << app.values(state)[0] << "\n";
        std::vector<float> x(4);
        try { app.scale(std::span(x).first(3),std::span(x).last(3),1.f); }
        catch(const std::exception&) { std::cout << "overlap\n"; }
        try { app.scale(x, std::span(x).first(0),1.f); }
        catch(const std::exception&) { std::cout << "empty\n"; }
        std::cout << "sum=" << app.total(state) << "\ncorner=" << app.corner(2) << "\npieces=" << app.pieces();
        std::cout << "\nbasics=" << app.basics(2) << "\n";
        std::cout << "order=" << app.order() << "\n";
        // This launch fails after its first array is bound.
        try { app.sky(5); } catch(const std::exception& e) { std::cout << e.what() << "\n"; }
        std::cout << "sky=" << app.sky(6) << "\n";
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
'''.replace("RTX", self.device))
            app = build_app(root, root / "build")
            for mode in ("device", "auto"):
                p = subprocess.run([app, mode], cwd=root, text=True, capture_output=True)
                log = p.stdout + p.stderr
                self.assertEqual(p.returncode, 0, log)
                self.assertNotRegex(log, "SYNC-HAZARD|VUID-|Validation Error")
                self.assertIn("12 6\n3 11 2\n9 33\n3 11 4\n9 33\n3 11 6\n9 33\n26\noverlap\nempty", log)
                self.assertEqual(log.count("Vulkan:"), 1)
                self.assertIn("sum=32\ncorner=3109\npieces=27203\nbasics=782.75\norder=779\n", log)
                self.assertIn("VG E0202  cube expects six square images, got [5, 2, 2]", log)
                self.assertIn("\nsky=3\n", log)
                self.assertIn("dispatches=21 ", log)
            p = subprocess.run([app, "device", "fail"], text=True, capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertNotIn("escaped", p.stdout)
            self.assertIn("retained=5", p.stdout)
            self.assertIn("VG E0201", p.stderr)
            self.assertRegex(p.stderr, r"scatter: .*out of bounds.*\n  app\.vg:\d+:\d+ in scatter\(\)")
            # No change to the root or the C++ client. The import must trigger regeneration.
            ops = root / "ops.vg"
            ops.write_text(ops.read_text().replace("factor*src[i]", "factor*src[i]+1"))
            build_app(root, root / "build")
            updated = subprocess.check_output([app, "auto"], text=True)
            self.assertIn("4 11 2\n13 34\n", updated)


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
            app = build_app(tools.example("thermal"), root / "build", "thermal")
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
            self.assertIn("frames=20,", p.stdout)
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
