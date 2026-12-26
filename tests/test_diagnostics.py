"""User-visible effects and source provenance are part of the VG contract."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

import demo
from compiler.frontend import analyze, specialize

STEP = """gpu void step(Array<int> src, Array<int>& dst, int delta) {
    parallel for (int i : range(src.length())) {
        if (i>0) dst[i] = src[i+delta];
    }
}
"""
MAIN = """import "step.vg";
cpu void run(Array<int> a, Array<int>& b, int f) {
    step(a,&b,0);
    step(a,&b,f);
}
cpu void main() {
    Array<int> a(4);
    Array<int> b(4);
    a[3] = 91;
    int f = 0;
    while (nextFrame()) {
        print(42);
        run(a,&b,f);
        print(b[2]);
        ++f;
    }
}
"""
# A statement in four parts, of which the second and the last but one repeat. # is the number of the repetition.
# Then the column where the 201st level begins.
NESTED = {
    "conversions": ("k = ", "int(", "k", ")", ";", 805),
    "calls": ("k = ", "min(", "k", ",2)", ";", 805),
    "last arguments": ("k = ", "max(2,", "k", ")", ";", 1203),
    "parentheses": ("k = ", "(", "k", ")", ";", 205),
    "signs": ("k = ", "- ", "k", "", ";", 405),
    "negations": ("if (", "!", "true", "", ") k = 2;", 205),
    "conditions": ("k = ", "k > 1 ? 1 : ", "2", "", ";", 2401),
    "conditions on the left": ("k = ", "k > 1 ? ", "2", " : 1", ";", 1605),
    "branches": ("", "if (k > 0) ", "k = 2;", "", "", 2205),
    "blocks": ("", "if (k > 0) { ", "k = 2;", " }", "", 2605),
    "chain of else if": ("", "if (k > 1) k = 3; else ", "k = 2;", "", "", 4593),
    "loops": ("", "for (int i#=100; i#<101; ++i#) ", "k = 2;", "", "", 7378),
}
PLACES = ("cpu void main() { int k = 1;\n%s\nprint(k); }",
          "Array<int> a(4); gpu void f() { parallel for (int i : range(4)) { int k = i;\n%s\na[i] = k; } }\n"
          "cpu void main() { f(); }")


def nested(form, count):
    before, opening, core, closing, after, _ = NESTED[form]
    return before + "".join(opening.replace("#", str(100 + i)) for i in range(count)) + core + closing*count + after


class DiagnosticTest(unittest.TestCase):
    def test_nesting(self):
        """The statement itself is one level, and so is the parallel loop around it."""
        failed = []

        def compile_all():
            for form in NESTED:
                for place, levels in zip(PLACES, (199, 198)):
                    try:
                        ir = demo.parse(place % nested(form, levels))
                        demo.codegen.assets(ir)
                        demo.compile_object(ir)
                    except Exception as error:
                        failed.append((form, place, repr(error)))

        compile_all()
        worker = Thread(target=compile_all)  # Its stack is smaller.
        worker.start()
        worker.join()
        self.assertEqual(failed, [])
        for form, (*_, column) in NESTED.items():
            with self.subTest(form), self.assertRaisesRegex(
                    ValueError, f"E0101  <source>:2:{column} in main.*Nested deeper than 200 levels"):
                analyze(PLACES[0] % nested(form, 200))

    def test_every_statement_and_operand_counts(self):
        setup = ("Images<float> im(1,4,4); Array<float> a(4);\n"
                 "gpu void g(auto& a, int k) { parallel for (int i : range(4)) a[i] = k; }\n"
                 "gpu int h(int i) { return i; }\ncpu void main() { f(); }\n")
        for source, levels in (
                (setup + "gpu void f() { g(&a, %s); }", 199),
                (setup + "gpu void f() { Array<int> t(%s); t = map(t,h); }", 199),
                (setup + "gpu void f() { parallel for (int i : range(4)) a[i] = sample(im[%s],vec2(0)); }", 196),
                (setup + "gpu void f() { parallel for (int i : range(4)) a[i] = at(im); }\n"
                 "gpu float at(Images<float> m) { return sample(m[%s],vec2(0)); }", 197),
                ("cpu void main() {}\nint k = %s;", 200)):
            with self.subTest(source):
                analyze(source % ("("*levels + "1" + ")"*levels))
                with self.assertRaisesRegex(ValueError, "E0101  .*Nested deeper than 200 levels"):
                    analyze(source % ("("*(levels + 1) + "1" + ")"*(levels + 1)))

    def test_an_expansion_keeps_the_level_of_its_call(self):
        source = "gpu int one(int x) { return x; }\nint k = one(1) + " + "("*201 + "1" + ")"*201 + ";\ncpu void main() {}"
        with self.assertRaisesRegex(ValueError, "E0101  <source>:2:219  Nested deeper than 200 levels"):
            analyze(source)

    def test_all_forms_count_together(self):
        source = PLACES[0] % ("if (k > 0) "*67 + "k = " + "int(-("*44 + "%s" + "))"*44 + ";")
        analyze(source % "k")
        with self.assertRaisesRegex(ValueError, "E0101  <source>:2:1007 .*Nested deeper than 200 levels"):
            analyze(source % "(k)")

    def test_long_expressions(self):
        chain = "gpu auto f0(auto x) { return x; }\n" + "".join(
            f"gpu auto f{i}(auto x) {{ return f{i-1}(x)+1; }}\n" for i in range(1, 1000))
        for source, place in ((PLACES[0] % ("k = " + "k + "*20000 + "1;"), "2:1 in main"),
                              (PLACES[1] % ("k = " + "k + "*20000 + "1;"), "2:1 in f"),
                              (chain + PLACES[0] % "k = f999(k);", r"\d+:\d+ in f\d+"),
                              (chain + PLACES[1] % "k = f999(k);", r"\d+:\d+ in f\d+")):
            with self.subTest(place), self.assertRaisesRegex(
                    ValueError, rf"E0101  <source>:{place}\(\)  This expression is too long"):
                demo.parse(source)

    def test_expressions_around_the_limit(self):
        """Where it lies depends on the system."""
        for count in (700, 800, 1000, 1500, 2500):
            with self.subTest(count):
                try:
                    ir = demo.parse(PLACES[1] % ("k = " + "k + "*count + "1;"))
                    demo.codegen.assets(ir)
                    demo.compile_object(ir)
                except ValueError as error:
                    self.assertRegex(str(error), r"^VG E0101  <source>:2:1 in f\(\)  This expression is too long")

    def test_unfinished_strings_and_comments(self):
        for source, place, message in (
                ('gpu auto f(auto x) { return ";\n}\nint a变 = 1;', "1:29", "Expected a UTF-8 string"),
                ('import "a.vg\n;', "1:8", "Expected a UTF-8 string"),
                ('cpu void f() { print("a\\"); }', "1:22", "Expected a UTF-8 string"),
                ("int k = 1;\n  /* 一 */ /* 二 *", "2:11", "This comment has no end")):
            with self.subTest(source), self.assertRaisesRegex(ValueError, f"E0101  <source>:{place}  {message}"):
                analyze(source + "\ncpu void main() {}")

    def test_only_comments_and_strings_leave_ascii(self):
        for body, column, message in (
                ("int a变 = 1;", 6, r"Only comments and strings can contain 变 \(U\+53D8\)"),
                ("int k = １;", 9, r"Only comments and strings can contain １ \(U\+FF11\)"),
                ("int\u3000k = 1;", 4, r"Only comments and strings can contain \u3000 \(U\+3000\)"),
                # Columns count characters.
                ('string s = "中文　１"; /* 变 */ print(k);', 34, "Unknown variable k"),
                ('print("中文);', 7, "Expected a UTF-8 string")):
            with self.subTest(body), self.assertRaisesRegex(ValueError, f"E0101  <source>:2:{column} .*{message}"):
                analyze("cpu void main() {\n" + body + "\n}")
        with self.assertRaisesRegex(ValueError, "E0101  <source>:1:29  Only comments"):
            analyze("gpu auto f(auto x) { return 变; } cpu void main() {}")

    def test_line_endings(self):
        source = "// 一\ncpu void main() {\n    print(q);\n}\n"
        for text in (source.replace("\n", "\r\n"), source.replace("\n", "\r"), "\ufeff" + source):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                analyze(text)
            self.assertEqual(str(caught.exception), "VG E0101  <source>:3:11 in main()  Unknown variable q\n"
                             "        print(q);\n              ^")

    def test_location_survives_rewriting_without_affecting_identity(self):
        source = STEP + MAIN.split("\n", 1)[1]
        ir = analyze(source)
        for target in ("native", "vulkan"):
            loop = specialize(ir, target).functions["step"].body[0]
            valid, = (n for n in loop.walk() if n.op == "valid" and n.args[-2].op == "+")
            self.assertEqual((valid.site.line, valid.site.column), (3, 27))
            self.assertEqual(valid.site.function, "step")
        self.assertEqual(ir.functions["step"].body, analyze("\n" + source).functions["step"].body)

    def test_compile_error(self):
        with self.assertRaisesRegex(ValueError, r"(?s)VG E01\d\d.*oops.vg:2:\d+.*missing.*\^"):
            analyze("cpu void main() {\n    print(missing);\n}", source_path=Path("oops.vg"))

    def test_statements_and_operators(self):
        for body, column, message in (
                ("if (i > 0) break;", 12, "break requires a sequential loop"),
                ("s = 1.0 % 2;", 12, "% requires integer operands"),
                ("s = s << (s > 1);", 17, "<< requires integer operands"),
                ("if (!s) s = 1;", 7, "! requires a boolean operand"),
                ("s = ~(s > 1);", 13, "~ requires an integer operand"),
                ("if (s && s > 1) s = 1;", 15, "&& requires boolean operands")):
            with self.subTest(body), self.assertRaisesRegex(ValueError, f"E0101 .*:2:{column} .*{re.escape(message)}"):
                analyze("gpu void run() { parallel for (int i : range(4)) { int s = 0;\n" + body +
                        "\n} }\ncpu void main() { run(); }")
        for body in ("if (x > 0) return 1;", "if (x > 0) return 1; else x = 2;", "if (x > 0) x = 1; else return 1;"):
            with self.subTest(body), self.assertRaisesRegex(ValueError, "E0101.*Missing return from f"):
                analyze("cpu int f(int x) { " + body + " }\ncpu void main() { f(1); }")

    def test_code_in_the_wrong_place(self):
        """The message names the rule that the program breaks, not a consequence."""
        setup = "struct R { int k; }; Array<int> a(4); gpu bool keep(int i) { return i > 0; }\n"
        for call in ("print(sum(a))", "print(max(a))", "a = scan(a)", "print(dot(a,a))", "a = filter(a,keep)",
                     "a = map(a,keep)"):
            name = re.search(r"(\w+)\(a", call)[1]
            with self.subTest(call), self.assertRaisesRegex(ValueError, f"E0101 .*{name} over an array requires a GPU"):
                analyze(setup + "cpu void main() { " + call + "; }")
        for line in ("vec3 v = vec3(n,1,2);", "bool b = n > 1;", "R r = R{n};", "Image<vec4> c(4,4);",
                     "for (int i=0; i<4; ++i) a[i] = n;", "if (n > 1) a[0] = n;"):
            with self.subTest(line), self.assertRaisesRegex(ValueError, r"E0101 .*:3:1 .*int, float and Array.*got "
                                                            + re.match(r"\w+", line)[0]):
                analyze(setup + "gpu void run(int n) {\n" + line +
                        "\nparallel for (int i : range(4)) a[i] = n; }\ncpu void main() { run(1); }")

    def test_messages_use_the_names_of_the_source(self):
        setup = "Array<int> a(4); gpu bool keep(int i) { return i > 0; }\n"
        for body, message in (
                ("Array<int> n(4); parallel for (int i : range(4)) n[i+4] = 1;", "out of bounds for n "),
                ("Array<int> n(4); parallel for (int i : range(4)) n[0] = 1;", r"conflict on n\[0\]"),
                ("Array<int> n(4); parallel for (int i : range(8)) n[i] = 1;", r"range\(8\) exceeds n length 4")):
            with self.subTest(body), self.assertRaisesRegex(ValueError, "E020. .*" + message):
                specialize(analyze(setup + "gpu int keep2(int i) { return i; }\ngpu void run(Array<int>& t) { " + body +
                                   " }\ncpu void main() { int k = a[0]; Array<int> t(k); run(&t); }"))

    def test_the_message_names_the_cause(self):
        for source, place, message in (
                ("float q = 1 + 2*seconds() + 3;", "1:17", "q: expected a constant expression"),
                ("float q = max(2);", "1:17", "max expects one Array stream"),
                ("gpu float f(float x) { float y = x; return y; }\nfloat q = 1 + f(1)*2;", "2:15", "expected a constant"),
                ("gpu auto f(auto x) { return dFdx(x)*2; }\nfloat q = 1 + f(2.0);", "1:29", "expected a constant"),
                ("cpu void f() { mat3 m = mat3(vec3(1),vec3(1),vec3(1)); }", "1:25", r"mat3 is a struct, write mat3\{...}"),
                ("cpu void f() { Images<vec4> e(1,4,4);\nImages<vec4,f32> p = mipmaps(e); }", "2:20",
                 "p takes the format of its value, leave out f32"),
                ("int r = 4;\ncpu void f() { vec3 r = vec3(1); }", "2:23", "Duplicate variable r, see <source>:1"),
                ("Array<int> r(4);\ngpu void f() { int r = sum(r); }", "2:22", "Duplicate variable r, see <source>:1"),
                ("struct V { vec2 p; }; Mesh<V> r = {{vec2(1)},{vec2(1)},{vec2(1)}};\ncpu void f() { Array<int> r(3); }",
                 "2:28", "Duplicate variable r, see <source>:1"),
                ("struct V { vec2 p; }; Mesh<V> m = {{vec2(1)},{vec2(1)},{vec2(1)}};\n"
                 "gpu vec4 bad(V v) { return vec4(v.p, dFdx(v.p.x), 1); }\ngpu void f(Image<vec4>& image) {\n"
                 "parallel for (auto f : rasterize(m, bad, target(image))) f.emit(vec3(1)); }", "4:1",
                 "bad requires a fragment of a draw")):
            call = "Image<vec4> image(4,4); f(&image);" if "rasterize" in source else ""
            with self.subTest(source), self.assertRaisesRegex(ValueError, f"E0101  <source>:{place} .*{message}"):
                analyze(source + f"\ncpu void main() {{ {call} }}")

    def test_image_read_points_at_sample(self):
        from .test_demo import EYE, COPY, DRAW
        with self.assertRaisesRegex(ValueError, r"VG E0101.*image.vg:9:12.*pic read before first write"):
            analyze(EYE + COPY + DRAW, source_path=Path("image.vg"))

    def test_missing_target_points_at_the_end(self):
        for source, place in (
                ("Array<float> o(4);\nparallel for (int i : range(4)) o[i] = mix(0.0, 1.0, i);\n", "3:1"),
                ("struct V { vec4 p; }; Mesh<V> t = { {vec4(0)},{vec4(1)},{vec4(2)} };\ngpu vec4 at(V v) { return v.p; }\n"
                 "gpu void run() { parallel for (auto f : rasterize(t, at, depthOnly(shadow))) f.emit(); }\n"
                 "cpu void main() { print(rotateY(vec3(1),seconds()).x); run(); }\n", "5:1")):
            with self.subTest(place), self.assertRaisesRegex(ValueError, f"E0101  <source>:{place}  Expected a target"):
                analyze(source)

    def test_specialized_call_site(self):
        source = """Array<int> a(4);
gpu void shift(auto& src, int k) {
    parallel for (int i:range(1)) { src[k]=1; }
}
gpu void parent(int x) {
    shift(&a,x);
}
cpu void main() { parent(5); }"""
        ir = specialize(analyze(source, source_path=Path("expand.vg")))
        self.assertIn("expanded from expand.vg:6:5 in parent()", ir.sites[0])
        self.assertIn("site 0 expand.vg:3:37 in shift()", ir.dump(locations=True))

    def test_conflict_points_to_the_repeated_store(self):
        src = """Array<int> a(4);
gpu void bad() {
    parallel for (int i : range(4)) {
        a[0] = i;
    }
}
cpu void main() { bad(); }"""
        with self.assertRaisesRegex(ValueError, r"VG E0203.*bad.vg:4:9.*conflict"):
            specialize(analyze(src, source_path=Path("bad.vg")))

    def fail_program(self, source, expected, trace=(), frames=1):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "step.vg").write_text(STEP)
            app = root / "app.vg"
            app.write_text(source)
            targets = ["native"]
            if os.getenv("VG_TEST_VULKAN"):
                targets.append("vulkan")
            for target in targets:
                with self.subTest(target=target):
                    cmd = [sys.executable, "-B", demo.__file__, app, "--target", target,
                           "--frames", str(frames), "--out", root / target]
                    if target == "vulkan":
                        cmd.extend(["--device", os.environ["VG_TEST_VULKAN"]])
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    log = f"exit {p.returncode}\n{p.stdout}"
                    self.assertNotEqual(p.returncode, 0, log)
                    self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error|Traceback|returned non-zero")
                    self.assertNotRegex(log, r"(?m)^(Vulkan:|\d+ kernel )")
                    self.assertEqual(re.findall(r"(?m)^-?\d+$", log), list(trace), log)
                    for part in expected:
                        self.assertIn(part, log)
                    self.assertEqual(log.count("VG E02"), 1, log)

    def test_error_precedes_print(self):
        self.fail_program(MAIN, ["VG E0201", "step.vg:3:27", "src[i+delta]", "^",
                                 "index 4", "length 4", "iteration 3", "frame 2",
                                 "app.vg:4:", "app.vg:13:"], ["42", "0", "42"], 3)

    def test_cpu_bounds(self):
        self.fail_program("""cpu void main() {
    Array<int> a(2);
    print(a[-1]);
}""", ["VG E0201", "app.vg:3:11", "index -1", "length 2", "a[-1]"])

    def test_runtime_capacity(self):
        self.fail_program("""cpu void main() {
    int n=0;
    Array<int> a(n);
    print(91);
}""", ["VG E0202", "app.vg:3:18", "positive array length", "count 0"])

    def test_missing_capacity(self):
        with self.assertRaisesRegex(ValueError, r"VG E0202.*size.vg:1:12.*Cannot infer capacity for a"):
            analyze("Array<int> a;\ncpu void main() { print(a.length()); }", source_path=Path("size.vg"))

    def test_unrelated_print_is_an_observation(self):
        self.fail_program(MAIN.replace("print(b[2]);", "print(777);"),
                          ["VG E0201", "step.vg:3:27", "frame 2"], ["42", "777", "42"], 3)

    def test_range(self):
        self.fail_program("""gpu void copy(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) { dst[i] = src[i]; }
}
cpu void main() { Array<int> a(4); Array<int> b(2); copy(a,&b); }
""", ["VG E0202", "count 4", "length 2", "app.vg:2:", "app.vg:4:"])

    def test_range_element(self):
        self.fail_program("""Array<int> w(3);
gpu void run(int k) {
    parallel for (int i : range(w[k])) w[i] = 1;
}
cpu void main() { run(3); }""", ["VG E0201", "app.vg:3:33 in run()", "index 3", "length 3", "app.vg:5:"])

    def test_stream_shape(self):
        with self.assertRaisesRegex(ValueError, r"VG E0202.*shapes.vg:4:.*equal lengths"):
            analyze("""Array<int> a(2);
Array<int> b(3);
gpu int ident(int i) { return i; }
gpu void run() { b=map(a,ident); }
cpu void main() { run(); }
""", source_path=Path("shapes.vg"))

    def test_store_on_exit(self):
        self.fail_program("""Array<int> a(8);
gpu void store(int x) {
    parallel for (int i : range(8)) { if (i==3) a[x] = i; }
}
cpu void main() { store(8); }
""", ["VG E0201", "app.vg:3:", "a[x]", "index 8", "iteration 3", "app.vg:5:"])

    def test_bulk_host_access_uses_element_site(self):
        self.fail_program("""cpu void main() {
    Array<int> a(2);
    for (int j=0; j<3; ++j)
        print(a[j]);
}""", ["VG E0201", "app.vg:4:15", "index 2", "length 2"], ["0", "0"])

    def test_gather_preserves_origin(self):
        self.fail_program("""Array<int> a(4);
Array<int> selected;
Array<int> out(1);
gpu bool keep(int n) { return n>0; }
gpu void choose() { selected = filter(a,keep); }
gpu void save(int n) { parallel for(int i:range(1)) { out[i]=n; } }
cpu void main() {
    a[0]=7;
    choose();
    int old=selected[1];
    save(old);
    print(91);
}
""", ["VG E0201", "app.vg:10:13", "selected[1]", "index 1", "length 1"])

    def test_collective_reports_logical_item(self):
        self.fail_program("""Array<int> data(4);
Array<int> table(1);
int total = 0;
gpu int lookup(int k) { return table[k]; }
gpu void run() { total = sum(map(data,lookup)); }
cpu void main() { data[3]=2; run(); print(total); }""",
                          ["VG E0201", "app.vg:4:32", "lookup()", "index 2", "length 1", "iteration 3"])

    def test_checked_launch_history_is_bounded(self):
        self.fail_program("""Array<int> a(2);
gpu void write(int k) {
    parallel for (int i : range(1)) { a[k] = i; }
}
cpu void main() {
    for (int i=0; i<1025; ++i) write(0);
    write(2);
    write(1);
    print(91);
}""", ["VG E0201", "app.vg:3:", "index 2", "length 2", "app.vg:7:"])

    def test_conflict(self):
        self.fail_program("""gpu void move(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) { dst[0] = src[i]; }
}
cpu void main() { Array<int> a(4); move(a,&a); }
""", ["VG E0203", "parallel access conflict", "app.vg:2:", "app.vg:4:"])

    @unittest.skipUnless(os.getenv("VG_TEST_VULKAN"), "requires Vulkan")
    def test_graphics_fault_prevents_presentation(self):
        """The first frame is fine. In the second, one vertex or one pixel reads past the end."""
        src = """struct Point { vec2 p; float id; };
Mesh<Point> screen = { {vec2(-1,-1),0}, {vec2(3,-1),1}, {vec2(-1,3),2} };
Array<float> a(2);
gpu vec4 project(Point v, int k) {
    return vec4(v.p,0.5+VERTEX,1);
}
gpu int here(vec2 p) { return int(p.x>700.0)*int(p.x<701.0)*int(p.y>500.0)*int(p.y<501.0); }
gpu void draw(Image<vec4>& image, Depth& z, int k) {
    parallel for (auto f : coverage(map(screen.vertices,project,k),screen.vertices,target(image,z))) {
        f.emit(vec3(PIXEL));
    }
}
cpu void main() {
    int k = 0;
    while (nextFrame()) {
        Image<vec4> image(vec4(0));
        Depth z(1);
        print(k);
        draw(&image,&z,k);
        present(image);
        print(91);
        ++k;
    }
}"""
        for vertex, pixel, line, place in (("a[int(v.id)*k]", "0.0", 5, "vertex 2"),
                                           ("0.0", "a[2*k*here(f.pixel)]", 10, r"pixel \(700, 500\)")):
            with self.subTest(place), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "scene.vg"
                path.write_text(src.replace("VERTEX", vertex).replace("PIXEL", pixel))
                p = subprocess.run([sys.executable, "-B", demo.__file__, path, "--headless", "--frames", "3",
                                    "--out", folder, "--device", os.environ["VG_TEST_VULKAN"]],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertNotEqual(p.returncode, 0, p.stdout)
                self.assertNotRegex(p.stdout, r"VUID-|SYNC-HAZARD|Validation Error")
                self.assertEqual(re.findall(r"(?m)^\d+$", p.stdout), ["0", "91", "1"], p.stdout)
                self.assertRegex(p.stdout, r"(?s)VG E0201.*index 2, length 2"
                                           rf".*scene\.vg:{line}:.*frame 2\n  {place}\n")
                self.assertFalse(path.with_suffix(".png").exists())
