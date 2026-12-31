"""Strided reads observe current values and report indices in the original array coordinates."""
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import observe
from .gpu import APPLICATIONS, STORAGE, GpuTest
from .programs import products
from .reference import evaluate
from .shaders import host_calls


def reader(name, arrays, load, end, sides="y.length(0),y.length(1)"):
    return f"""gpu void {name}({arrays}, Array<float,2>& y) {{
    parallel for (int n, int o : range({sides})) {{
        float s = 0; for (int i=0; i<{end}; ++i) s += {load}*(n+i*i+1); y[n,o] = s;
    }}
}}
"""


# read and across follow the rows of a matrix. trial prints one result of read.
COMMON = """
cpu void show(Array<float,2> y) { for (int k=0; k<y.length(0)*y.length(1); ++k) print(y[k/y.length(1),k%y.length(1)]); }
""" + reader("read", "Array<float> w, int lanes, int rows, int at, int step, int columns", "w[at+o*step+i]", "columns",
             "lanes,rows")
READ = COMMON + """
gpu void update(Array<float>& w, int n) { parallel for (int k : range(n)) w[k] = w[k]*2+k%7; }
cpu void trial(Array<float> w, int at, int step, int columns, int lanes, int rows) {
    Array<float,2> y(lanes,rows); read(w,lanes,rows,at,step,columns,&y); show(y);
}
cpu void bump(Array<float>& w) { for (int k=0; k<w.length(); k+=3) w[k] += 100; }
cpu void once(int k) { Array<float> t(40); LOOK(t); update(&t,40); LOOK(t); t[4] = k; LOOK(t); }
cpu void main() { Array<float> w(40); for (int k=0; k<40; ++k) w[k] = k*k%23; BODY }
"""
# Tests run bump in C, and the reference runs the function above.
NATIVE = """
#include "vg_native.h"
int32_t vg_ext_bump(vg_context* c, float* w, int32_t n) { for (int k=0; k<n; k+=3) w[k] += 100; return 0; }
"""
LOOK = "trial(w,3,5,5,3,4);"  # The rectangle has the elements 3 to 22.
LOOP = COMMON + """
gpu bool keep(float x) { return x > 2; }
Array<float> data(40); Array<float> kept;
gpu void choose() { kept = filter(data,keep); }
gpu void loop(Array<float> w, Array<float>& u, Array<int> q, Array<float,2> m, int at, int c, Array<float,2>& y) {
    parallel for (int n, int o : range(y.length(0),y.length(1))) { float s = 0; BODY y[n,o] = s; }
}
cpu void main() {
    Array<float> w(40); Array<float> u(40); Array<int> q(40); Array<float,2> m(4,5); Array<float,2> y(3,4);
    for (int k=0; k<40; ++k) { w[k] = k*k%23; u[k] = k*7%11; q[k] = k*5%4; data[k] = k%9; m[k/5%4,k%5] = k*k%19; }
    choose(); loop(w,&u,q,m,2,5,&y); show(y); for (int k=0; k<40; ++k) print(u[k]);
}
"""
EACH = "for (int i=0; i<c; ++i) "
LOOPS = {
    "slice": EACH + "s += w[at+o*c+i]*(i+n);",
    "slice and offsets": "s = w[at+20+o]; " + EACH + "s += w[at+o*c+i]*(i+n);",
    "matrix": EACH + "s += m[o,i]*(i+n);",
    "one rectangle twice": EACH + "s += w[at+o*c+i]*n; for (int j=0; j<c; ++j) s += w[at+o*c+j]*j;",
    "old values of an output": EACH + "s += u[at+o*c+i]; u[n*4+o] = s;",
    "along the rows": EACH + "s += w[at+i*c+o]+m[i%4,o];",
    "uniform": EACH + "s += w[at+n*c+i]+m[n,i];",
    "integers": EACH + "s += q[at+o*c+i];",
    "two rectangles": EACH + "s += w[at+o*c+i]-3*w[at+1+o*c+i];",
    "two arrays": EACH + "s += w[at+o*c+i]*u[at+o*c+i];",
    "columns of the lane": "for (int i=0; i<o; ++i) s += w[at+o*c+i];",
    "base of an outer loop": "for (int j=0; j<2; ++j) " + EACH + "s += w[at+j+o*c+i];",
    "early exit": EACH + "{ if (q[i] == 9) break; s += w[at+o*c+i]; }",
    "condition": "if (q[o] < 9) " + EACH + "s += w[at+o*c+i];",
    "one side of a choice": EACH + "s += q[i] < 9 ? w[at+o*c+i] : 0;",
    "outer loop": "for (int j=0; j<2; ++j) " + EACH + "s += w[at+o*c+i];",
    "backwards": "for (int i=c-1; i>=0; --i) s += w[at+o*c+i];",
    "length on the device": EACH + "s += kept[at+o*c+i];",
    "base of the lane": EACH + "s += w[n+o*c+i];",
    "loaded base": EACH + "s += w[q[1]+o*c+i];",
    "new values of an output": "u[n*4+o] = 1; " + EACH + "s += u[at+o*c+i];",
}

# Each letter identifies the contents that one LOOK observes.
VERSIONS = {
    "whole update": ("LOOK(w) update(&w,40); LOOK(w) LOOK(w)", "abb"),
    "partial update": ("LOOK(w) update(&w,12); LOOK(w) LOOK(w)", "abb"),
    "host write": ("LOOK(w) w[7] = 90; LOOK(w) LOOK(w)", "abb"),
    "host write outside": ("LOOK(w) w[1] = 90; LOOK(w)", "aa"),
    "extern write": ("LOOK(w) LOOK(w) bump(&w); LOOK(w) bump(&w); LOOK(w)", "aabc"),
    "old value, update": ("Array<float> old=w; LOOK(w) update(&w,40); LOOK(old) LOOK(w) LOOK(old) LOOK(w)", "aabab"),
    "old value, host write": ("LOOK(w) Array<float> old=w; w[9] = 90; LOOK(old) LOOK(w) LOOK(old) LOOK(w)", "aabab"),
    "two arrays": ("Array<float> v(40); update(&v,40); for (int r=0; r<2; ++r) { LOOK(w) LOOK(v) } update(&v,40); "
                   "for (int r=0; r<2; ++r) { LOOK(w) LOOK(v) }", "ababacac"),
    "reused memory": ("once(1); once(2);", "abcabd"),
}

# Each rectangle gives base, stride, columns, lanes and rows.
RECTANGLES = ["3,5,5,3,4", "0,5,5,3,4", "5,5,5,3,4", "0,3,9,3,4", "4,3,9,3,10", "16,4,4,4,4", "6,5,4,3,1",
              "6,5,1,3,4", "20,5,5,1,4", "0,1,4,3,4", "0,0,4,3,4", "5,-1,4,3,4", "90,5,0,3,4"]

MATRIX = COMMON + reader("across", "Array<float,2> m, int columns", "m[o,i]", "columns") + reader(
    "along", "Array<float,2> m", "m[i,o]", "m.length(0)") + reader(
    "deep", "Array<float,3> a, int l", "a[l,o,i]", "a.length(2)") + reader(
    "part", "Array<float,2> m, int h, int columns", "m[o,h*columns+i]", "columns") + """
gpu void make(Array<float,2>& m) {
    parallel for (int r, int c : range(m.length(0),m.length(1))) m[r,c] = r*r*5+c*c*3+r*c;
}
gpu void patch(Array<float,2>& m) {
    parallel for (int r, int c : range(m.length(0),m.length(1))) if ((r+c)%3 == 0) m[r,c] = 100+r*10+c;
}
cpu void main() { Array<float,2> m(ROWS,5); Array<float,2> y(3,ROWS); make(&m); BODY }
"""
ACROSS = "across(m,5,&y); show(y); "
# The calls and the number of rows.
MATRICES = {
    "one reader": (ACROSS, 4), "equal axes": (ACROSS, 5), "one row": (ACROSS, 1),
    "partial updates": ("patch(&m); " + ACROSS + "make(&m); " + ACROSS + "patch(&m); " + ACROSS, 4),
    "printed": (ACROSS + "print(m[1,2]);", 4),
    "host write": (ACROSS + "m[1,2] = 700; " + ACROSS + ACROSS, 4),
    "both directions": (ACROSS + "Array<float,2> z(3,5); along(m,&z); show(z); " + ACROSS, 4),
    "shared": ("Array<float,2> old=m; patch(&m); " + ACROSS + "across(old,5,&y); show(y);", 4),
    "reshaped": (ACROSS + "Array<float> f=flatten(m); print(f[7]);", 4),
    "other printed": ("Array<float,2> h(4,5); make(&h); " + ACROSS + "across(h,5,&y); show(y); print(h[1,1]);", 4),
    "three axes": ("print(m[0,0]); Array<float,3> a(2,4,5); for (int k=0; k<40; ++k) a[k/20,k/5%4,k%5] = k*k%31; "
                   "deep(a,1,&y); show(y); deep(a,0,&y); show(y);", 4),
}


def reads(body):
    source = READ.replace("BODY", body)
    return re.sub(r"LOOK\((\w+)\);?", lambda found: LOOK.replace("(w", "(" + found[1]), source)


def matrix(body, rows=4):
    return MATRIX.replace("BODY", body).replace("ROWS", str(rows))


# Only one parallel iteration may fail when we compare the full diagnostic across targets.
ERRORS = {name: (reads(f"LOOK(w) trial(w,{rectangle});"), f"{index}, length 40", lane) for
          name, rectangle, index, lane in (
              ("negative", "-1,5,4,1,4", -1, "(0, 0)"), ("far", "2147483640,5,9,1,1", 2147483640, "(0, 0)"),
              ("offset", "21,5,5,1,4", 40, "(0, 3)"), ("rows", "0,5,5,1,9", 40, "(0, 8)"))}
ERRORS["column"] = (matrix("Array<float,2> z(1,1); across(m,6,&z); show(z);"), "[0, 5], shape [4, 5], axis 1",
                    "(0, 0)")
ERRORS["row"] = (matrix("Array<float,2> z(1,5); across(m,5,&z); show(z);"), "[4, 0], shape [4, 5], axis 0",
                 "(0, 4)")

# These rectangles lie inside the array, but not inside each axis.
ERRORS["next row"] = (matrix("Array<float,2> z(1,1); part(m,0,3,&z); show(z); part(m,1,3,&z); show(z);"),
                      "[0, 5], shape [4, 5], axis 1", "(0, 0)")
ERRORS["next layer"] = (matrix("Array<float,3> a(2,4,5); Array<float,2> z(1,5); for (int k=0; k<40; ++k) a[k/20,k/5%4,k%5] = k; "
                               "deep(a,0,&z); show(z);"), "[0, 4, 0], shape [2, 4, 5], axis 1", "(0, 4)")


class LayoutTest(GpuTest):
    def test_explicit_transpose(self):
        source = """
gpu void columns(Array<float> w, int start, Array<float>& t) { vgTurn(w,start,4,2,&t); }
cpu void main() {
    Array<float> w={99.0,1.0,2.0,3.0,98.0,4.0,5.0,6.0,97.0};
    Array<float> t(6);
    columns(w,1,&t);
    Array<float> saved=t;
    w[5]=42;
    print(int(saved[1]));
    columns(w,START,&t);
    for (int k=0; k<6; ++k) print(int(t[k]));
    print(int(saved[1]));
}
"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source.replace("START", "1"), target, {}), ([4,1,42,2,5,3,6,4], None))
        before, error = self.report(source.replace("START", "3"))
        self.assertEqual(before, (4,))
        self.assertRegex(error, r"^E0201 .*index 9, length 9")

    def test_two_launches(self):
        source = """
gpu void run(Array<float> w, int columns, Array<float,2>& y, Array<float>& z) {
    parallel for (int n, int o : range(y.length(0),y.length(1))) {
        float s=0; for (int i=0; i<columns; ++i) s+=w[o*columns+i]; y[n,o]=s;
    }
    parallel for (int k : range(z.length())) z[k]=k%23;
}
cpu void main() {
    Array<float> w(32); Array<float,2> y(2,4); Array<float> z(32);
    run(w,8,&y,&z); print(y[0,0]); print(z[17]);
}"""
        calls = host_calls(products(source, fuse=False).host, "run")
        self.assertEqual(calls.count("launch"), 2)
        self.check(source)

    def external(self, source, target, storage):
        """Run the C version of bump while the independent interpreter uses its VG equivalent."""
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            source = re.sub("cpu void bump.*", "extern cpu void bump(inout Array<float> w);", source)
            path, hook = Path(folder) / "app.vg", Path(folder) / "hook.c"
            path.write_text(source.replace("bump(&", "bump("))
            hook.write_text(NATIVE)
            subprocess.run([tools.VG, "build", path, "--target", target, "--native", hook, "--out", out],
                           check=True, stdout=subprocess.DEVNULL)
            run = tools.start([tools.launcher(target), "--raw", ".", "--device", self.device, "--storage", storage,
                               "--headless"], out / "resources")
        text = run.stdout.decode()
        self.assertEqual(run.returncode, 0, text)
        self.assertNotRegex(text, "VUID-|SYNC-HAZARD|Validation Error")
        return [float(line) for line in text.splitlines() if re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", line)]

    def check(self, source):
        expected, error = evaluate(source)
        self.assertIsNone(error)
        self.assertTrue(expected)
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {"storage": STORAGE}), (expected, None))

    @each(list(LOOPS))
    def test_loops(self, name):
        self.check(LOOP.replace("BODY", LOOPS[name]))

    def test_rectangles(self):
        self.check(reads("".join(f"trial(w,{r}); " for r in RECTANGLES*2)))

    def test_reader_bindings(self):
        for extra in ("", "+w.length()", "+w[i]"):
            with self.subTest(extra=extra):
                self.check(reads("LOOK(w) LOOK(w)").replace("w[at+o*step+i]", "w[at+o*step+i]" + extra))

    def test_order_of_operations(self):
        """The products are exact and the sums round. Printed numbers would hide differences in the last bits."""
        source = reads("for (int k=0; k<40; ++k) w[k] = k%5==3 ? 67108864.0 : 0.5; LOOK(w)")
        expected, error = evaluate(source)
        self.assertIsNone(error)
        for target in APPLICATIONS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "values.bin"
                save = f'writeFloats("{path.as_posix()}",flatten(y));'
                program = f'import "{(tools.LIB / "system.vg").as_posix()}";\n' + source.replace("show(y);", save)
                self.assertEqual(observe(program, target, {}), ([], None))
                self.assertEqual(path.read_bytes(), struct.pack("<12f", *expected))

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan")
    def test_tiled_image(self):
        source = """
gpu void fill(Array<float>& w, int value) {
    parallel for (int k : range(w.length())) w[k] = value;
}
gpu void read(Array<float> w, int columns, Image<float>& y) {
    parallel for (int n, int o : range(y.length(0),y.length(1))) {
        float s = 0;
        for (int i=0; i<columns; ++i) s += w[o*columns+i];
        y[n,o] = s+n%7+o%5;
    }
}
gpu void unpack(Image<float> y, Array<float,2>& z) {
    parallel for (int n, int o : range(z.length(0),z.length(1))) z[n,o] = y[n,o];
}
cpu void main() {
    Array<float> w(32768); Image<float> y(128,512); Array<float,2> z(128,512);
    fill(&w,1);
    for (int t=0; t<3; ++t) {
        if (t==2) fill(&w,2);
        clear(y,-1.0); read(w,64,&y); unpack(y,&z);
        int errors = 0;
        for (int n=0; n<128; ++n) for (int o=0; o<512; ++o)
            if (z[n,o] != (t==2 ? 128 : 64)+n%7+o%5) ++errors;
        print(errors);
    }
}"""
        self.assertEqual(observe(source, "vulkan", {"storage": STORAGE}), ([0, 0, 0], None))

    @each(VERSIONS)
    def test_versions(self, name, body, contents):
        source = reads(body)
        values, error = evaluate(source)
        self.assertIsNone(error)
        seen = [values[i:i+12] for i in range(0, len(values), 12)]
        self.assertEqual(len(seen), len(contents))
        for x, a in zip(seen, contents):
            self.assertEqual([x == y for y in seen], [a == b for b in contents])
        for target in APPLICATIONS:
            for storage in ({STORAGE, "mapped", "auto"} if target == "vulkan" else {"mapped"}):
                with self.subTest(target=target, storage=storage):
                    if "bump(&" in source:
                        self.assertEqual(self.external(source, target, storage), values)
                    else:
                        self.assertEqual(observe(source, target, {"storage": storage}), (values, None))

    @each(ERRORS)
    def test_errors(self, name, source, index, lane):
        before, error = self.report(source)
        self.assertEqual(evaluate(source), (list(before), "E0201"))
        self.assertRegex(error, rf"(?s)^E0201 .*index {re.escape(index)}\).*iteration {re.escape(lane)}")

    def test_nothing_to_read(self):
        """There are no lanes, no rows or no columns, or the branch with a rectangle that does not fit never runs."""
        body = "Array<float,2> y(3,4); " + "".join(
            f"read(w,{args},&y); show(y); " for args in ("0,4,3,5,5", "0,4,90,5,5", "3,0,3,5,5", "3,4,90,5,0"))
        self.check(reads(body))
        # An empty launch leaves the previous output intact.
        self.check(reads("Array<float,2> y(3,4); read(w,3,4,3,5,5,&y); show(y); "
                         "read(w,0,4,3,5,5,&y); show(y);"))
        branch = LOOP.replace("BODY", "if (n > 9) " + EACH + "s += w[at+30+o*c+i]; s += n+o;")
        self.check(branch)

    def test_snapshot_with_idle_buffer(self):
        source = COMMON + """
cpu void temp(int count) { Array<float> t(count); t[0]=3; print(t[0]); }
cpu void main() {
    Array<float> w(65536); w[0]=1;
    Array<float,2> y(2,256); y[0,0]=0;
    TEMP
    read(w,2,256,0,256,256,&y);
    TEMP
    print(y[0,0]);
    Array<float> old=w;
    w[0]=9;
    read(w,2,256,0,256,256,&y); print(y[0,0]);
    read(old,2,256,0,256,256,&y); print(y[0,0]);
}
"""
        for count in (49152, 262144):
            with self.subTest(count=count):
                for target in APPLICATIONS:
                    self.assertEqual(observe(source.replace("TEMP", f"temp({count});"), target, {}),
                                     ([3, 3, 1, 9, 1], None))

    def test_changing_rectangles(self):
        source = COMMON + """
cpu void main() {
    Array<float> w(131072); w[64]=2;
    Array<float,2> a(1,1); Array<float,2> y(32,512);
    for(int k=0;k<64;++k) read(w,1,1,k,128,128,&a);
    for(int k=0;k<3;++k) read(w,32,512,64,128,128,&y);
    print(y[0,0]);
}
"""
        for target in APPLICATIONS:
            self.assertEqual(observe(source, target, {}), ([2], None))

    def test_large_and_overlapping_strides(self):
        source = COMMON + """
gpu void fill(Array<float>& w) { parallel for (int k : range(w.length())) w[k] = k*7%11; }
cpu void main() {
    Array<float> w(262144); Array<float,2> y(LANES,ROWS);
    fill(&w); for (int k=0; k<6; ++k) read(w,LANES,ROWS,0,STEP,128,&y);
    show(y);
}"""
        for step, lanes, rows in ((128, 32, 256), (128, 8, 2048), (32, 32, 256), (31, 32, 256)):
            with self.subTest(step=step, rows=rows):
                sizes = {"STEP": step, "LANES": lanes, "ROWS": rows}
                program = re.sub("STEP|LANES|ROWS", lambda found: str(sizes[found[0]]), source)
                expected = [sum((o*step + i)*7 % 11 * (n + i*i + 1) for i in range(128))
                            for n in range(lanes) for o in range(rows)]
                for target in APPLICATIONS:
                    values, error = observe(program, target, {})
                    self.assertIsNone(error)
                    for value, exact in zip(values, expected, strict=True):  # print has six digits.
                        self.assertAlmostEqual(value/exact, 1, delta=1e-5)

    @each(MATRICES)
    def test_matrices(self, name, body, rows):
        self.check(matrix(body, rows))
