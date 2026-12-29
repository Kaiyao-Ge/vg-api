"""Copies of a matrix with rows and columns exchanged change neither values nor errors."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import tools
from .cases import each
from .gpu import DEVICE, STORAGE, GpuTest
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
# Bodies of the loop below. Then the array with a copy, and the reasons of the arrays without one.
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
UNKNOWN = "the host does not know the rectangle before the launch"
HIDDEN = "only the device knows the length of the array"
COUNTER = "no counter from 0 moves along the rows"
ANOTHER = "the loop already reads a copy of another rectangle"
SKIPS = "an iteration can skip some of the reads"
LOOPS = {
    "slice": (EACH + "s += w[at+o*c+i]*(i+n);", "w", {}),
    "slice and offsets": ("s = w[at+20+o]; " + EACH + "s += w[at+o*c+i]*(i+n);", "w", {}),
    "matrix": (EACH + "s += m[o,i]*(i+n);", "m", {}),
    "one rectangle twice": (EACH + "s += w[at+o*c+i]*n; for (int j=0; j<c; ++j) s += w[at+o*c+j]*j;", "w", {}),
    "old values of an output": (EACH + "s += u[at+o*c+i]; u[n*4+o] = s;", "u", {}),
    "along the rows": (EACH + "s += w[at+i*c+o]+m[i%4,o];", None, {}),
    "uniform": (EACH + "s += w[at+n*c+i]+m[n,i];", None, {}),
    "integers": (EACH + "s += q[at+o*c+i];", None, {"q": "the elements are not float"}),
    "two rectangles": (EACH + "s += w[at+o*c+i]-3*w[at+1+o*c+i];", "w", {"w": ANOTHER}),
    "two arrays": (EACH + "s += w[at+o*c+i]*u[at+o*c+i];", "w", {"u": ANOTHER}),
    "columns of the lane": ("for (int i=0; i<o; ++i) s += w[at+o*c+i];", None, {"w": UNKNOWN}),
    "base of an outer loop": ("for (int j=0; j<2; ++j) " + EACH + "s += w[at+j+o*c+i];", None, {"w": UNKNOWN}),
    "early exit": (EACH + "{ if (q[i] == 9) break; s += w[at+o*c+i]; }", None, {"w": SKIPS}),
    "condition": ("if (q[o] < 9) " + EACH + "s += w[at+o*c+i];", None, {"w": SKIPS}),
    "one side of a choice": (EACH + "s += q[i] < 9 ? w[at+o*c+i] : 0;", None, {"w": SKIPS}),
    "outer loop": ("for (int j=0; j<2; ++j) " + EACH + "s += w[at+o*c+i];", None, {"w": SKIPS}),
    "backwards": ("for (int i=c-1; i>=0; --i) s += w[at+o*c+i];", None, {"w": COUNTER}),
    "length on the device": (EACH + "s += kept[at+o*c+i];", None, {"kept": HIDDEN}),
    "base of the lane": (EACH + "s += w[n+o*c+i];", None, {"w": UNKNOWN}),
    "loaded base": (EACH + "s += w[q[1]+o*c+i];", None, {"w": UNKNOWN}),
    "new values of an output": ("u[n*4+o] = 1; " + EACH + "s += u[at+o*c+i];", None, {"u": SKIPS}),
}

# Calls, one letter for the contents that each LOOK has to see, and what the launches do with the copies of each array.
VERSIONS = {
    "whole update": ("LOOK(w) update(&w,40); LOOK(w) LOOK(w)", "abb", "made0 made0 reused0"),
    "partial update": ("LOOK(w) update(&w,12); LOOK(w) LOOK(w)", "abb", "made0 made0 reused0"),
    "host write": ("LOOK(w) w[7] = 90; LOOK(w) LOOK(w)", "abb", "made0 made0 reused0"),
    "host write outside": ("LOOK(w) w[1] = 90; LOOK(w)", "aa", "made0 made0"),
    "extern write": ("LOOK(w) LOOK(w) bump(&w); LOOK(w) bump(&w); LOOK(w)", "aabc", "made0 reused0 made0 made0"),
    "old value, update": ("Array<float> old=w; LOOK(w) update(&w,40); LOOK(old) LOOK(w) LOOK(old) LOOK(w)", "aabab",
                          "made0 reused0 made1 reused0 reused1"),
    "old value, host write": ("LOOK(w) Array<float> old=w; w[9] = 90; LOOK(old) LOOK(w) LOOK(old) LOOK(w)", "aabab",
                              "made0 reused0 made1 reused0 reused1"),
    "two arrays": ("Array<float> v(40); update(&v,40); for (int r=0; r<2; ++r) { LOOK(w) LOOK(v) } update(&v,40); "
                   "for (int r=0; r<2; ++r) { LOOK(w) LOOK(v) }", "ababacac",
                   "made0 made1 reused0 reused1 reused0 made1 reused0 reused1"),
    "reused memory": ("once(1); once(2);", "abcabd", None),
}

# The rectangles are at, step, columns, lanes and rows. The first ones get a copy.
COPIED = ["3,5,5,3,4", "0,5,5,3,4", "5,5,5,3,4", "0,3,9,3,4", "4,3,9,3,10", "16,4,4,4,4", "6,5,4,3,1", "6,5,1,3,4",
          "20,5,5,1,4"]
ORIGINAL = ["0,1,4,3,4", "0,0,4,3,4", "5,-1,4,3,4", "90,5,0,3,4"]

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
# The calls, the number of rows, and how many copies the readers make.
MATRICES = {
    "one reader": (ACROSS, 4, 1), "equal axes": (ACROSS, 5, 1), "one row": (ACROSS, 1, 1),
    "partial updates": ("patch(&m); " + ACROSS + "make(&m); " + ACROSS + "patch(&m); " + ACROSS, 4, 3),
    "printed": (ACROSS + "print(m[1,2]);", 4, 1),
    "host write": (ACROSS + "m[1,2] = 700; " + ACROSS + ACROSS, 4, 2),
    "both directions": (ACROSS + "Array<float,2> z(3,5); along(m,&z); show(z); " + ACROSS, 4, 1),
    "shared": ("Array<float,2> old=m; patch(&m); " + ACROSS + "across(old,5,&y); show(y);", 4, 2),
    "reshaped": (ACROSS + "Array<float> f=flatten(m); print(f[7]);", 4, 1),
    "other printed": ("Array<float,2> h(4,5); make(&h); " + ACROSS + "across(h,5,&y); show(y); print(h[1,1]);", 4, 2),
    "three axes": ("print(m[0,0]); Array<float,3> a(2,4,5); for (int k=0; k<40; ++k) a[k/20,k/5%4,k%5] = k*k%31; "
                   "deep(a,1,&y); show(y); deep(a,0,&y); show(y);", 4, 2),
}


def reads(body):
    source = READ.replace("BODY", body)
    return re.sub(r"LOOK\((\w+)\);?", lambda found: LOOK.replace("(w", "(" + found[1]), source)


def matrix(body, rows=4):
    return MATRIX.replace("BODY", body).replace("ROWS", str(rows))


# The source, the subscripts and the lane of the message, and what the launches do with copies before it.
# Only one parallel iteration may fail when we compare the full diagnostic across targets and layouts.
ERRORS = {name: (reads(f"LOOK(w) trial(w,{rectangle});"), f"{index}, length 40", lane, "made0") for
          name, rectangle, index, lane in (
              ("negative", "-1,5,4,1,4", -1, "(0, 0)"), ("far", "2147483640,5,9,1,1", 2147483640, "(0, 0)"),
              ("offset", "21,5,5,1,4", 40, "(0, 3)"), ("rows", "0,5,5,1,9", 40, "(0, 8)"))}
ERRORS["column"] = (matrix("Array<float,2> z(1,1); across(m,6,&z); show(z);"), "[0, 5], shape [4, 5], axis 1",
                    "(0, 0)", "")
ERRORS["row"] = (matrix("Array<float,2> z(1,5); across(m,5,&z); show(z);"), "[4, 0], shape [4, 5], axis 0",
                 "(0, 4)", "")

# These rectangles lie inside the array, but not inside each axis.
ERRORS["next row"] = (matrix("Array<float,2> z(1,1); part(m,0,3,&z); show(z); part(m,1,3,&z); show(z);"),
                      "[0, 5], shape [4, 5], axis 1", "(0, 0)", "made0 made0")
ERRORS["next layer"] = (matrix("Array<float,3> a(2,4,5); Array<float,2> z(1,5); for (int k=0; k<40; ++k) a[k/20,k/5%4,k%5] = k; "
                               "deep(a,0,&z); show(z);"), "[0, 4, 0], shape [2, 4, 5], axis 1", "(0, 4)", "")


def plan(source):
    """The batches that `vg check` reports."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "app.vg"
        path.write_text(source)
        run = subprocess.run([tools.VG, "check", path, "--plan", "--json", "--target", "vulkan"], capture_output=True,
                             encoding="utf8", check=True)
    return json.loads(run.stdout)["entries"][0]["plan"]


class LayoutHostTest(unittest.TestCase):
    def test_temporary_handle(self):
        """A later dispatch in the same function can need the memory of the cached copy."""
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
        self.assertIn("release", calls[calls.index("turned"):calls.index("launch", calls.index("launch")+1)])


@unittest.skipUnless(DEVICE, "requires Vulkan")
class LayoutTest(GpuTest):
    def observe(self, source, choice="force", storage=STORAGE, *, fails=False, **env):
        """Build and run with this value of VG_LAYOUT. The arrays get numbers in the order of their first use."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_TRACE="1", VG_LAYOUT=choice, **env):
            out = Path(folder) / "out"
            if "bump(&" in source:
                source = re.sub("cpu void bump.*", "extern cpu void bump(inout Array<float> w);", source)
                path, hook = Path(folder) / "app.vg", Path(folder) / "hook.c"
                path.write_text(source.replace("bump(&", "bump("))
                hook.write_text(NATIVE)
                subprocess.run([tools.VG, "build", path, "--target", "vulkan", "--native", hook, "--out", out],
                               check=True, stdout=subprocess.DEVNULL)
                out /= "resources"
            else:
                tools.emit(source, out)
            if not choice:  # Only Windows treats an empty variable like a missing one.
                del os.environ["VG_LAYOUT"]
            run = tools.start([tools.launcher("vulkan"), "--raw", ".", "--device", self.device, "--storage", storage,
                               "--headless"], out)
        text = run.stdout.decode().replace("\r\n", "\n")
        self.assertEqual(run.returncode, int(fails), text)
        self.assertNotRegex(text, "VUID-|SYNC-HAZARD|Validation Error")
        slots, actions = {}, []
        for action, slot in re.findall(r"(?m)^VG layout action=(\w+) source=(\d+) ", text):
            actions.append(f"{action}{slots.setdefault(slot, len(slots))}")
        return SimpleNamespace(log=text,
            values=[float(line) for line in text.split("\nVG E")[0].splitlines()
                    if re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", line)],
            error="".join(re.findall(r"(?ms)^VG (E\d+.*?)(?=^VG |\Z)", text)), actions=" ".join(actions),
            stats={k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)", text)})

    def check(self, source, **options):
        """Compare all choices with the reference. Returns the run with VG_LAYOUT=force."""
        expected, error = evaluate(source)
        self.assertIsNone(error)
        self.assertTrue(expected)
        for choice in ("off", "", "force"):
            run = self.observe(source, choice, **options)
            self.assertEqual((run.error, run.values), ("", expected), choice)
            if choice != "force":
                self.assertEqual(run.stats["layout_copies"], 0)
        return run

    @each(LOOPS)
    def test_loops(self, name, body, copied, kept):
        source = LOOP.replace("BODY", body)
        self.assertEqual(self.check(source).stats["layout_copies"], int(copied is not None))
        batches = plan(source)
        first = next(batch for batch in batches if batch["function"] == "loop")
        self.assertEqual(any(batch["function"].startswith("vgTurn") for batch in batches), bool(copied))
        self.assertEqual(first["turned"] and first["turned"]["array"], copied)
        if name == "slice":
            self.assertEqual([first["turned"][k] for k in ("base", "step", "columns")], ["at:i32", "c:i32", "c:i32"])
            self.assertRegex(first["turned"]["rows"], r"^axis 1\(y:")
        self.assertEqual({item["array"]: item["reason"] for item in first["kept"]}, kept)

    def test_rectangles(self):
        run = self.check(reads("".join(f"trial(w,{r}); " for r in COPIED + ORIGINAL + COPIED)))
        self.assertEqual(run.actions.split(), ["made0"]*len(COPIED) + ["reused0"]*len(COPIED))
        elements = sum(int(r.split(",")[2])*int(r.split(",")[4]) for r in COPIED)
        self.assertEqual([run.stats["layout_" + k] for k in ("copies", "reads", "elements")],
                         [len(COPIED), 2*len(COPIED), elements])

    def test_reader_bindings(self):
        """The checked copy replaces the source and needs no fault ticket on either launch."""
        run = self.observe(reads("LOOK(w) LOOK(w)"))
        self.assertEqual(run.actions, "made0 reused0")
        bindings = re.findall(r"(?m)^VG launch .* function=read .* arrays=(\S+)$", run.log)
        self.assertEqual(len(bindings), 2)
        for row in bindings:
            self.assertRegex(row, r"^\d+:write,\d+:read$")
        self.assertEqual(run.stats["diagnostic_downloads"], 0)

    def test_order_of_operations(self):
        """The products are exact and the sums round. Printed numbers would hide differences in the last bits."""
        source = reads("for (int k=0; k<40; ++k) w[k] = k%5==3 ? 67108864.0 : 0.5; LOOK(w)")
        expected, error = evaluate(source)
        self.assertIsNone(error)
        for choice, action in (("force", "made0"), ("off", "")):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "values.bin"
                save = f'writeFloats("{path.as_posix()}",flatten(y));'
                program = f'import "{(tools.LIB / "system.vg").as_posix()}";\n' + source.replace("show(y);", save)
                self.assertEqual(self.observe(program, choice).actions, action)
                self.assertEqual(path.read_bytes(), struct.pack("<12f", *expected))

    def test_tiled_image(self):
        """The one-dimensional copy launch must leave the reader's two-dimensional range intact."""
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
        for choice in ("off", "", "force"):
            with self.subTest(choice=choice):
                run = self.observe(source, choice)
                self.assertEqual(run.values, [0, 0, 0])
                copies = choice == "force" or (not choice and run.stats["device_only_memory"])
                self.assertEqual(run.actions, "made0 reused0 made0" if copies else "")

    @each(VERSIONS)
    def test_versions(self, name, body, contents, actions):
        source = reads(body)
        values, _ = evaluate(source)
        seen = [values[i:i+12] for i in range(0, len(values), 12)]
        self.assertEqual(len(seen), len(contents))
        for x, a in zip(seen, contents):  # Otherwise a stale copy would not be noticed.
            self.assertEqual([x == y for y in seen], [a == b for b in contents])
        for storage in {STORAGE, "mapped", "auto"}:
            with self.subTest(storage=storage):
                run = self.check(source, storage=storage)
                if actions:
                    self.assertEqual(run.actions, actions)

    @each(ERRORS)
    def test_errors(self, name, source, index, lane, actions):
        with patch.dict(os.environ, VG_LAYOUT="force"):
            _, error = self.report(source)  # The same for all targets.
        self.assertRegex(error, rf"(?s)^E0201 .*index {re.escape(index)}\).*iteration {re.escape(lane)}")
        forced, off = (self.observe(source, choice, fails=True) for choice in ("force", "off"))
        self.assertTrue(forced.error)
        self.assertEqual((forced.error, forced.values), (off.error, off.values))
        self.assertEqual(forced.actions, actions)

    def test_nothing_to_read(self):
        """There are no lanes, no rows or no columns, or the branch with a rectangle that does not fit never runs."""
        body = "Array<float,2> y(3,4); " + "".join(
            f"read(w,{args},&y); show(y); " for args in ("0,4,3,5,5", "0,4,90,5,5", "3,0,3,5,5", "3,4,90,5,0"))
        self.assertNotIn("made", self.check(reads(body)).actions)
        # An empty launch cannot reuse a copy left by an earlier, nonempty launch.
        cached = self.check(reads("Array<float,2> y(3,4); read(w,3,4,3,5,5,&y); show(y); "
                                  "read(w,0,4,3,5,5,&y); show(y);"))
        self.assertEqual((cached.actions, cached.stats["layout_reads"]), ("made0", 1))
        branch = LOOP.replace("BODY", "if (n > 9) " + EACH + "s += w[at+30+o*c+i]; s += n+o;")
        self.assertEqual(self.check(branch).actions, "")

    def test_budget(self):
        """The two copies need at least 80 and 120 bytes. Vulkan may require padding."""
        source = reads("LOOK(w) trial(w,0,3,5,3,6); "*2)
        first = self.observe(reads("LOOK(w)")).stats["peak_layout_bytes"]
        both = self.observe(source).stats["peak_layout_bytes"]
        self.assertGreaterEqual(first, 80)
        self.assertGreaterEqual(both - first, 120)
        for size, peak, actions in ((first-1, 0, "kept0 kept0 kept0 kept0"), (first, first, "made0 kept0 reused0 kept0"),
                                    (both-1, first, "made0 kept0 reused0 kept0"), (both, both, "made0 made0 reused0 reused0")):
            with self.subTest(size=size):
                run = self.check(source, VG_LAYOUT_BYTES=str(size))
                self.assertEqual(run.actions, actions)
                self.assertEqual(run.stats["peak_layout_bytes"], peak)

    def test_budget_with_idle_buffer(self):
        """Neither reusing a large block nor doubling a smaller one may exceed the budget."""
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
        one = self.observe(source.split("Array<float> old")[0].replace("TEMP", "") + "}").stats["peak_layout_bytes"]
        self.assertGreaterEqual(one, 65536*4)
        for count in (49152, 262144):
            with self.subTest(count=count):
                run = self.observe(source.replace("TEMP", f"temp({count});"), VG_LAYOUT_BYTES=str(one))
                self.assertEqual(run.values, [3, 3, 1, 9, 1])
                self.assertEqual(run.actions, "made0 kept1 reused0")
                self.assertEqual(run.stats["peak_layout_bytes"], one)

    def test_optional_allocation_failure(self):
        run = subprocess.run([tools.host("layouts", "vulkan"), self.device], capture_output=True, text=True,
                             env={**os.environ, "VG_LAYOUT": "force"})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotRegex(run.stdout + run.stderr, "VUID-|SYNC-HAZARD|Validation Error")

    @unittest.skipIf(STORAGE == "mapped", "requires a discrete GPU")
    def test_cold_rectangles(self):
        """A new reader can accumulate enough reads even after 64 one-off shapes."""
        source = COMMON + """
cpu void main() {
    Array<float> w(131072); w[64]=2;
    Array<float,2> a(1,1); Array<float,2> y(32,512);
    for(int k=0;k<64;++k) read(w,1,1,k,128,128,&a);
    for(int k=0;k<3;++k) read(w,32,512,64,128,128,&y);
    print(y[0,0]);
}
"""
        run = self.observe(source, "")
        self.assertEqual(run.values, [2])
        self.assertEqual(run.actions.split(), ["kept0"]*65 + ["made0", "reused0"])

    @unittest.skipIf(STORAGE == "mapped", "requires a discrete GPU")
    def test_threshold(self):
        """Launches read 2**20 elements, or each of 2**18 elements 8 times. Rows that are too close never get a copy."""
        source = COMMON + """
gpu void fill(Array<float>& w) { parallel for (int k : range(w.length())) w[k] = k*7%11; }
cpu void main() {
    Array<float> w(262144); Array<float,2> y(LANES,ROWS);
    fill(&w); for (int k=0; k<6; ++k) read(w,LANES,ROWS,0,STEP,128,&y);
    show(y);
}"""
        late = "kept0 kept0 kept0 made0 reused0 reused0"
        for step, lanes, rows, actions in ((128, 32, 256, late), (128, 8, 2048, late), (32, 32, 256, late), (31, 32, 256, "")):
            with self.subTest(step=step, rows=rows):
                sizes = {"STEP": step, "LANES": lanes, "ROWS": rows}
                run = self.observe(re.sub("STEP|LANES|ROWS", lambda found: str(sizes[found[0]]), source), "")
                self.assertEqual(run.actions, actions)
                expected = [sum((o*step + i)*7 % 11 * (n + i*i + 1) for i in range(128))
                            for n in range(lanes) for o in range(rows)]
                for value, exact in zip(run.values, expected, strict=True):  # print has six digits.
                    self.assertAlmostEqual(value/exact, 1, delta=1e-5)

    @each(MATRICES)
    def test_matrices(self, name, body, rows, copies):
        self.assertEqual(self.check(matrix(body, rows)).stats["layout_copies"], copies)
