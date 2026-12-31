"""Only a complete function return requested for a steady destination can skip execution."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .differential import launched, observe
from .gpu import APPLICATIONS, DEVICE, STORAGE, GpuTest
from .programs import parse


CHAIN = """
Array<int> data={1,3,7,13};
steady Array<int> out(4);
int calls=0;
cpu Array<int> tick() { ++calls; return data; }
gpu void diff(Array<int> a, Array<int>& b) {
    parallel for (int i : range(b.length())) b[i]=i==0 ? a[i] : a[i]-a[i-1];
}
cpu Array<int> curve(Array<int> x) {
    Array<int> mid(x.length()); Array<int> y(x.length());
    diff(x,&mid); diff(mid,&y);
    return y;
}
cpu void main() {
    for (int i=0; i<3; ++i) {
        out=curve(tick());
        print(out[3]);
    }
    print(calls);
}
"""

DEPENDENCIES = """
Array<int> table={2,3};
Array<int> shape(2);
int bias=5;
cpu Array<int> lookup() { return table; }
cpu int deep() { Array<int> t=lookup(); return t[0]+shape.length()+bias; }
cpu int value(Array<int> row, int k) { return row[0]+k+deep(); }
cpu void main() {
    Array<int,2> m(2,3); int row=0; int k=4;
    m[0,0]=10; m[1,0]=20;
    steady int out=0;
    for (int i=0; i<10; ++i) {
        if (i==2) ++bias;
        if (i==3) table[0]=8;
        if (i==4) shape[0]=9;
        if (i==5) ++k;
        if (i==6) row=1;
        if (i==7) m[0,1]=7;
        if (i==8) out=0;
        out=value(m[row],k);
        print(out);
    }
}
"""


def plan(source):
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "app.vg"
        file.write_text(source, encoding="utf8")
        data = subprocess.check_output([tools.VG, "check", file, "--plan"], timeout=30)
    result, = json.loads(data)["entries"][0]["steady"]
    return result


class SteadyTest(GpuTest):
    def profile(self, source, target, expected, hits, **reasons):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, VG_TRACE="1"), \
                redirect_stdout(io.StringIO()) as output:
            tools.render(source, Path(tmp), DEVICE or "", storage=STORAGE, target=target)
        log = output.getvalue()
        self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
        self.assertEqual([int(v) for v in re.findall(r"(?m)^-?\d+$", log)], expected, log)
        rows = re.findall(r"(?m)^vg_steady name=out (.*)$", log)
        self.assertEqual(len(rows), 1, log)
        counts = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", rows[0])}
        misses = sum(reasons.values())
        for k, v in dict(requests=hits+misses, hits=hits, misses=misses, **reasons).items():
            self.assertEqual(counts[k], v, rows[0])
        return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", log)}

    def compare(self, source, expected, hits, **reasons):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source.replace("steady ", ""), target, {}), (expected, None))
                self.profile(source, target, expected, hits, **reasons)

    def test_skip_entire_cpu_wrapper(self):
        self.assertTrue(plan(CHAIN)["global"])
        for target in APPLICATIONS:
            with self.subTest(target=target):
                stats = self.profile(CHAIN, target, [2,2,2,3], 2, first=1)
                if target == "vulkan":
                    plain = CHAIN.replace("steady ", "")
                    values, repeated = self.run_program(plain)
                    self.assertEqual(values, [2,2,2,3])
                    _, once = self.run_program(plain.replace("i<3", "i<1"))
                    self.assertEqual((stats["dispatches"], repeated["dispatches"], once["dispatches"]), (2,6,2))
                    for counter in ("array_allocations", "array_reuses"):
                        self.assertEqual(stats[counter], once[counter])

    def test_dependencies(self):
        declaration = plan(DEPENDENCIES)
        self.assertFalse(declaration["global"])
        self.assertEqual(declaration["site"]["line"], 11)
        call, = declaration["calls"]
        self.assertEqual((call["producer"], call["reason"]), ("value", ""))
        self.assertCountEqual(call["globals"], ["table", "shape", "bias"])
        row, scalar = call["arguments"]
        self.assertRegex(row, r"\bm\b.*\brow\b")
        self.assertEqual(scalar, "k")
        self.compare(launched(DEPENDENCIES), [23,23,24,30,30,31,41,41,41,41], 2, first=1, inputs=6, output=1)

    def test_argument_order_survives_inlining(self):
        source = launched("""
cpu int reverse(int first,int second) { return second+10*first; }
cpu void main() {
    steady int out=reverse(nextFrame()?1:0, nextFrame()?1:0);
    print(out);
}
""")
        self.assertIn("initializer", plan(source)["warning"])
        self.compare(source, [10], 0, first=1)

    def test_first_error_and_site_survive_inlining(self):
        for source in ("""
Array<int> a={1}; Array<int> b={1,2};
cpu int reverse(int first,int second) { return second+first; }
cpu void main() {
    steady int out=reverse(a[0],b[0]); print(out);
    out=reverse(a[3],b[4]); print(out);
}
""", """
cpu int code(int k) { return "X"[k]; }
cpu void main() {
    steady int out=code(0); print(out);
    out=code(2); print(out);
}
"""):
            source = launched(source)
            for target in APPLICATIONS:
                with self.subTest(target=target, source=source):
                    marked = observe(source, target, {}, diagnostic=True)
                    self.assertTrue(marked[1].startswith("E0201"), marked)
                    plain = source.replace("steady ", "       ")
                    self.assertEqual(marked, observe(plain, target, {}, diagnostic=True))

    def test_possible_gpu_write_and_untaken_cpu_branch(self):
        source = """
Array<int> x={3,4};
gpu void edit(int k) { parallel for (int i : range(1)) if (k>=0) x[k]=9; }
cpu int get() { return x[0]; }
cpu void main() {
    steady int out=0;
    for (int i=0; i<4; ++i) {
        if (i>=2) edit(i-3);
        out=get(); print(out);
    }
}
"""
        self.compare(source, [3,3,3,9], 1, first=1, inputs=2)

    def test_scalar_return_forwarded_to_gpu(self):
        source = """
Array<int> x={1,2,3};
Array<int> sink(1);
gpu int total(Array<int> a) { return sum(a); }
gpu void send(int n) { parallel for (int i : range(1)) sink[i]=n+1; }
cpu void main() {
    steady int out=total(x);
    for (int k=0; k<4; ++k) {
        if (k==2) x[0]=7;
        out=total(x);
        send(out);
        print(sink[0]);
    }
}
"""
        self.compare(source, [7,7,13,13], 3, first=1, inputs=1)

    def test_captured_scalar_written_by_gpu(self):
        source = """
Array<int> x={1,2,3};
int total=0;
gpu void update() { total=sum(x); }
cpu int readTotal() { return total; }
cpu void main() {
    steady int out=0;
    for (int k=0; k<4; ++k) {
        if (k==0) update();
        if (k==2) { x[0]=7; update(); }
        out=readTotal();
        print(out);
    }
}
"""
        self.compare(source, [6,6,12,12], 2, first=1, inputs=1)

    def test_function_changes_and_previous_result_as_input(self):
        source = """
cpu int plus(int x) { return x+1; }
cpu int twice(int x) { return 2*x; }
cpu void main() {
    steady int out=plus(3);
    out=plus(3); print(out);
    out=twice(3); print(out);
    out=plus(3); print(out);
    out=plus(out); print(out);
    out=plus(out); print(out);
}
"""
        self.compare(launched(source), [4,6,4,5,6], 1, first=1, producer=2, inputs=2)

    def test_record_and_alias(self):
        source = """
struct Pair { Array<int> items; int n; };
cpu Pair pair(Array<int> a) { return Pair{a,a.length()}; }
cpu void main() {
    Array<int> x={3,4};
    steady Pair out=pair(x);
    out=pair(x);
    Pair old=out;
    out.items[0]=11; out=pair(x); print(out.items[0]);
    out.n=0; out=pair(x); print(out.n);
    x[0]=7; out=pair(x); print(out.items[0]); print(old.items[0]);
}
"""
        self.compare(launched(source), [3,2,7,3], 1, first=1, output=2, inputs=1)

    def test_filter_empty_and_previous_value(self):
        source = """
Array<int> a={1,4,3,7};
steady Array<int> out(4);
gpu bool keep(int x, int k) { return x>k; }
gpu Array<int> pick(Array<int> x, int k) { return filter(x,keep,k); }
cpu void main() {
    out=pick(a,1); Array<int> old=out;
    out=pick(a,1); print(out.length());
    out=pick(a,8); out=pick(a,8); print(out.length());
    out=pick(a,1); print(out[0]);
    out=pick(out,3); print(out.length()); print(old.length()); print(old[1]);
}
"""
        self.compare(source, [3,0,4,2,3,3], 2, first=1, inputs=3)

    def test_pending_error_survives_hit(self):
        source = """
Array<int> a={5}; Array<int> b(1);
gpu void bad(int k) { parallel for (int i : range(1)) b[i]=a[i+k]; }
cpu int constant(int k) { return k; }
cpu void main() {
    steady int out=constant(7);
    print(out);
    bad(1);
    out=constant(7);
    print(42);
}
"""
        observed = self.report(source)
        self.assertEqual(observed, self.report(source.replace("steady ", "")))
        self.assertEqual(observed[0], (7,))
        self.assertRegex(observed[1], r"(?s)^E0201 .*index 1, length 1.*in bad\(")

    def test_scope_and_scalar_bits(self):
        source = """
cpu int equalZero(float v) { return v==0.0 ? 1 : 2; }
cpu void trial() {
    steady int out=equalZero(0.0);
    out=equalZero(0.0);
    out=equalZero(-0.0);
    print(out);
}
cpu void main() { trial(); trial(); }
"""
        self.compare(launched(source), [1,1], 2, first=2, inputs=2)

    def test_side_effects(self):
        base = """int count=0;
cpu int deep(int x) { EFFECT return x; }
cpu int outer(int x) { return deep(x); }
cpu void main() {
    steady int out=0;
    for (int i=0; i<3; ++i) out=outer(7);
    print(out); print(count);
}
"""
        for effect, reason, expected in (("print(x);", "print", [7,7,7,7,0]), ("++count;", "global write", [7,3])):
            with self.subTest(effect=effect):
                source = base.replace("EFFECT", effect)
                declaration = plan(source)
                self.assertTrue(declaration["warning"])
                call, = declaration["calls"]
                self.assertIn(reason, call["reason"])
                self.assertEqual(call["site"]["line"], 6)
                self.compare(launched(source), expected, 0, rejected=3)

    def test_writable_parameter(self):
        source = """
cpu int next(Array<int>& a) { ++a[0]; return a[0]; }
cpu void main() {
    Array<int> x(1);
    steady int out=0;
    for (int i=0; i<3; ++i) { out=next(&x); print(out); }
}
"""
        self.assertIn("writable parameter", plan(source)["calls"][0]["reason"])
        self.compare(launched(source), [1,2,3], 0, rejected=3)

    def test_external_call(self):
        source = """extern cpu int tick();
cpu int value() { return tick(); }
cpu void main() {
    steady int out=0;
    for (int i=0; i<3; ++i) { out=value(); print(out); }
}"""
        self.assertIn("external call", plan(source)["calls"][0]["reason"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.vg").write_text(source)
            (root / "hook.c").write_text('#include "vg_native.h"\n'
                'int32_t vg_ext_tick(vg_context* c, int32_t* r) { static int n; *r=++n; return 0; }')
            p = subprocess.run([tools.VG, "run", root/"app.vg", "--native", root/"hook.c", "--out", root/"out",
                                "--target", "native"], cwd=root, text=True, capture_output=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.splitlines()[:3], ["1", "2", "3"])

    def test_invalid_declarations(self):
        for text in ("struct R { steady int x; };", "cpu int bad(steady int x) { return x; }",
                     "cpu steady int bad() { return 0; }", "gpu void bad() { steady Array<int> x(3); }"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "steady"):
                parse(text + " cpu void main() {}")

    def test_every_operation_is_classified(self):
        compiler = tools.HERE / "compiler"
        operations = re.findall(r"^OP\((\w+),", (compiler / "ops.def").read_text(), re.M)
        implementation = (compiler / "steady.cpp").read_text(encoding="utf8")
        effect = implementation.split("string_view effect(", 1)[1].split("\n}", 1)[0]
        self.assertCountEqual(re.findall(r"\bcase\s+(\w+):", effect), operations)

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan images")
    def test_layer_level_and_whole_image_writes(self):
        source = """
Array<int> readback(1);
gpu void read(Image<float> x) { parallel for (int i : range(1)) readback[i]=int(x[0,0]); }
cpu Image<float> choose(Image<float> x) { return x; }
cpu void main() {
    Images<float> m(2,4,4); clear(m[0],2); clear(m[1],5); m=mipmaps(m);
    steady Image<float> out(1,1);
    for (int i=0; i<6; ++i) {
        if (i==4) clear(m[0].level(0),7);
        if (i==5) clear(m[1].level(1),9);
        out=choose(m[i<2 ? 0 : 1].level(i<3 ? 0 : 1));
        read(out); print(readback[0]);
    }
}
"""
        self.assertEqual(observe(source.replace("steady ", ""), "vulkan", {}), ([2,2,5,5,5,9], None))
        self.profile(source, "vulkan", [2,2,5,5,5,9], 1, first=1, inputs=4)
