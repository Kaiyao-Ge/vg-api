"""Checks apply to the lanes that access an element. Only proven overwrites can discard data."""
import subprocess
import unittest

import demo
from .gpu import GpuTest


CROP = """
Array<int> src(4);
Array<int> dst(2);
gpu void crop() {
    parallel for (int i : range(4)) {
        if (i < dst.length()) dst[i] = src[i] + 3;
    }
}
cpu void main() { src[1] = 8; crop(); print(dst[1]); }
"""

STEP = """
Array<int> data(4);
Array<int> other(4);
gpu void step(Array<int> src, Array<int> dst) {
    parallel for (int i : range(src.length())) { BODY }
}
cpu void main() {
    data[3] = 91;
    step(data, other);
    print(other[0]);
}
"""

HEAT = """
Array<int> a(257);
Array<int> b(257);
gpu void step(Array<int> src, Array<int> dst) {
    parallel for (int i : range(src.length())) {
        int left = i > 0 ? src[i-1] : 0;
        int right = i+1 < src.length() ? src[i+1] : 0;
        dst[i] = (left + 2 * src[i] + right) / 4;
    }
}
cpu void main() {
    a[0]=4096; a[128]=65536; b[0]=999;
    for (int k=0; k<6; ++k) {
        step(a,b);
        if (k==2) b[256]=1024;
        step(b,a);
    }
    for (int i=0; i<a.length(); ++i) print(a[i]);
}
"""


class AccessTest(unittest.TestCase):
    def test_conditional_extent(self):
        for fuse in (True, False):
            for index in ("i", "i+0"):
                demo.lower(CROP.replace("dst[i]", f"dst[{index}]"), fuse=fuse)
            with self.assertRaisesRegex(ValueError, "exceeds dst"):
                demo.lower(CROP.replace("if (i < dst.length()) ", ""), fuse=fuse)

    def test_known_cross_lane_conflict(self):
        for expr in ("data[3-i]", "data[data.length()-1-i]", "data[0]", "i>0 ? data[i-1] : 0",
                     "i<data.length()-1 ? data[i+1] : 0", "i<3 ? data[i+1] : 0"):
            code = f"""
Array<int> data(4);
gpu void update() {{ parallel for (int i:range(4)) {{ data[i]={expr}; }} }}
cpu void main() {{ update(); }}
"""
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "conflict.*data"):
                demo.parse(code)

    def test_single_active_lane(self):
        code = """
Array<int> a(4);
gpu void update() { parallel for (int i:range(4)) { if (i<1) a[i]=a[i+1]; } }
cpu void main() { update(); }
"""
        demo.parse(code)
        with self.assertRaisesRegex(ValueError, "conflict"):
            demo.parse(code.replace("i<1", "i<2"))
        mirror = code.replace("if (i<1) a[i]=a[i+1]", "a[i]=a[3-i]")
        demo.parse(mirror.replace("range(4)", "range(2)"))
        with self.assertRaisesRegex(ValueError, "conflict"):
            demo.parse(mirror.replace("range(4)", "range(3)"))


class AccessGpuTest(GpuTest):
    def test_empty_runtime_domain(self):
        code = """
Array<int> a(1);
gpu void update(int n) { parallel for (int i:range(n)) { a[1]=i; } }
cpu void main() { update(0); print(a[0]); }
"""
        self.assertEqual(self.run_program(code)[0], [0])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(code.replace("update(0)", "update(1)"))
        self.assertIn("out of bounds", error.exception.stdout)

    def test_guarded_load_and_store(self):
        by_arg = CROP.replace("crop()", "crop(int n)", 1).replace("range(4)", "range(n)").replace(
            "crop();", "crop(0); crop(4);")
        for code in (CROP, by_arg):
            for index in ("i", "i+0"):
                self.assertEqual(self.run_program(code.replace("dst[i]", f"dst[{index}]"))[0], [11])
        select = CROP.replace("if (i < dst.length()) dst[i] = src[i] + 3;",
                              "src[i] = i < dst.length() ? dst[i] : 17;").replace("print(dst[1])", "print(src[3])")
        self.assertEqual(self.run_program(select)[0], [17])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(CROP.replace("i < dst.length()", "i > 0"))
        self.assertIn("out of bounds", error.exception.stdout)

    def test_guarded_dynamic_array(self):
        code = """
Array<int> input(4);
Array<int> selected;
Array<int> dst(2);
gpu bool keep(int x) {return x>0;}
gpu void choose() {selected=filter(input,keep);}
gpu void crop(Array<int> src, Array<int> out) {
    parallel for (int i:range(src.length())) { if (i<out.length()) out[i]=src[i]; }
}
gpu void readBack() {
    parallel for (int i:range(4)) {input[i] = i<selected.length() ? selected[i] : 0;}
}
cpu void main() {
    choose(); crop(selected,dst);
    input[0]=3; input[1]=5; input[2]=7; choose();
    crop(selected,dst); readBack();
    print(dst[1]); print(input[2]); print(input[3]);
}
"""
        values, stats = self.run_program(code)
        self.assertEqual(values, [5, 7, 0])
        self.assertEqual(stats["host_reads"], 3)

    def test_parameter_aliases(self):
        for expr in ("src[3-i]", "i>0 ? src[i-1] : 0", "src[src.length()-1-i]"):
            src = STEP.replace("BODY", f"dst[i] = {expr} + 1;")
            self.assertEqual(self.run_program(src)[0], [1 if "?" in expr else 92])
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self.run_program(src.replace("step(data, other)", "step(data, data)"))
            self.assertIn("step", error.exception.stdout)
            self.assertRegex(error.exception.stdout, r"conflict.*src.*dst|conflict.*dst.*src")
        # A single iteration is safe even if both arguments name the same storage.
        one = STEP.replace("BODY", "dst[i]=src[src.length()-1-i]+1;")
        one = one.replace("data(4)", "data(1)").replace("data[3]", "data[0]").replace(
            "step(data, other)", "step(data, data)").replace("print(other", "print(data")
        self.assertEqual(self.run_program(one)[0], [92])

    def test_runtime_duplicate_write(self):
        code = """
Array<int> a(2);
gpu void set(int n) {parallel for (int i:range(n)) {a[0]=i;}}
cpu void main(){set(1); print(a[0]);}
"""
        self.assertIn("conflict", demo.lower(code)[-1])
        self.assertEqual(self.run_program(code)[0], [0])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(code.replace("set(1)", "set(2)"))
        self.assertIn("conflict", error.exception.stdout)

    def test_overwrite_and_partial_updates(self):
        src = """
Array<int> a(65536);
gpu void update() { parallel for (int i:range(a.length())) { BODY } }
cpu void main() {a[65535]=91; update(); print(a[65535]);}
"""
        for body, last in (("a[i]=i+1;", 65536), ("a[i+0]=i+1;", 65536),
                           ("if (i<1) a[i]=i+1;", 91), ("a[i]+=1;", 92)):
            vals, stats = self.run_program(src.replace("BODY", body))
            self.assertEqual(vals, [last])
            if last == 65536:
                self.assertEqual((stats["zero_bytes"], stats["upload_bytes"]), (0, 0))
        for n in (0, 1):
            code = src.replace("a.length()", str(n)).replace("BODY", "a[i]=i+1;")
            self.assertEqual(self.run_program(code)[0], [91])

    def test_alias_read_preserves_pending_value(self):
        code = STEP.replace("BODY", "dst[i]=src[i]+1;").replace("data, other", "data, data").replace(
            "print(other[0])", "print(data[3])")
        for fuse in (True, False):
            self.assertEqual(self.run_program(code, fuse=fuse)[0], [92])

    def test_member_store_preserves_other_fields(self):
        code = """
struct Cell { int x; int y; };
Array<Cell> a(2);
gpu void set() {parallel for (int i:range(2)) {a[i].x=i;}}
cpu void main(){a[1].y=91; set(); print(a[1].x); print(a[1].y);}
"""
        self.assertEqual(self.run_program(code)[0], [1, 91])

    def test_snapshot_before_full_overwrite_and_pool_reuse(self):
        code = """
Array<int> out(32);
gpu void paint(Array<int> a, int k) {
    parallel for (int i:range(a.length())) { a[i]=k+i; }
}
gpu void save(int k, int old, Array<int> a) {
    parallel for (int i:range(1)) { out[k]=1000*old+a[3]; }
}
cpu void main() {
    for (int k=0; k<32; ++k) {
        Array<int> a(4);
        a[3]=90+k;
        int old=a[3];
        paint(a,k);
        save(k,old,a);
    }
    for (int i=0; i<32; ++i) print(out[i]);
}
"""
        values, stats = self.run_program(code)
        self.assertEqual(values, [1000*(90+k)+k+3 for k in range(32)])
        self.assertLess(stats["arrays"], 10)

    def test_stencil(self):
        u = [0] * 257
        u[0], u[128] = 4096, 65536
        for step in range(1, 13):
            x = [0] + u + [0]
            u = [(x[i]+2*x[i+1]+x[i+2])//4 for i in range(257)]
            if step == 5:
                u[256] = 1024
        values, stats = self.run_program(HEAT)
        self.assertEqual(values, u)
        self.assertEqual(stats["upload_bytes"], 12)
