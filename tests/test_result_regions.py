"""One implementation can have different inputs, live outputs and missing intermediate values."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from . import tools
from .differential import observe
from .gpu import APPLICATIONS, GpuTest
from .programs import parse


PAIR = """Array<int> a={0,1,3,6,10,15,21}; Array<int> b(7);
gpu void edit(int k, int v) { parallel for (int i:range(1)) if (k>=0) a[k]=v; }
gpu void diff(Array<int> x, Array<int>& d) {
    parallel for (int i:range(d.length())) d[i]=i==0 ? 0 : x[i]-x[i-1];
}
cpu void curvature(Array<int> x, Array<int>& y) {
    Array<int> d(x.length());
    diff(x,&d);
    diff(d,&y);
}
cpu void show() { for (int i=0;i<7;++i) print(b[i]); }
"""


def plan_for(source, name):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "main.vg"
        file.write_text(source, encoding="utf8")
        data = subprocess.check_output([tools.VG, "check", file, "--target", "vulkan", "--plan", "--json"])
        return next(b for b in json.loads(data)["entries"][0]["plan"] if b["function"] == name)


@patch.dict(os.environ, VG_REUSE="region")
class ResultRegionsTest(GpuTest):
    def compare(self, source, values):
        for target in APPLICATIONS:
            for mode in ("region", "off"):
                with self.subTest(target=target, mode=mode), patch.dict(os.environ, VG_REUSE=mode):
                    self.assertEqual(observe(source, target, {"fuse": False}), (values, None))

    def test_fresh_and_retained(self):
        code = PAIR + """cpu void main() {
    curvature(a,&b); show();
    Array<int> old = b;
    edit(3,9); curvature(a,&b); show(); print(old[3]);
    edit(-1,8); curvature(a,&b); show();
    b[0]=17; edit(6,9); curvature(a,&b); show();
    edit(1,8); edit(5,7); curvature(a,&b); show();
}"""
        changed = [0,1,1,4,-5,4,1]
        expected = [0]+[1]*6 + changed + [1] + changed + changed[:-1]+[-11] + [0,8,-13,11,-5,-4,5]
        for retained in (True, False):
            with self.subTest(retained=retained):
                source = code
                if retained:
                    source = "Array<int> keep(7);\n" + code.replace("Array<int> d(x.length());", "").replace(
                        "diff(x,&d);", "diff(x,&keep);").replace("diff(d,&y);", "diff(keep,&y);")
                plan = parse(source, fuse=False)
                self.assertEqual(sum(batch.function == "diff" for batch in plan.plan), 1)
                bindings = [r for r in plan.reuse.values() if r.function == "diff"]
                self.assertEqual([(r.before,r.after) for r in bindings], [(0,1) if retained else (1,2), (0,2)])
                self.assertFalse(any(r.transient in plan.arrays for r in bindings))
                self.compare(source, expected)
        self.assertEqual([r["expand"] for r in plan_for(code, "diff")["bindings"]], [[1,2],[0,2]])

    def test_private_storage_does_not_need_a_full_clear(self):
        if "vulkan" not in APPLICATIONS:
            self.skipTest("Vulkan statistics")
        code = PAIR.replace("={0,1,3,6,10,15,21}", "(8193)").replace("b(7)", "b(8193)")
        code += """cpu void main() {
    curvature(a,&b);
    for (int k=1;k<=8;++k) { edit(300,k); curvature(a,&b); }
    print(b[300]); print(b[301]); print(b[302]);
}"""
        values, stats = self.run_program(code, storage="device", fuse=False)
        self.assertEqual(values, [8,-16,8])
        self.assertEqual(stats["control_downloads"], 0)
        self.assertLess(stats["zero_bytes"], 8193*4*2)

    def test_two_local_chains(self):
        code = PAIR + """Array<int> other={0,2,6,12,20,30,42}; Array<int> out(7);
cpu void main() {
    curvature(a,&b); curvature(other,&out); print(b[3]); print(out[3]);
    edit(3,9); curvature(other,&out); print(out[3]); curvature(a,&b); print(b[3]);
    other[3]=1; curvature(other,&out); print(out[3]); curvature(a,&b); print(b[3]);
}"""
        self.assertEqual(len(parse(code, fuse=False).reuse), 4)
        self.compare(code, [1,2,2,4,-9,4])

    def test_observed_local_is_complete(self):
        code = PAIR.replace("diff(d,&y);", "print(d[1]); diff(d,&y);") + """cpu void main() {
    curvature(a,&b); edit(4,9); curvature(a,&b); print(b[4]);
}"""
        self.assertFalse(any(r.transient for r in parse(code, fuse=False).reuse.values()))
        self.compare(code, [1,1,0])

    def test_float_temporary(self):
        code = PAIR[:PAIR.index("cpu void show")].replace("Array<int>", "Array<float>").replace(
            "={0,1,3,6,10,15,21}", "(7)").replace("int v)", "float v)").replace("? 0 :", "? 0.0 :")
        code += "cpu void main() { curvature(a,&b); edit(3,9.0); curvature(a,&b); print(int(b[3])); }"
        self.assertEqual([(r.before,r.after) for r in parse(code, fuse=False).reuse.values()], [(1,2),(0,2)])
        self.compare(code, [9])

    def test_other_input_stays_independent(self):
        code = """Array<int> x(7); Array<int> a(7); Array<int> b(7); Array<int> y(7);
gpu void edit(int k) { parallel for (int j:range(1)) x[k]=5; }
gpu void stage() { parallel for (int i:range(7)) a[i]=x[i]+1; }
gpu void add() { parallel for (int i:range(7)) y[i]=a[i]+b[i]; }
cpu void main() {
    stage(); add(); print(y[0]);
    edit(3); stage(); add(); print(y[3]);
    b[1]=9; edit(4); stage(); add(); print(y[1]); print(y[4]);
}"""
        self.assertEqual(parse(code, fuse=False).reuse["add"].publisher, "edit")
        self.compare(code, [1,6,10,6])

    def test_join_does_not_consume_a_siblings_change(self):
        code = """Array<int> x(9); Array<int> a(9); Array<int> b(9); Array<int> y(9);
gpu void edit(int k) { parallel for (int j:range(1)) x[k]=7; }
gpu void up() { parallel for (int i:range(9)) a[i]=x[i]+1; }
gpu void down() { parallel for (int i:range(9)) b[i]=i>0 ? x[i-1] : 0; }
gpu void combine() { parallel for (int i:range(9)) y[i]=a[i]+b[i]; }
cpu void main() {
    up(); down(); combine(); print(y[3]);
    edit(3); up(); combine(); print(y[3]); print(y[4]);
    edit(6); down(); combine(); print(y[4]); print(y[6]); print(y[7]);
    up(); combine(); print(y[6]);
    edit(1); up(); down(); combine(); print(y[1]); print(y[2]);
}"""
        self.compare(code, [1,8,1,8,1,8,8,8,8])

    def test_borrowed_second_write(self):
        code = """Array<int> x={1,2,3}; Array<int> y(3); Array<int> z(3);
gpu void step(Array<int> src, Array<int> extra, Array<int>& dst) {
  parallel for(int i:range(dst.length())) dst[i]=src[i]+extra[i]+1;
}
gpu void edit(Array<int>& a) {
  parallel for(int i:range(1)) { x[0]=20; a[1]=90; }
}
cpu void main() { step(x,z,&y); print(y[1]); edit(&z); step(x,z,&y); print(y[1]); }"""
        self.compare(code, [3, 93])

    def test_forwarded_scalar(self):
        code = """Array<int> x={1,2,3}; Array<int> y(3); Array<int> z={1,5,8};
int total = 0;
gpu void totals(){ total=sum(z); }
gpu void step(Array<int> src, int k, Array<int>& dst) {
  parallel for(int i:range(dst.length())) dst[i]=src[i]+k;
}
cpu void main() { for(int i=0;i<3;++i) { z[0]=i; totals(); step(x,total,&y); print(y[1]); } }"""
        self.compare(code, [15, 16, 17])
        self.assertIn("k", plan_for(code, "step")["result"]["inputs"])

    def test_repeated_writer(self):
        code = """Array<int,2> x(64,64);
Array<int> y(64);
gpu void step() {
  parallel for(int i:range(y.length())) y[i]=x[30,i]+1;
}
gpu void relax(Array<int,2>& p) {
  parallel for (int j, int i : range(p.length(0), p.length(1))) {
      p[j,i] = (i>0?p[j,i-1]:0) + (i+1<p.length(1)?p[j,i+1]:0) + (j>0?p[j-1,i]:0) + (j+1<p.length(0)?p[j+1,i]:0) + 1;
  }
}
cpu void main() { step(); print(y[1]); for(int i=0;i<2;++i) relax(&x); step(); print(y[1]); print(x[30,1]); }"""
        self.compare(code, [1, 6, 5])

    def test_linear_only_writes_one_layer(self):
        layers = (tools.example("gpt") / "layers.vg").as_posix()
        code = f'import "{layers}";\n' + """cpu void main() {
    Array<float,3> x(2,1,1); Array<float,3> y(2,1,1);
    Array<float> w={2.0,3.0,1.0,4.0};
    x[0,0,0]=5.0; x[1,0,0]=7.0; y[1,0,0]=-7.0;
    linear(x,w,0,0,&y); print(int(y[0,0,0])); print(int(y[1,0,0]));
    linear(x,w,0,1,&y); print(int(y[0,0,0])); print(int(y[1,0,0]));
    linear(x,w,0,0,&y); print(int(y[1,0,0]));
}"""
        plan = parse(code, fuse=False)
        self.assertNotIn("linear", plan.reuse)
        self.assertNotIn("linear", plan.results)
        self.compare(code, [11,-7,11,25,25])
        self.compare_failure(code.replace("linear(x,w,0,1", "linear(x,w,0,2"))

    def compare_failure(self, source):
        for target in APPLICATIONS:
            for mode in ("off", "region"):
                with patch.dict(os.environ, VG_REUSE=mode):
                    self.assertEqual(observe(source, target, {"fuse": False}), ([11,-7], "E0201"))
