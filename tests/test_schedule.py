"""Scheduling needs a proof for the exact version, coordinates and physical pitch."""
from .differential import observe
from .gpu import DEVICE, GpuTest
from .programs import parse, products
from .tools import EXAMPLES


NEIGHBORS = """
gpu void relax(Array<float,2> src, Array<float,2>& dst) {
    parallel for (int line, int col : range(dst.length(1), dst.length(0))) {
        float above = line > 0 ? dst[col,line-1] : 0;
        float below = line+1 < dst.length(1) ? dst[col,line+1] : 0;
        float left = col > 0 ? dst[col-1,line] : 0;
        float right = col+1 < dst.length(0) ? dst[col+1,line] : 0;
        dst[col,line] = src[col,line]+above+below+left+right;
    }
}
cpu void main() {
    Array<float,2> src(5,3); Array<float,2> dst(5,3);
    for (int j=0; j<5; ++j) for (int i=0; i<3; ++i) {
        src[j,i]=1; dst[j,i]=10*j+i;
    }
    Array<float,2> old=dst;
    relax(src,&dst);
    for (int j=0; j<5; ++j) for (int i=0; i<3; ++i) print(int(dst[j,i]));
    print(int(old[3,2]));
}
"""

PITCH = """
gpu void accumulate(int base, int pitch, int depth, Array<float,2> data, Array<float>& out) {
    parallel for (int r, int c : range(2,5)) {
        float sum=0;
        for (int k=0; k<depth; ++k) sum+=data[k,c];
        out[base+r*pitch+c]+=sum;
    }
}
cpu void main() {
    Array<float,2> data(2,5); Array<float> out(15);
    for (int j=0; j<15; ++j) out[j]=j;
    for (int i=0; i<5; ++i) {data[0,i]=1; data[1,i]=i;}
    accumulate(1,7,2,data,&out);
    accumulate(1,7,0,data,&out);
    for (int j=0; j<15; ++j) print(int(out[j]));
}
"""


class ScheduleTest(GpuTest):
    def test_head(self):
        layers = (EXAMPLES / "compute/gpt/layers.vg").as_posix()
        source = f'import "{layers}";' + """
cpu void main() {
    Array<float,3> x(1,2,3); Array<float> w(16); Array<float,2> y(2,5);
    for (int n=0; n<2; ++n) for (int i=0; i<3; ++i) x[0,n,i]=n+i;
    for (int j=0; j<16; ++j) w[j]=j;
    head(x,w,1,&y);
    for (int n=0; n<2; ++n) for (int v=0; v<5; ++v) print(int(y[n,v]));
}
"""
        self.assertIn("rows0.four", products(source, target="native").host)
        expected = [sum((n+i)*(1+3*v+i) for i in range(3)) for n in range(2) for v in range(5)]
        self.assertEqual(observe(source, "native", {}), (expected, None))
        self.assertEqual(observe(source.replace("w(16)", "w(15)"), "native", {}), ([], "E0201"))

    def test_scalar_aliases(self):
        source = PITCH.replace("float sum=0;", "int size=depth; int end=size; float sum=0;").replace("k<depth", "k<end")
        self.assertIn("rows0.four", products(source, target="native").host)
        self.assertEqual(observe(source, "native", {}), observe(PITCH, "native", {}))
        for init in ("r", "c", "int(data[0,c])", "depth; size=1", "depth/pitch"):
            with self.subTest(init=init):
                self.assertNotIn('"rows0', products(source.replace("size=depth", "size="+init), target="native").host)

    def test_pointwise_math(self):
        source = """
gpu void root(Array<float,2> x, Array<float,2>& y) {
    parallel for (int r, int c : range(2,5)) y[r,c] = sqrt(max(x[r,c],0));
}
cpu void main() {
    Array<float,2> x(2,5); Array<float,2> y(2,5);
    x[0,0]=-1; x[1,4]=9;
    root(x,&y);
    print(int(y[0,0])); print(int(y[1,4]));
}
"""
        self.assertIn('"rows0', products(source, target="native").host)
        self.assertEqual(observe(source, "native", {}), ([0, 3], None))

    def test_versions_and_tail(self):
        for source, marker in ((NEIGHBORS, "rows0.swap.interior"), (PITCH, "rows0.four")):
            host = products(source, target="native").host
            self.assertIn(marker, host)
            self.assertIn("kernel0", host)
            self.assertNotIn(marker, products(source, target="native", reference=True).host)
        self.assertEqual(observe(PITCH, "native", {}),
                         ([0, 2, 4, 6, 8, 10, 6, 7, 9, 11, 13, 15, 17, 13, 14], None))

    def test_unproved(self):
        for source in (PITCH.replace("data[k,c]", "data[k,int(data[k,c])]"),
                       PITCH.replace("++k", "k+=2"),
                       PITCH.replace("sum+=data[k,c];", "{ if (k>0) break; sum+=data[k,c]; }"),
                       PITCH.replace("base+r*pitch+c", "base+r*c"),
                       NEIGHBORS.replace("line+1 < dst.length(1)", "line+1 < src.length(1)"),
                       PITCH.replace("float sum=0;", "float sum=0; int end=depth;").replace(
                           "k<depth", "k<end").replace("sum+=data[k,c];", "{ sum+=data[k,c]; end=0; }")):
            with self.subTest(source=source):
                self.assertNotIn('"rows0', products(source, target="native").host)

    def test_failed_guards(self):
        for source, code in ((PITCH.replace("1,7,2", "1,4,2"), "E0203"),
                             (PITCH.replace("data(2,5)", "data(3,4)").replace("i<5", "i<4"), "E0201"),
                             (NEIGHBORS.replace("dst[col,line-1]", "dst[col-1,line]"), "E0201"),
                             (NEIGHBORS.replace("dst[col,line-1]", "dst[col,line-1]+dst[col,line-2]"), "E0201"),
                             (PITCH.replace("1,7,2", "1,2147483647,2"), "E0201")):
            values, error = self.report(source, targets=("native",))
            self.assertFalse(values)
            self.assertTrue(error.startswith(code), error)

    def test_vulkan_uses_only_safe_variant(self):
        plan = parse(NEIGHBORS).plan
        checked = plan[0]
        fast = plan[checked.fast]
        self.assertFalse(checked.turn)
        self.assertTrue(any(n.op == "valid" for n in checked.loops[0].walk()))
        self.assertFalse(any(n.op == "valid" for n in fast.loops[0].walk()))
        # Only the fast variant gives the quotient to the second source axis.
        self.assertEqual(fast.loops[0].args[0].body[0].args[0].name, "col")
        self.assertNotEqual(checked.loops[0].args[0].body[0].args[0].name, "col")

    def test_snapshot(self):
        expected = [1 + sum(10*x+y for x, y in ((j-1,i), (j+1,i), (j,i-1), (j,i+1))
                            if 0 <= x < 5 and 0 <= y < 3) for j in range(5) for i in range(3)]
        self.assertEqual(observe(NEIGHBORS, "native", {}), (expected + [32], None))
        shared = NEIGHBORS.replace("relax(src,&dst)", "relax(dst,&dst)")
        both = [value - 1 + 10*(i//3) + i%3 for i, value in enumerate(expected)]
        self.assertEqual(observe(shared, "native", {}), (both + [32], None))
        if DEVICE:
            got, stats = self.run_program(NEIGHBORS)
            self.assertEqual(got, expected + [32])
            self.assertFalse(stats.get("layout_copies", 0))
            self.assertEqual(self.run_program(shared)[0], both + [32])
