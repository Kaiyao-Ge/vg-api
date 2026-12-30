"""Index and extent proofs survive local names and calls, including calls that cannot be fused."""
import unittest

from .differential import observe
from .programs import analyze, parse, products


LINEAR = """
gpu int offset(int r, int width, int k) { BODY }
gpu void linear(Array<float,2> x, Array<float> w, Array<float,2>& y) {
    parallel for (int n, int o : range(y.length(0), y.length(1))) {
        int width = x.length(1);
        float sum = 0;
        for (int i=0; i<width; ++i) sum += x[n,i] * w[offset(o,width,i)];
        y[n,o] = sum;
    }
}
cpu void main() {
    Array<float,2> x(3,4); Array<float> w(20); Array<float,2> y(3,5);
    x[1,2]=3; w[18]=5;
    print(7); linear(x,w,&y); print(int(y[1,4]));
}
"""

SLIDE = """
gpu void slide(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(dst.length())) dst[i] = i==0 ? src[i] : src[i]+src[i-1];
}
gpu void scale(Array<int> x, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = 2*x[i];
}
cpu void main() {
    Array<int> a(9); Array<int> b(9); Array<int> c(9);
    a[2]=3; a[3]=4;
    slide(a,&b); GAP scale(b,&c); print(c[3]);
}
"""


class CallProofTest(unittest.TestCase):
    def test_named_products(self):
        for body in ("return r*width+k;", "int start=r*width; int next=start+k; return next;"):
            source = LINEAR.replace("BODY", body)
            self.assertIn("rows0.four", products(source, target="native").host)
            self.assertTrue(any(batch.turn for batch in parse(source).plan))
            self.assertEqual(observe(source, "native", {}), ([7, 15], None))
            self.assertEqual(observe(source.replace("w(20)", "w(19)"), "native", {}), ([7], "E0201"))

    def test_keep_computed_values(self):
        for body in ("int start=r*width; return start+start+k;",
                     "int start=r*width; start+=k; return start;",
                     "int start=r*width; return start/width+k;"):
            loop = analyze(LINEAR.replace("BODY", body)).functions["linear"].body[0]
            self.assertTrue(any(n.op == "call" and n.name == "offset" for n in loop.walk()))

    def test_same_length(self):
        for gap, values in (("", [14]), ("print(b[2]);", [3, 14])):
            source = SLIDE.replace("GAP", gap)
            for fuse in (True, False):
                self.assertIsNone(parse(source, fuse=fuse).fault)
                self.assertEqual(observe(source, "native", {"fuse": fuse}), (values, None))

    def test_unknown_or_different_lengths(self):
        for change in ("Array<int> small(5);", "Array<int> small(c[3]-9);"):
            source = SLIDE.replace("GAP", "").replace("print(c[3]);", "print(c[3]); "+change+" slide(small,&b);")
            self.assertIsNotNone(parse(source, fuse=False).fault)
            self.assertEqual(observe(source, "native", {}), ([14], "E0201"))

    def test_wrapped_comparison(self):
        source = """
Array<int> a(2); Array<int> b(2);
gpu int tag(int i) { int z=i*1; return z+2147483647; }
gpu void run() { parallel for (int i : range(2)) if (tag(i)<0) b[i]=a[i+2]; }
cpu void main() { print(3); run(); print(b[1]); }
"""
        self.assertIsNotNone(parse(source).fault)
        self.assertEqual(observe(source, "native", {}), ([3], "E0201"))

    def test_clamp_limits_the_wrapped_result(self):
        source = """
Array<int> a={7,9}; Array<int> b(2);
gpu void read(int start) {
    parallel for (int i : range(2)) b[i]=a[clamp(start+i,0,1)];
}
cpu void main() { read(2147483647); print(b[0]); print(b[1]); }
"""
        self.assertIsNone(parse(source).fault)
        self.assertEqual(observe(source, "native", {}), ([9, 7], None))

    def test_unexecuted_access(self):
        source = """
Array<int> a(2); Array<int> b(2);
gpu int index(int i) { int j=i+1; return j; }
gpu void run() { parallel for (int i : range(2)) b[i]=a[index(i)]; }
cpu void main() { print(3); if (a[0]>0) run(); print(b[1]); }
"""
        self.assertEqual(observe(source, "native", {}), ([3, 0], None))

    def test_wrapped_access_stays_at_runtime(self):
        helpers = [
            "gpu int calc(int a, int b) { int k=a+b; return k; }",
            "gpu int wrap(int a, int b) { return calc(a,b); }",
            "gpu int outer(int a, int b) { return wrap(a,b); }",
        ]
        step = "gpu void step() { parallel for (int i : range(3)) y[i]=x[outer(i,1)]; }"
        for order in (helpers+[step], [step]+helpers[::-1]):
            source = "Array<int> x={2,3,4}; Array<int> y(3);\n" + "\n".join(order) + """
cpu void main() { print(7); if (x[0]<0) step(); print(9); }
"""
            self.assertIsNotNone(parse(source).fault)
            self.assertEqual(observe(source, "native", {}), ([7, 9], None))
            self.assertEqual(observe(source.replace("x[0]<0", "x[0]>0"), "native", {}), ([7], "E0201"))

    def test_logical_axis(self):
        source = """
gpu void read(Array<int,2> a, Array<int>& b) {
    parallel for (int i : range(1)) b[i]=a[0,3];
}
cpu void main() { Array<int,2> a(2,3); Array<int> b(1); print(3); read(a,&b); print(b[0]); }
"""
        self.assertEqual(observe(source, "native", {}), ([3], "E0201"))

    def test_live_length(self):
        source = """
Array<int> a(9); Array<int> selected;
gpu bool keep(int x) { return x > 0; }
gpu void pick() { selected = filter(a,keep); }
""" + SLIDE.split("cpu void main")[0] + """
cpu void main() {
    Array<int> b(9);
    a[2]=3; pick(); print(selected.length()); slide(selected,&b); print(b[2]);
}
"""
        self.assertEqual(observe(source, "native", {}), ([1], "E0201"))
