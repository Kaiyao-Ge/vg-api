"""Composite arguments disappear before planning. Ordinary numeric elements keep their layout."""
import unittest

from .differential import observe
from .gpu import APPLICATIONS
from .programs import parse, products
from .reference import evaluate


TYPES = """
struct Cell { int x; int y; };
struct Block { Array<int> a; Cell offset; };
struct Pair { Block left; Block right; };
struct Model { int count; Pair p; Array<int> unused; };
cpu Block makeBlock(int x) {
    print(x);
    return {{x,x+1},{x+2,x+3}};
}
cpu Model model(int n) {
    return {n,{makeBlock(n),makeBlock(n+10)},{7}};
}
cpu Pair selectPair(Model m, int k) {
    if (k>0) return m.p;
    return Pair{m.p.right,m.p.left};
}
gpu int readAt(Array<int> a, int i) { return a[i]; }
gpu void step(Model src, Block& dst) {
    parallel for (int i:range(dst.a.length())) {
        dst.a[i]=readAt(src.p.right.a,i)+src.p.left.offset.x+src.count;
    }
}
cpu void change(Block& b) {
    b.a[0]+=100;
    ++b.offset.x;
}
"""

PROGRAM = TYPES + """
cpu void main() {
    Model m = model(1);
    Model old = m;
    step(m,&m.p.right);
    print(m.p.right.a[1]);
    print(old.p.right.a[1]);
    m.p={m.p.right,m.p.left};
    print(m.p.left.a[0]);
    print(m.p.right.a[0]);
    change(&m.p.left);
    print(m.p.left.a[0]);
    print(m.p.left.offset.x);
    m.p=m.count>0 ? selectPair(old,0) : model(100).p;
    print(m.p.right.a[0]);
    print(m.p.left.a[0]);
    m.p.left=model(4).p.right;
    print(m.p.left.a.length());
    print(m.p.left.offset.y);
    print(model(6).p.left.a[1]);
    Block copy=m.p.left;
    change(&copy);
    print(m.p.left.a[0]);
    Array<Cell> cells={m.p.left.offset,copy.offset};
    print(cells[1].x);
}
"""

IMAGES = """
struct Light { Image<float> color; Images<float> layers; };
struct World { Light light; Array<int> values; };
gpu void paint(World& w) {
    parallel for (int y,int x:range(w.light.color.length(0),w.light.color.length(1)))
        w.light.color[y,x]=float(w.values[x]);
}
gpu void sampleLight(World w, Array<int>& dst) {
    parallel for (int i:range(dst.length()))
        dst[i]=int(w.light.color[0,i]+w.light.layers[1][0,i]);
}
cpu void main() {
    Image<float> color(1,2);
    Images<float> layers(2,1,2);
    World w={{color,layers},{3,4}};
    World old=w;
    paint(&w);
    w.light.layers[1]=w.light.color;
    sampleLight(w,&w.values);
    print(w.values[1]);
    sampleLight(old,&w.values);
    print(w.values[1]);
}
"""

ROWS = """
struct Input { Array<int> data; Array<int> extra; };
struct Layer { Input row; };
cpu int tick(int x) { print(x); return x; }
gpu void apply(Layer q, Array<int>& dst) {
    parallel for (int i:range(dst.length())) dst[i]=q.row.data[i]+1;
}
cpu void main() {
    Array<int,2> x(3,2);
    x[1,0]=10;
    Layer saved={{x[1],x[0]}};
    apply(Layer{{x[tick(1)],x[tick(0)]}},&x[tick(2)]);
    print(x[2,0]);
    apply(saved,&saved.row.data);
    print(saved.row.data[0]);
    print(x[1,0]);
    apply(Layer{{x[1],x[tick(3)]}},&x[tick(0)]);
}
"""


class CompositeTest(unittest.TestCase):
    def test_packed_rows(self):
        expected = ([1,0,2,11,11,10,3], "E0201")
        self.assertEqual(evaluate(ROWS), expected)
        for target in APPLICATIONS:
            for fuse in (True,False):
                with self.subTest(target=target, fuse=fuse):
                    self.assertEqual(observe(ROWS,target,dict(fuse=fuse)), expected)

    def test_values(self):
        for source, expected in ((PROGRAM, [1,11,16,12,15,1,115,14,1,11,4,14,2,17,6,16,7,14,17]),
                                 (IMAGES, [8,0])):
            with self.subTest(images=source == IMAGES):
                self.assertEqual(evaluate(source), (expected, None))
                for target in APPLICATIONS:
                    if source == IMAGES and target == "native":
                        with self.assertRaisesRegex(ValueError, "E0102.*requires graphics"):
                            parse(source, target=target)
                        continue
                    for fuse in (True, False):
                        with self.subTest(target=target, fuse=fuse):
                            self.assertEqual(observe(source, target, dict(fuse=fuse)), (expected, None))

    def test_layout(self):
        for target in ("native", "vulkan"):
            program = parse(PROGRAM, target=target)
            self.assertIn("Cell", program.records)
            for name in ("Block", "Pair", "Model"):
                self.assertNotIn(name, program.records)
                self.assertNotIn(name, [p.type.name for f in program.functions.values() for p in f.params])
        self.assertNotIn("unused", "\n".join(products(PROGRAM).plan))

    def test_region_needs_a_snapshot(self):
        source = """
struct P { Array<int> a; };
gpu void inner(P x, P& y) {
    parallel for (int i:range(y.a.length())) y.a[i]=99;
    parallel for (int i:range(y.a.length())) y.a[i]=x.a[i]+1;
}
STAGE void outer(P& z) { inner(z,&z); }
cpu void main() { P p={{5}}; outer(&p); print(p.a[0]); }
"""
        with self.assertRaisesRegex(ValueError, "E0103.*CPU scope"):
            parse(source.replace("STAGE", "gpu"))
        for signature, arguments in (("P x, Array<int>& y", "z,&z.a"), ("Array<int> x, P& y", "z.a,&z")):
            with self.assertRaisesRegex(ValueError, "E0103.*CPU scope"):
                parse(source.replace("STAGE", "gpu").replace("inner(z,&z)", "call("+arguments+")") +
                      "gpu void call("+signature+") { parallel for (int i:range(1)) {} }")
        hosted = source.replace("STAGE", "cpu")
        self.assertEqual(evaluate(hosted), ([6], None))
        for target in APPLICATIONS:
            self.assertEqual(observe(hosted, target, {}), ([6], None))

    def test_region_forwards_fields(self):
        source = """
struct Field { Array<int> data; int k; };
struct Inputs { Field left; Field right; };
gpu int fetch(Array<int> x, int i) {
    int q=x[i]+x.length();
    if (i>0) q+=x[0];
    return q;
}
gpu void shift(Array<int> a, Array<int>& b) {
    parallel for (int i:range(b.length())) b[i]=fetch(a,i);
}
gpu void rewrite(Array<int> a, Array<int>& b) {
    parallel for (int i:range(b.length())) b[i]=99;
    parallel for (int i:range(b.length())) b[i]=a[i]+1;
}
gpu void forward(Inputs p, Array<int>& dst) { shift(p.right.data,&dst); }
gpu void inplace(Field& p) { shift(p.data,&p.data); }
gpu void update(Inputs& p) {
    shift(p.left.data,&p.right.data);
    rewrite(p.left.data,&p.left.data);
}
cpu void main() {
    Array<int,2> a(3,3);
    a[1]={1,2,3};
    a[2]={11,12,13};
    forward(Inputs{{a[1],0},{a[2],2}},&a[0]);
    print(a[0,0]); print(a[0,1]); print(a[0,2]);
    Inputs q={{a[1],1},{a[2],2}};
    inplace(&q.right);
    print(q.right.data[1]);
    update(&q);
    print(q.left.data[1]); print(q.right.data[1]); print(a[2,1]);
}
"""
        expected = ([14,26,27,26,3,6,12], None)
        self.assertEqual(evaluate(source), expected)
        for target in APPLICATIONS:
            for fuse in (True, False):
                with self.subTest(target=target, fuse=fuse):
                    self.assertEqual(observe(source, target, dict(fuse=fuse)), expected)

    def test_borrow_paths(self):
        for body in ("m.p.left.a[0]=9;", "m.p.left.offset.x=0;", "m.p.left=m.p.right;", "change(&m.p.left);",
                     "change(&makeBlock(1));", "change(&Block{m.p.left.a,m.p.right.offset});",
                     "both(&t,&t.p.left);", "both(&t,&t.p.right);", "read(t,replace(&t.p.left));"):
            source = TYPES + """
cpu void both(Model& m, Block& b) {}
cpu void read(Model m, int k) { print(m.count); }
cpu int replace(Block& b) { b.a[0]=1; return 1; }
cpu void test(Model m) { Model t=m; BODY }
cpu void main() { test(model(1)); }
""".replace("BODY", body)
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "E0103"):
                    parse(source)
                self.assertEqual(evaluate(source)[1], "E0103")

    def test_device_boundaries_and_limits(self):
        for extra, message in (
            ("Array<Model> a(3);", "CPU scope"),
            ("gpu Model f() {return model(1);}", "CPU scope"),
            ("gpu void f(Model m){parallel for(int i:range(1)) m.p.right.a[i]=3;}", "m.p.right.a is read-only"),
            ("struct Recursive { Recursive again; };", "Unsupported field"),
            ("struct T0 { Array<int> a; };" + "".join(
                f"struct T{i+1} {{ T{i} a; T{i} b; }};" for i in range(9)), "T9 exceeds"),
            ("struct T0 { Array<int> a; };" + "".join(
                f"struct T{i+1} {{ T{i} a; }};" for i in range(32)), "T32 exceeds"),
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                parse(TYPES + extra + "cpu void main() {}")
