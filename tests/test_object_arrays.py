"""A CPU collection holds complete record values, including independently shaped resource fields."""
import unittest

from .differential import observe
from .gpu import APPLICATIONS
from .programs import parse
from .reference import evaluate


TYPES = """
struct Pair { int a; int b; };
struct Layer { Array<int> w; Pair tag; };
struct Model { Array<Layer> layers; int count; };
cpu Layer create(int n) {
    print(n);
    Array<int> w(n);
    w[n-1] = n;
    return {w,{n,10}};
}
cpu void add(Layer& obj) {
    obj.w[0]+=2;
    ++obj.tag.a;
}
cpu void both(Layer& a, Layer& b) {
    add(&a);
    add(&b);
}
"""

CASES = {
    "list": ("""
        Array<Layer,1> a = {create(1),create(3)};
        add(&a[0]);
        Array<Layer> old = a;
        add(&a[0]);
        print(old[0].w[0]); print(a[0].w[0]);
        print(old[0].tag.a); print(a[0].tag.a);
        a[1]=a[0];
        print(a[1].w.length()); print(old[1].w.length());
        add(&a[1]);
        print(a[1].w[0]); print(a[0].w[0]);
    """, [1,3,3,5,2,3,1,3,7,5]),
    "repeat": ("""
        int n=3;
        Array<Layer> a(n,create(1));
        a[n-1]=create(5);
        print(a.length()); print(a[2].w.length());
        add(&a[0]); print(a[0].w[0]); print(a[1].w[0]);
        print(a[0].tag.a); print(a[1].tag.a);
    """, [1,5,3,5,3,1,2,1]),
    "nested": ("""
        Array<Layer> a(2,create(1));
        Array<Model> m={Model{a,2},Model{a,2}};
        Array<Model> old=m;
        m[0].layers[0].w[0]=8;
        print(old[0].layers[0].w[0]); print(m[0].layers[0].w[0]);
        print(m[1].layers[0].w[0]); print(a[0].w[0]);
        int i=0;
        m[i+1].layers[0]=create(4);
        print(m[1].layers[0].w[3]); print(m[0].layers[0].w.length());
        ++m[0].count; print(m[0].count); print(m[1].count);
    """,[1,1,8,1,1,4,4,1,3,2]),
    "borrow": ("""
        Array<Layer> a(2,create(1));
        int i=0;
        int j=1;
        both(&a[i],&a[j]);
        print(a[0].w[0]); print(a[1].w[0]);
    """,[1,3,3]),
}

CALLS = TYPES + """
cpu Array<Layer> make(int n) {
    Array<Layer> a(n,create(1));
    a[n-1]=create(2);
    return a;
}
cpu Layer saved(Array<Layer> a) { return a[1]; }
cpu void replace(Array<Layer>& a) { a=make(3); }
cpu Model makeModel(int n) { return {make(n),n}; }
gpu void step(Layer src, Layer& dst) {
    parallel for (int i:range(dst.w.length()))
        dst.w[i]=src.w[0]+src.tag.a+i;
}
cpu void main() {
    Array<Layer> layers=make(2);
    Layer old=saved(layers);
    step(layers[0],&layers[1]);
    print(layers[1].w[1]); print(old.w[1]);
    replace(&layers);
    print(layers.length()); print(layers[2].w[1]);
    Model m=makeModel(4);
    step(m.layers[0],&m.layers[3]);
    print(m.layers[3].w[1]); print(m.count);
    print(make(3)[2].w[1]);
}
"""

class ObjectArrays(unittest.TestCase):
    def check(self, source, values, error=None):
        self.assertEqual(evaluate(source), (values, error))
        for target in APPLICATIONS if "gpu " in source else ("native",):
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {}), (values,error))

    def test_values(self):
        for name,(body,expected) in CASES.items():
            with self.subTest(case=name):
                self.check(TYPES+"cpu void main() {"+body+"}",expected)

    def test_linear_layers_with_different_shapes(self):
        self.check("""
struct Linear { Array<float,2> weight; Array<float> bias; };
cpu Linear make(int n, int m) {
    Array<float,2> w(m,n);
    Array<float> b(m);
    w[m-1,n-1]=2;
    b[0]=1;
    return Linear{w,b};
}
gpu void linear(Linear p, Array<float> x, Array<float>& y) {
    parallel for (int i:range(y.length())) {
        float v=p.bias[i];
        for (int j=0; j<x.length(); ++j) v+=p.weight[i,j]*x[j];
        y[i]=v;
    }
}
cpu void main() {
    Array<Linear> layers={make(2,3),make(3,1)};
    Array<float> x={2,5};
    Array<Linear> original=layers;
    layers[1].bias[0]=4;
    for (int k=0; k<layers.length(); ++k) {
        Array<float> y(layers[k].bias.length());
        linear(layers[k],x,&y);
        x=y;
        print(x[x.length()-1]);
    }
    print(original[1].bias[0]);
}
""", [10.0,24.0,1.0])

    def test_calls(self):
        self.check(CALLS, [1,2,3,2,1,2,3,2,1,2,3,4,1,2,2])

    def test_conflicts(self):
        source = TYPES+"""
cpu void main() {
    Array<Layer> a(2,create(1));
    int i=1;
    both(&a[i],&a[1]);
}
"""
        self.check(source,[1],"E0103")
        with self.assertRaisesRegex(ValueError,"E0103"):
            parse(source.replace("&a[i]", "&a[1]"))
        self.check(source.replace("both(&a[i],&a[1]);","print(a[2].tag.a);"),[1],"E0201")


    def test_read_part_before_replacing_array(self):
        source = """
struct M { Array<int,2> a; };
cpu int reset(Array<M>& records) {
    Array<int,2> a(1,3);
    Array<M> t={M{a}};
    records=t;
    return 1;
}
cpu void probe(Array<int> p, int v) { print(p[0]); }
cpu void main() {
    Array<int,2> a(2,3);
    Array<M> records(2,M{a});
    probe(records[1].a[1],reset(&records));
}
"""
        self.assertEqual(evaluate(source), ([], "E0103"))
        with self.assertRaisesRegex(ValueError,"E0103"):
            parse(source)

    def test_host_only(self):
        for decl in ("gpu void bad(Model m) {}", "gpu void bad(Array<Layer> a) {}",
                     "cpu void bad() { Array<Layer,2> a(1,create(1)); }"):
            with self.subTest(decl=decl), self.assertRaises(ValueError):
                parse(TYPES + decl + "cpu void main() {}")

    def test_replaced_target(self):
        self.check("""
struct Leaf { Array<int> x; };
cpu int mark(int i) { print(i); return i; }
cpu int reset(Array<Leaf>& a) {
    print(90);
    Array<Leaf> one={a[0]};
    a=one;
    return 0;
}
gpu void clearField(Leaf& a) {
    parallel for (int i : range(a.x.length())) a.x[i]=0;
}
cpu void main() {
    Array<int> data(2);
    Array<Leaf> a(2,Leaf{data});
    clearField(&a[0]);
    int i=1;
    a[i].x[reset(&a)]=mark(7);
}
""", [90, 7], "E0201")

    def test_checked_length(self):
        self.check("""
struct Scene { Array<int> src; Array<int> visible; };
gpu bool valid(int v) { return v>=0; }
gpu void filterScene(Scene& s) { s.visible=filter(s.src,valid); }
gpu void copy(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) dst[i]=src[i];
}
cpu void show(Array<int> input) {
    Array<int> out(input.length());
    copy(input,&out);
    print(out.length());
    print(out[1]);
}
cpu void main() {
    Array<int> a={1,-1,2};
    Array<int> b(3);
    Array<Scene> scenes={Scene{a,b}};
    filterScene(&scenes[0]);
    show(scenes[0].visible);
    show(a);
}
""", [2,2,3,-1])

    def test_order(self):
        source = TYPES+"""
cpu int tick(int n) { print(n); return 1; }
cpu int reset(Array<Layer>& a) { Array<Layer> x(2,create(2)); a=x; return 1; }
cpu void check2(Layer& a,int b) { a.w[0]=b; print(a.w[1]); }
cpu void main() {
    Array<Layer> a(2,create(1));
    ACTION
}
"""
        for action,values,err in [
            ("a[tick(5)].w[0]+=3; print(a[1].w[0]);",[1,5,4],None),
            ("++a[tick(5)].tag.a; print(a[1].tag.a);",[1,5,2],None),
            ("print(a[1].w[reset(&a)]);",[1,2],"E0201"),
            ("check2(&a[tick(5)],reset(&a)); print(a[1].w[0]);",[1,5,2,2,1],None),
            ("int i=3; both(&a[i],&a[i]);",[1],"E0201"),
        ]:
            with self.subTest(action=action):
                self.check(source.replace("ACTION",action), values, err)
