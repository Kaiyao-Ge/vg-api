"""Where the length of an array comes from: its declaration, its value or the last selection written to it."""
import unittest

from .differential import mismatch, observe
from .reference import evaluate
from .test_app import APPLICATIONS


VALUES = """
struct S { Array<int> x; };
Array<int> a = {1,2,3};
Array<int> b(3);
Array<int> d(3);
int total = 0;
gpu bool good(int x) { return x > 1; }
gpu bool high(int x) { return x > 2; }
gpu int add(int x, int y) { return x + y; }
gpu int next(int x) { return x + 1; }
gpu void sel() { b = filter(a,good); }
gpu void top() { b = filter(a,high); }
gpu void follow() { b = map(a,next); }
gpu void again() { b = filter(a,good); b = map(b,next); total = sum(b); }
gpu void topD() { d = filter(a,high); }
gpu void pick(Array<int> src, Array<int>& dst) { dst = filter(src,good); }
gpu Array<int> kept(Array<int> x) { return filter(x,good); }
gpu void twice() { b = map(b,b,add); }
gpu void measure(Array<int> x) { total = sum(x); }
gpu void largest(Array<int> x) { total = max(x); }
gpu void multiply(Array<int> x, Array<int> y) { total = dot(x,y); }
gpu void both(Array<int> x, Array<int> y, Array<int>& z) { z = map(x,y,add); }
gpu void fill(Array<int>& x) { parallel for (int i : range(b.length())) x[i] = b[i]; }
gpu int count(int x) { return x + b.length(); }
gpu void counted() { d = map(a,count); }
cpu Array<int> list() { return {1,2,3}; }
cpu Array<int> same(Array<int> x) { return x; }
cpu void set(Array<int>& x, Array<int> y) { x = y; pick(a,&x); }
cpu void unless(Array<int> c, int k) { if (k != 1) b = c; }
cpu void old(Array<int> x) { top(); multiply(b,x); }
cpu void show(Array<int> x) { print(x.length()); print(x[0]); }
cpu void main() { BODY }
"""
# A length belongs to the value. Only the launch that writes a selection gives the array another one.
LENGTHS = {
    "declared": ("print(b.length()); print(b[2]); sel(); show(b);", [3,0,2,2]),
    "declared local": ("Array<int> x(4); print(x.length()); pick(a,&x); show(x);", [4,2,2]),
    "summed before": ("b[1]=4; measure(b); print(total); sel(); measure(b); print(total);", [4,5]),
    "list": ("b={7,8,9}; show(b); sel(); show(b);", [3,7,2,2]),
    "list in a field": ("S s={{4,5,6}}; b=s.x; sel(); show(b); show(s.x);", [2,2,3,4]),
    "list result": ("b=list(); sel(); show(b);", [2,2]),
    "replaced": ("Array<int> c(3); c[0]=9; b=c; sel(); show(b); show(c); b[0]=8; show(c);", [2,2,3,9,3,9]),
    "runtime size": ("int n=3; Array<int> c(n); b=c; sel(); show(b);", [2,2]),
    "the source stays fixed": ("Array<int> c(3); c[0]=9; b=c; sel(); largest(c); print(total);", [9]),
    "larger": ("Array<int> c(7); b=c; sel(); show(b); show(c);", [2,2,7,0]),
    "smaller": ("Array<int> c(1); b=c; print(b.length()); sel();", "E0202"),
    "smaller by a runtime size": ("int n=2; Array<int> c(n); b=c; sel();", "E0202"),
    "smaller, then replaced": ("Array<int> c(2); Array<int> e(4); b=c; show(b); b=e; sel(); show(b);", [2,0,2,2]),
    "smaller in a branch": ("Array<int> c(2); if (a[1]>0) b=c; sel();", "E0202"),
    "smaller in a loop": ("Array<int> c(2); for (int i=0; i<2; ++i) { sel(); b=c; }", "E0202"),
    "reset in a loop": ("Array<int> c(2); Array<int> e(4); for (int i=0; i<2; ++i) { b=e; sel(); b=c; } show(b);", [2,0]),
    "two owners": ("Array<int> c(3); c[0]=9; b=c; d=c; sel(); topD(); show(b); show(d); show(c);", [2,2,1,3,3,9]),
    "copy of a selection": ("sel(); Array<int> e=b; top(); measure(e); print(total); measure(b); print(total);", [5,3]),
    "copy after a replacement": ("Array<int> c(3); b=c; sel(); d=b; Array<int> e=d; topD(); show(b); show(d); show(e);",
                                 [2,2,1,3,2,2]),
    "selection of a copy": ("Array<int> e=a; Array<int> x=kept(e); show(x);", [2,2]),
    "through a result": ("Array<int> c(3); c[0]=9; b=same(c); sel(); show(b); show(c);", [2,2,3,9]),
    "through a borrow": ("Array<int> c(3); c[0]=9; set(&b,c); show(b); show(c);", [2,2,3,9]),
    "after a return": ("Array<int> c(3); unless(c,a[0]); sel(); show(b);", [2,2]),
    "input and output": ("Array<int> c(3); c[0]=9; Array<int> e=c; pick(c,&e); show(e); show(c);", [1,9,3,9]),
    "local": ("Array<int> c(5); Array<int> x(1); x=c; pick(a,&x); show(x); print(c.length());", [2,2,5]),
    "equal copies": ("sel(); Array<int> e=b; multiply(b,e); print(total); both(b,e,&d); show(d);", [13,2,4]),
    "different copies": ("sel(); Array<int> e=b; top(); multiply(b,e);", "E0202"),
    "range over a replacement": ("Array<int> c(3); b=c; fill(&d); sel(); a[1]=5; d[0]=7; fill(&d); show(d);", [3,2]),
    "range beyond a target": ("Array<int> c(5); Array<int> x(4); sel(); b=c; fill(&x);", "E0202"),
    "fixed after a selection": ("sel(); follow(); show(b); multiply(b,a); print(total); sel(); show(b);", [3,2,20,2,2]),
    "selection and map": ("again(); show(b); print(total);", [2,3,7]),
    "in place": ("sel(); b[0]=5; twice(); show(b); print(b[1]);", [2,10,6]),
    "nothing selected": ("a[1]=0; a[2]=0; sel(); print(b.length()); measure(b); print(total); fill(&d); print(d[0]);", [0,0,0]),
    "argument from before": ("sel(); old(b);", "E0202"),
    "read in a helper": ("counted(); print(d[0]); Array<int> c(4); b=c; sel(); counted(); print(d[0]); b=c; counted(); "
                         "print(d[0]);", [4,3,5]),
}
PROGRAMS = {name: (VALUES.replace("BODY", body), expected) for name, (body, expected) in LENGTHS.items()}
PROGRAMS["inferred from two sizes"] = """Array<int> a = {1,2,3}; Array<int> c(5); Array<int> y;
gpu int next(int x) { return x + 1; }
gpu void few() { y = map(a,next); }
gpu void many() { y = map(c,next); }
cpu void main() {
    print(y.length()); few(); print(y.length()); many(); print(y.length()); few(); print(y.length()); print(y[2]);
}""", [5,3,5,3,4]
PROGRAMS["inferred from an assigned input"] = """Array<int> a(4); Array<int> y;
gpu int next(int x) { return x + 1; }
gpu void run() { y = map(a,next); }
cpu void main() {
    print(y.length()); run(); print(y.length()); Array<int> c(8); c[7] = 6; a = c; run(); print(y.length()); print(y[7]);
    Array<int> d(2); a = d; run(); print(y.length()); print(y[1]);
}""", [8,4,8,7,2,1]
PROGRAMS["inferred, then assigned"] = """Array<int> a(4); Array<int> y;
gpu int next(int x) { return x + 1; }
gpu void run() { y = map(a,next); }
cpu void main() {
    print(y.length()); Array<int> c(8); y = c; print(y.length()); run(); print(y.length()); print(y[3]);
}""", [4,8,4,1]
PROGRAMS["inferred through parameters"] = """Array<int> y; Array<int> z; Array<int> a(2);
gpu int next(int x) { return x + 1; }
gpu void into(Array<int>& d, Array<int> s) { d = map(s,next); }
cpu void main() {
    print(y.length()); print(z.length()); Array<int> c(5); into(&y,c); print(y.length()); print(y[4]);
    into(&z,a); print(z.length());
}""", [5,5,5,1,2]


class LengthTest(unittest.TestCase):
    def test_a_length_belongs_to_the_value(self):
        for name, (source, expected) in PROGRAMS.items():
            expected = ([], expected) if isinstance(expected, str) else (expected, None)
            # The interpreter finds the first subscript outside, not the range.
            runs = [("reference", evaluate(source))] if name != "range beyond a target" else []
            for target in APPLICATIONS:
                for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                    try:
                        runs.append((f"{target} {options}", observe(source, target, options)))
                    except RuntimeError as ex:
                        runs.append((f"{target} {options}", ([str(ex)[-300:]], "crash")))
            for run, (values, code) in runs:
                with self.subTest(name, run=run):
                    # The compiler may report a missing capacity before anything runs.
                    self.assertEqual(mismatch(expected, (values if expected[0] else [], code)), "")
