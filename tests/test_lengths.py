"""Where the length of an array comes from: its declaration, its value or the last selection written to it."""
import unittest

from .cases import each
from .differential import mismatch, observe
from .reference import evaluate
from .test_app import APPLICATIONS
from .test_domains import SPLIT, ZIP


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
gpu void before(Array<int> x, Array<int>& y) { y = filter(a,good); d = map(x,next); }
gpu void mixed(Array<int> x, Array<int>& y) { y = filter(a,good); d = map(x,y,add); }
cpu Array<int> list() { return {1,2,3}; }
cpu Array<int> same(Array<int> x) { return x; }
cpu void set(Array<int>& x, Array<int> y) { x = y; pick(a,&x); }
cpu void unless(Array<int> c, int k) { if (k != 1) b = c; }
cpu void maybe(int x) { if (x > 0) return; b = a; }
cpu int either(int x) { if (x > 0) { b = a; return 1; } b = a; return 2; }
cpu Array<int> one(Array<int> x, Array<int> y, int k) { if (k > 0) return x; return y; }
cpu S wrap(Array<int> x) { return S{x}; }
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
    "range beyond a target": ("Array<int> c(5); Array<int> x(4); sel(); b=c; fill(&x);", "E0201"),
    "fixed after a selection": ("sel(); follow(); show(b); multiply(b,a); print(total); sel(); show(b);", [3,2,20,2,2]),
    "selection and map": ("again(); show(b); print(total);", [2,3,7]),
    "in place": ("sel(); b[0]=5; twice(); show(b); print(b[1]);", [2,10,6]),
    "nothing selected": ("a[1]=0; a[2]=0; sel(); print(b.length()); measure(b); print(total); fill(&d); print(d[0]);", [0,0,0]),
    "argument from before": ("sel(); old(b);", "E0202"),
    "read in a helper": ("counted(); print(d[0]); Array<int> c(4); b=c; sel(); counted(); print(d[0]); b=c; counted(); "
                         "print(d[0]);", [4,3,5]),
    "skipped by an early return": ("sel(); maybe(1); twice(); both(b,a,&d);", "E0202"),
    "assigned on every way out": ("sel(); either(1); both(b,a,&d); show(d);", [3,2]),
    "read-only argument from before": ("b={5,6,7}; before(b,&b); show(b); show(d); print(d[2]);", [2,2,3,6,8]),
    "read-only argument and result": ("b={5,6,7}; mixed(b,&b);", "E0202"),
    "each call has its own output": ("Array<int> e={1,2}; Array<int> x(2); Array<int> c={3,4,5}; Array<int> y(3); "
                                     "pick(e,&x); pick(c,&y); print(x.length()); print(y.length());", [1,3]),
    "a longer input": ("Array<int> x(2); Array<int> c={3,4,5}; pick(x,&d); pick(c,&x);", "E0202"),
    "a size from a replaced array": ("Array<int> x(2); x=a; Array<int> c(x.length()); c[2]=9; pick(c,&b); show(b);", [1,9]),
    "a size from another shape": ("Array<int> c=flatten(reshape(a,1,3)); pick(c,&b); show(b);", [2,2]),
    "a saved choice": ("Array<int> c(5); int g=a[2]; Array<int> t=g>5 ? c : a; pick(t,&b); show(b); "
                       "Array<int> u=one(a,c,1); Array<int> e(5); pick(u,&e); show(e);", [2,2,2,2]),
    "a field of a result": ("S s=wrap(a); pick(a,&s.x); show(s.x); show(a);", [2,2,3,1]),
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

FILTER = """Array<int> a = {1,2,3,4}; Array<int> f(4); Array<int> out(3); int n;
gpu bool keep(int x, int k) { return x < k; }
gpu int next(int x) { return x + 1; }
gpu void sel(int k) { f = filter(a,keep,k); }
"""
# A declaration in a GPU function starts again in every call.
PROGRAMS["temporaries start with zeros"] = """
gpu int most(Array<int> k) { Array<int> bins(4); scatterAdd(k,1,&bins); return max(bins); }
gpu void one(int k, Array<int>& to) {
    Array<int> t(3);
    parallel for (int i : range(3)) if (i == k) t[i] = 7;
    parallel for (int i : range(3)) to[i] = t[i];
}
cpu void main() {
    Array<int> k = {1,1,3}; print(most(k)); print(most(k)); Array<int> to(3);
    for (int i=0; i<3; ++i) { one(i,&to); for (int j=0; j<3; ++j) print(to[j]); }
}""", [2,2,7,0,0,0,7,0,0,0,7]
PROGRAMS["temporaries start with their length"] = FILTER + """
gpu int length() { Array<int> t(4); int s = t.length(); t = filter(a,keep,2); n = t.length(); return s; }
cpu void main() { print(length()); print(length()); print(n); }""", [4,4,1]
PROGRAMS["temporaries as long as a selection"] = FILTER + """
gpu int total() { Array<int> w(f.length()); parallel for (int i : range(w.length())) w[i] = 5; return sum(w); }
gpu void again() { Array<int> w(f.length()); f = filter(w,keep,9); }
gpu int first(Array<int> p) { Array<int> w(p.length()); parallel for (int i : range(1)) w[i] += p[i]; return sum(w); }
cpu void main() {
    sel(3); print(total()); sel(0); print(total()); sel(9); print(total()); sel(3); again(); print(f.length());
    Array<int> b = {7,8}; print(first(a)); print(first(b)); print(first(a));
}""", [10,0,20,2,1,7,1]
PROGRAMS["results in parameters"] = FILTER + """
gpu void into(Array<int>& u, int k) { u = filter(a,keep,k); n = u.length(); }
gpu void then(Array<int>& v, Array<int>& w) { v = filter(a,keep,3); w = map(v,next); }
gpu int count(Array<int> x) { return x.length(); }
cpu void main() {
    Array<int> p(4); Array<int> o(4); into(&p,3); print(n); print(p[1]); into(&f,2); print(n);
    then(&p,&o); print(o[1]); print(p[1]); print(count(f));
}""", [2,2,1,3,2,1]
PROGRAMS["a range over a selection"] = FILTER + """
gpu void copy(Array<int> x, Array<int>& to) { parallel for (int i : range(x.length())) to[i] = x[i]; }
cpu void main() { sel(3); copy(f,&out); print(out[1]); Array<int> g = f; copy(g,&out); print(out[0]); sel(9); copy(f,&out); }
""", [2,1], "E0201"
PROGRAMS["a range over a replaced selection"] = FILTER + """
gpu void copy() { parallel for (int i : range(f.length())) out[i] = f[i]; }
gpu void from(Array<int> x) { f = filter(x,keep,9); }
cpu void main() { sel(3); copy(); print(out[1]); int m = 5; Array<int> c(m); f = c; copy(); }
""", [2], "E0201"
PROGRAMS["inferred from an entry without a call"] = FILTER + """Array<int> y;
gpu void later(int k) { y = map(filter(a,keep,k),next); }
gpu void unused(Array<int> p, Array<int>& r) { Array<int> w(p.length()); w = map(p,next); r = filter(w,keep,3); }
cpu void main() { print(y.length()); }""", [4]

LAUNCHES = """Array<int> a = {1,2,3,4}; Array<int> b(4); Array<int> c(4); Array<int> out(4); Array<int> two = {4,2};
Array<int> more = {1,2,3,4,5}; Array<int> eight = {1,2,3,4,5,6,7,8}; Array<int> g(8); Array<int> big(1000);
gpu bool keep(int x, int k) { return x < k; }
gpu bool odd(int x) { return x % 2 == 1; }
gpu int add(int x, int y) { return x*10 + y; }
gpu int inc(int x) { return x + 1; }
gpu void sel(int k) { b = filter(a,keep,k); }
gpu void other(int k) { c = filter(a,keep,k); }
gpu void selg(int k) { g = filter(eight,keep,k); }
gpu void pick(Array<int> x, Array<int>& y, int k) { y = filter(x,keep,k); }
gpu void odds(Array<int> x, Array<int>& y) { y = filter(x,odd); }
gpu void copy(Array<int> x) { parallel for (int i : range(x.length())) out[i] = x[i]; }
gpu void both(Array<int> x, Array<int> y, Array<int>& z) { z = map(x,y,add); }
gpu int d(Array<int> x, Array<int> y) { return dot(x,y); }
cpu void show(Array<int> u) { print(u.length()); for (int i=0; i<u.length(); ++i) print(u[i]); }
"""
# The lengths of a launch are compared when it runs, whatever ran before and whoever calls it.
RUNS = {
    "equal after a selection": ("sel(3); print(d(b,b)); print(d(a,more));", [5], "E0202"),
    "equal after a selection, map": ("sel(3); both(b,b,&out); show(out); both(more,a,&out);", [2,11,22], "E0202"),
    "equal selections": ("sel(3); other(3); print(d(b,c)); both(b,c,&out); show(out);", [5,2,11,22]),
    "different selections": ("sel(3); other(4); print(1); print(d(b,c));", [1], "E0202"),
    "empty and not empty": ("sel(0); other(2); print(1); print(d(b,c));", [1], "E0202"),
    "not empty and empty": ("sel(0); other(2); print(1); both(c,b,&out); print(out.length());", [1], "E0202"),
    "empty selections": ("sel(0); other(0); print(d(b,c)); both(b,c,&out); print(out.length());", [0,0]),
    "selection and fixed": ("sel(9); print(d(b,a)); sel(4); print(d(a,b));", [30], "E0202"),
    "a result as the second input": ("sel(3); other(3); second(); show(b); other(4); second();", [2,11,22], "E0202",
                                     "gpu void second() { b = map(c,b,add); }"),
    "three inputs": ("sel(3); other(3); print(three(b,c,b)); print(three(a,a,a)); print(three(b,b,a));",
        [333,1110], "E0202", """
gpu int three(Array<int> x, Array<int> y, Array<int> z) { return sum(map(map(x,y,add),z,add)); }"""),
    "scan of two inputs": ("sel(4); other(4); run(b,c,&out); show(out); run(a,b,&out);", [3,11,33,66], "E0202",
                           "gpu void run(Array<int> x, Array<int> y, Array<int>& z) { z = scan(map(x,y,add)); }"),
    "compared twice": ("sel(4); other(4); print(run(b,c,&out)); other(2); print(run(b,c,&out));", [168], "E0202", """
gpu int run(Array<int> x, Array<int> y, Array<int>& z) {
    int s = dot(x,y); z = map(x,y,add); int t = dot(z,y); return s+t; }"""),
    "selected again in between": ("print(8); print(run());", [8], "E0202", """
gpu int run() { b = filter(a,keep,3); c = map(b,inc); b = filter(a,keep,4); return dot(b,c); }"""),
    "scatterAdd of selections": ("sel(4); other(4); run(b,c,&out); show(out); other(2); run(b,c,&out); print(out[0]);",
                                 [4,0,1,2,3], "E0202",
                                 "gpu void run(Array<int> k, Array<int> v, Array<int>& z) { scatterAdd(k,v,&z); }"),
    "more than one group": (
        "fill(); pick(big,&p,700); pick(big,&q,700); print(d(p,q)); pick(big,&q,701); print(d(p,q));",
        [114088450], "E0202", """Array<int> p(1000); Array<int> q(1000);
gpu void fill() { parallel for (int i : range(1000)) big[i] = i; }"""),
    "a runtime size, then replaced": (
        "int m = 4; Array<int> r(m); r[1] = 5; copy(r); show(out); sel(3); r = b; copy(r); show(out);",
        [4,0,5,0,0,4,1,2,0,0]),
    "a replaced runtime size": ("int m = 8; Array<int> r(m); if (a[0] > 1) r = b; sel(3); print(1); copy(r);",
        [1], "E0201"),
    "a target of a runtime size": ("int m = 8; Array<int> r(m); pick(a,&r,9); show(r); r = two; show(r);",
                                   [4,1,2,3,4,2,4,2]),
    "recursion with a longer array": ("sel(3); selg(9); f(b,1);", [4,1,2,0,0], "E0201",
                                      "cpu void f(Array<int> x, int k) { copy(x); show(out); if (k > 0) f(g,k-1); }"),
    "recursion with a selection": ("print(f(a,1));", [5], None, """
cpu int f(Array<int> x, int k) { if (k == 0) { return d(x,x); } sel(3); return f(b,k-1); }"""),
    "recursion changes a global": ("f(1);", [], "E0202", """
cpu void f(int k) { if (k == 0) { sel(3); return; } b = a; f(k-1); both(b,a,&out); show(out); }"""),
    "recursion with a borrow": ("f(&c,&b,1); show(b); show(c);", [2,7,2,4,0,0,0,0], None, """
cpu void f(Array<int>& x, Array<int>& y, int k) { if (k > 0) { f(&y,&x,k-1); return; } pick(a,&x,3); x[0] = 7; }"""),
    "continue before the step": (
        "sel(3); for (int i=0; i<3; i=i+1+0*d(b,a)) { if (i == 0) continue; b = a; } print(7);",
        [], "E0202"),
    "filter through two parameters": ("b = a; odds(b,&b); show(b); Array<int> x = {3,4,5}; odds(x,&x); show(x);",
                                      [2,1,3,2,3,5]),
    "a conditional store beside a selection": ("sel(4); step(2); print(b[0]); print(b[1]);", [1,2], None,
        "gpu void step(int n) { parallel for (int i : range(n)) if (i > 0) b[i] = b[i-1]+1; }"),
    "declared as long as another": ("print(f());", [], "E0202",
        "gpu int f() { Array<int> w(two.length()); w = map(a,inc); return sum(w); }"),
    "declared, then selected": ("print(f());", [], "E0202",
        "gpu int f() { Array<int> w(two.length()); w = filter(a,odd); return sum(w); }"),
    "declared with the room of a selection": ("sel(1); print(f());", [14], None,
        "gpu int f() { Array<int> w(b.length()); w = map(a,inc); return sum(w); }"),
    "declared as long as a parameter": ("print(f(a)); print(f(two)); Array<int> o = {1}; print(f(o));",
        [8,8], "E0202", """
gpu int f(Array<int> x) { Array<int> t(x.length()); Array<int> w(t.length()); w = map(two,inc); return sum(w); }"""),
}
PROGRAMS |= {name: (LAUNCHES + "".join(rest[1:]) + "cpu void main() { " + body + " }", expected, *rest[:1])
             for name, (body, expected, *rest) in RUNS.items()}

for new in ("right = filter(data, keep, 12);", "selected = filter(data, keep, 12); right = scan(selected);",
            "right = map(data, twice);"):
    PROGRAMS["independent, " + new] = ZIP.replace("right = scan(selected);", new), "E0202"
PROGRAMS["independent, across calls"] = SPLIT.replace("run(); nextStep();", "run(); choose(20); nextStep();"), "E0202"


class LengthTest(unittest.TestCase):
    @each(PROGRAMS)
    def test_values(self, name, source, expected, code=None):
        expected = ([], expected) if isinstance(expected, str) else (expected, code)

        def compare(values, code):
            # The compiler may report a missing capacity before anything runs.
            self.assertEqual(mismatch(expected, (values if expected[0] else [], code)), "")

        compare(*evaluate(source))
        for target in APPLICATIONS:
            for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    compare(*observe(source, target, options))
