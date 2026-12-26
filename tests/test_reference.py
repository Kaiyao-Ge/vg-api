"""Check the reference interpreter against known results. No target is used as a reference."""
from pathlib import Path
import unittest

from .reference import evaluate
from .test_access import STEP
from .test_domains import SUM, ZIP
from .test_values import ORDER

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/compute"
EXPLICIT = (ZIP.replace("selected;", "selected(130);").replace("right;", "right(130);")
            .replace("choose(65);", "print(selected.length()); print(right.length()); choose(65);"))
INFERRED = """Array<int> x(4);
Array<int> y;
gpu int id(int i) { return i; }
gpu void run() { y=map(x,id); }
cpu void main() { print(y.length()); print(y[0]); run(); }"""
CAPACITY = """cpu void main() {
    int n=0;
    print(42);
    Array<int> a(n);
    print(91);
}"""


class ReferenceTest(unittest.TestCase):
    def test_examples(self):
        for name, values in [("arrays", [84]), ("chain", [129, 66]), ("graph", [32]),
                             ("scan", [1, 2080, 2145, 8515]), ("reduce", [12299, 3, 8202])]:
            with self.subTest(program=name):
                program = (EXAMPLES / f"{name}.vg").read_text(encoding="utf8")
                self.assertEqual(evaluate(program), (values, None))

    def test_boundaries_and_snapshots(self):
        self.assertEqual(evaluate(ZIP), ([65, 2147, 3, 8, 0], None))
        self.assertEqual(evaluate(SUM), ([n*(n+1)//2 for n in [130,0,1,63,64,65,129,130,129]], None))
        self.assertEqual(evaluate(ORDER.replace("CALL", "show(total, change());")), ([307], None))

    def test_initial_length_is_the_declared_or_inferred_one(self):
        self.assertEqual(evaluate(EXPLICIT), ([130, 130, 65, 2147, 3, 8, 0], None))
        self.assertEqual(evaluate(INFERRED), ([4, 0], None))
        self.assertEqual(evaluate(CAPACITY), ([42], "E0202"))

    def test_observations(self):
        src = STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];").replace("step(data", "print(42); step(data")
        self.assertEqual(evaluate(src), ([42], "E0201"))
        self.assertEqual(evaluate("cpu void main() { Array<int> a(1); print(a[-1]); }"), ([], "E0201"))
        self.assertEqual(evaluate("cpu void main() { print(-7/2); print(7/-2); }"), ([-3,-3], None))
        self.assertEqual(evaluate("cpu void main() { while (nextFrame()) { print(7); } }", frames=3),
                         ([7,7,7], None))

    def test_an_assignment_evaluates_its_target_once(self):
        source = """struct Inner { vec2 v; int k; };
struct Outer { Inner a; int n; };
Array<Outer> p(2);
int n = 0;
cpu int f() { ++n; return n-1; }
cpu float change() { p[0] = Outer{Inner{vec2(8,12),3},4}; return 5; }
cpu float shrink() { Array<Outer> q(1); p = q; return 2; }
cpu void main() {
    p[0] = Outer{Inner{vec2(2,4),6},7};
    BODY
    print(n); print(p[0].a.v.x); print(p[0].a.v.y); print(p[0].a.k); print(p[0].n);
}"""
        for body, expected, code in (("p[f()].a.v.y = 9;", [1, 2, 9, 6, 7], None),
                                     ("p[f()].a.v.yx.x = 9;", [1, 2, 9, 6, 7], None),
                                     ("p[f()].a.v.yx = vec2(1,3);", [1, 3, 1, 6, 7], None),
                                     ("p[f()].a.k += 5;", [1, 2, 4, 11, 7], None),
                                     ("p[f()].a = Inner{vec2(1),1};", [1, 1, 1, 1, 7], None),
                                     # The old value is read before the right side runs, the other fields after it.
                                     ("p[f()].a.v.yx.x += change();", [1, 8, 9, 3, 4], None),
                                     ("p[f()+1].a.v.yx.x += shrink();", [], "E0201")):
            with self.subTest(body):
                self.assertEqual(evaluate(source.replace("BODY", body)), (expected, code))

    def test_capacity_follows_an_assigned_array(self):
        source = """Array<int> a = {1,2,3};
Array<int> b(3);
gpu bool good(int x) { return x > 2; }
gpu void run() { b = filter(a,good); }
cpu void main() {
    Array<int> c(SIZE);
    b = c;
    Array<int> d = b;
    print(d.length());
    run();
    print(b.length());
    b = d;
    print(b.length());
    run();
}"""
        self.assertEqual(evaluate(source.replace("SIZE", "3")), ([3, 1, 3], None))
        self.assertEqual(evaluate(source.replace("SIZE", "1")), ([1], "E0202"))

    def test_parallel_snapshot(self):
        src = STEP.replace("step(data, &other)", "step(data, &data)").replace("other[0]", "data[3]")
        self.assertEqual(evaluate(src.replace("BODY", "dst[i] = src[i]+1;")), ([92], None))
        self.assertEqual(evaluate(src.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;")), ([0], None))

    def test_outside_domain(self):
        for expression in ["2147483647+1", "1/0"]:
            with self.assertRaises(ArithmeticError):
                evaluate("cpu void main() { print(" + expression + "); }")
