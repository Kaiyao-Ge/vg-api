"""Known answers for the small source interpreter. No target is the oracle."""
from pathlib import Path
import unittest

from .reference import evaluate
from .test_access import STEP
from .test_domains import SUM, ZIP
from .test_values import ORDER

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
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

    def test_initial_length_follows_the_defining_stream(self):
        self.assertEqual(evaluate(EXPLICIT), ([0, 0, 65, 2147, 3, 8, 0], None))
        self.assertEqual(evaluate(INFERRED), ([4, 0], None))
        self.assertEqual(evaluate(CAPACITY), ([42], "E0202"))

    def test_observations(self):
        src = STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];").replace("step(data", "print(42); step(data")
        self.assertEqual(evaluate(src), ([42], "E0201"))
        self.assertEqual(evaluate("cpu void main() { Array<int> a(1); print(a[-1]); }"), ([], "E0201"))
        self.assertEqual(evaluate("cpu void main() { print(-7/2); print(7/-2); }"), ([-3,-3], None))
        self.assertEqual(evaluate("cpu void main() { while (nextFrame()) { print(7); } }", frames=3),
                         ([7,7,7], None))

    def test_parallel_snapshot(self):
        src = STEP.replace("step(data, &other)", "step(data, &data)").replace("other[0]", "data[3]")
        self.assertEqual(evaluate(src.replace("BODY", "dst[i] = src[i]+1;")), ([92], None))
        self.assertEqual(evaluate(src.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;")), ([0], None))

    def test_outside_domain(self):
        for expression in ["2147483647+1", "1/0"]:
            with self.assertRaises(ArithmeticError):
                evaluate("cpu void main() { print(" + expression + "); }")
