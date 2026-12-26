"""Read-only record loops keep source order across chunks and tails."""
import unittest

from .gpu import GpuTest
from .programs import products
from .reference import evaluate
from .shaders import names


SOURCE = """
struct Pair { int x; int y; };
Array<int> result(1);
gpu void fold(Array<Pair> pairs) {
    parallel for (int i : range(result.length())) {
        int acc = 0;
        for (int j = 0; j < pairs.length(); ++j) {
            int vgChunk = pairs[j].x + j;
            int vgK = pairs[j].y;
            acc = acc * 2 + vgChunk - vgK;
        }
        result[i] = acc;
    }
}
cpu void main() {
    CALLS
}
"""


class RecordPrefetchTest(unittest.TestCase):
    def test_fallback(self):
        source = SOURCE.replace("CALLS", "Array<Pair> a(9); fold(a);")
        for old, new in [
            ("j = 0", "j = 1"),
            ("++j", "j += 2"),
            ("pairs.length()", "9"),
            ("pairs[j].y", "pairs[j+1].y + pairs[j].y"),
            ("pairs[j].y", "j"),
            ("int y;", "int y; int a; int b; int c; int d; int e; int f; int g;"),
            ("acc = acc", "if (j > 0) acc = acc"),
        ]:
            with self.subTest(new=new):
                shader = products(source.replace(old, new)).shaders["0.comp"]
                self.assertNotIn("vgChunk", names(shader))


class RecordPrefetchGpuTest(GpuTest):
    def test_index_and_tail(self):
        calls = """
    Array<Pair> aN(N);
    for (int j = 0; j < N; ++j) aN[j] = Pair{j + 1, 3 * j};
    fold(aN);
    print(result[0]);
"""
        source = SOURCE.replace("CALLS", "".join(calls.replace("N", str(n)) for n in (1, 7, 8, 9, 17)))
        self.assertIn("vgChunk", names(products(source).shaders["0.comp"]))
        expected, error = evaluate(source)
        self.assertIsNone(error)
        self.assertEqual(list(map(int, self.compute(source))), expected)
