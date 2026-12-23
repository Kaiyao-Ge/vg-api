"""Parallel rows, checked scatter and reads across iterations."""
from pathlib import Path
import re
import tempfile
import unittest

from compiler.frontend import LIB, parse
from .reference import evaluate


SOURCE = """
gpu void row(Array<int>& p, int h, int w) {
    parallel for (int y:range(h)) {
        for (int x=0; x<w; ++x) p[y*w+x]+=y+1;
    }
}
gpu void mul(Array<int> a, Array<int>& c, Array<int>& sums, int n) {
    parallel for (int i:range(n)) {
        for (int k=0; k<n; ++k)
            for (int j=0; j<n; ++j) {
                int at=i*n+j;
                c[at]+=a[i*n+k]*a[k*n+j];
            }
        for (int j=0; j<n; ++j) sums[i]+=c[i*n+j];
    }
}
gpu void scatter(Array<int> k, Array<int>& b) {
    parallel for (int i:range(k.length())) {
        for (int j=0; j<2; ++j) b[k[i]]+=1;
    }
}
gpu void mix(Array<int> k, Array<int>& b) {
    parallel for (int i:range(k.length())) {
        for (int j=0; j<2; ++j) b[k[i]]+=b[i];
    }
}
gpu void sparse(Array<int> keys, Array<int>& bins) {
    parallel for (int i:range(keys.length())) bins[keys[i]]+=i+1;
}
Array<int> ticks(2);
gpu void advance(Array<int>& dst, int limit) {
    parallel for (int i:range(2)) {
        if (i<limit) for (int j=0; j<2; ticks[0]+=1) ++j;
        for (int j=0; j<2; dst[i]+=j) ++j;
    }
}
cpu void main() {
    int mode=0;
    Array<int> p(12); p[5]=100;
    row(&p,mode==1 ? 4 : 3,4);
    print(p[3]); print(p[5]); print(p[11]);
    Array<int> a(4); Array<int> c(4); Array<int> sums(2);
    a[0]=1; a[1]=2; a[2]=3; a[3]=4; c[0]=5;
    mul(a,&c,&sums,2); print(sums[0]); print(sums[1]);
    Array<int> k(3); Array<int> b(3);
    k[0]=1; k[2]=mode==2 ? 1 : 2;
    b[0]=8; b[1]=18; b[2]=1;
    scatter(k,&b); mix(k,&b);
    print(b[0]); print(b[1]); print(b[2]);
    Array<int> bins(18);
    k[0]=5; k[1]=11; k[2]=mode==3 ? 11 : 17;
    sparse(k,&bins);
    print(bins[5]); print(bins[11]); print(bins[17]);
    advance(&b,mode==4 ? 2 : 1);
    print(ticks[0]); print(b[1]);
}
"""
EXPECTED = [1, 102, 3, 22, 37, 50, 40, 12, 1, 2, 3, 2, 43]


class IndexedUpdatesTest(unittest.TestCase):
    def test_plan(self):
        for target in ("cpu-ref", "vulkan", "cuda"):
            with self.subTest(target=target):
                row, mul, scatter, mix, sparse, advance = parse(SOURCE, target=target).plan
                self.assertEqual(list(advance.owners.values()), ["ticks"])
                for batch in (row, mul):
                    self.assertFalse(batch.versions or batch.owners)
                self.assertFalse(scatter.versions)
                self.assertTrue(scatter.owners)
                self.assertFalse(scatter.sparse_keys)
                self.assertTrue(mix.versions and mix.owners)
                # All three keys hash to the last slot, so probing must wrap.
                self.assertFalse(sparse.versions)
                self.assertEqual(list(sparse.sparse_keys.values()), ["keys"])
                # The bounds check precedes the claim. The actual read is inside.
                guard, = scatter.loops[0].body[0].body
                claim, = guard.body
                self.assertEqual((guard.args[0].op, claim.args[0].op), ("valid", "claim"))
                self.assertTrue(any(n.op == "load" and n.args[0].name == "b"
                                    for n in claim.body[0].walk()))

    def test_unproven_indices(self):
        for before, after in (("++x", "--x"), ("++x", "x=x+0"), ("x<w", "x<=w"),
                              ("p[y*w+x]+=y+1;", "{x=w; p[y*w+x]+=y+1;}"),
                              ("p[y*w+x]+=y+1;", "{p[y*w+x]+=1; p[y]+=1;}"),
                              ("x<w; ++x) p[y*w+x]+=y+1;", "x<w; ++x) p[y*h+x]+=1;"),
                              ("for (int x=0; x<w; ++x) p[y*w+x]+=y+1;",
                               "int d=w-y; for(int x=0;x<d;++x) p[y*d+x]+=1;")):
            with self.subTest(after=after):
                self.assertTrue(parse(SOURCE.replace(before, after)).plan[0].owners)
        scatter = parse(SOURCE.replace("b[k[i]]+=1", "b[b[i]]+=1")).plan[2]
        self.assertTrue(scatter.versions and scatter.owners)

    def test_execution(self):
        from .test_app import BACKENDS, build, run
        from .test_aot import NATIVE, NativeTest
        self.assertEqual(evaluate(SOURCE), (EXPECTED, None))
        errors = ("E0201", "E0203", "E0203", "E0203")
        for mode, error in enumerate(errors, 1):
            self.assertEqual(evaluate(SOURCE.replace("mode=0", f"mode={mode}"))[1], error)
        targets = BACKENDS + (() if getattr(NativeTest, "__unittest_skip__", False) else NATIVE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"indexed.vg"
            path.write_text(f'import "{(LIB/"system.vg").as_posix()}";\n' +
                            SOURCE.replace("mode=0", "mode=argumentCount()"))
            for target in targets:
                with self.subTest(target=target):
                    exe = build(Path(tmp), path, target)
                    result = run(exe, target)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([int(n) for n in result.stdout.splitlines()
                                      if re.fullmatch(r"-?\d+", n)], EXPECTED)
                    for mode, error in enumerate(errors, 1):
                        bad = run(exe, target, *(["arg"]*mode))
                        self.assertNotEqual(bad.returncode, 0)
                        self.assertIn(error, bad.stderr)
                        self.assertIn("indexed.vg:", bad.stderr)
                        if mode == 3:
                            self.assertIn("index 11", bad.stderr)
                            self.assertIn("iteration 1", bad.stderr)
                            self.assertIn("iteration 2", bad.stderr)
