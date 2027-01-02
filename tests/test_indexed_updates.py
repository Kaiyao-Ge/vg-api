"""Parallel rows, checked scatter and reads across iterations."""
from pathlib import Path
import re
import tempfile
import unittest

from .tools import LIB
from .cases import each
from .differential import check, observe
from .programs import parse, products
from .reference import evaluate
from .test_app import APPLICATIONS, build, run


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


# DECL and BODY can use eight keys 2 0 2 5 0 2 7 2, their values 1..8, and eight bins 100..107.
SCATTER = """
Array<int> keys(8);
Array<int> values(8);
Array<int> bins(8);
gpu int half(int x) { return x/2; }
gpu int zero(int x) { return 0; }
gpu int less(int x, int k) { return x-k; }
gpu bool above(int x, int k) { return x > k; }
gpu void add(Array<int> k, Array<int> v, Array<int>& b) { scatterAdd(k,v,&b); }
gpu void count(Array<int> k, int w, Array<int>& b) { scatterAdd(k,w,&b); }
DECL
gpu void run() { BODY }
cpu void main() {
    keys[0] = 2; keys[2] = 2; keys[3] = 5; keys[5] = 2; keys[6] = 7; keys[7] = 2;
    for (int i=0; i<8; ++i) { values[i] = i+1; bins[i] = 100+i; }
    CALL
    for (int i=0; i<bins.length(); ++i) print(bins[i]);
}
"""


def scatter(body, decl="", call="run();"):
    return SCATTER.replace("DECL", decl).replace("BODY", body or "bins = map(bins,half);").replace("CALL", call)


MERGED = [107, 101, 120, 103, 104, 109, 106, 114]
COUNTED = [102, 101, 106, 103, 104, 106, 106, 108]
KEPT = "Array<int> kept;"
SCATTERS = {
    "values": (scatter("scatterAdd(keys,values,&bins);"), MERGED),
    "count": (scatter("scatterAdd(keys,1,&bins);"), COUNTED),
    "negative": (scatter("scatterAdd(keys,-1,&bins);"), [98, 101, 98, 103, 104, 104, 106, 106]),
    "twice": (scatter("scatterAdd(keys,1,&bins); scatterAdd(keys,1,&bins);"), [104, 101, 110, 103, 104, 107, 106, 109]),
    "one bin": (scatter("scatterAdd(map(keys,zero),values,&bins);"), [136, 101, 102, 103, 104, 105, 106, 107]),
    "mapped": (scatter("scatterAdd(map(values,half),map(keys,less,1),&bins);"),
               [101, 101, 105, 110, 105, 105, 106, 107]),
    "parameters": (scatter("", call="add(keys,values,&bins);"), MERGED),
    "weight": (scatter("", call="int w = 3; count(keys,w,&bins);"), [106, 101, 114, 103, 104, 108, 106, 110]),
    "copy": (scatter("", call="Array<int> old = bins; count(keys,1,&bins); print(old[2]);"), [102, *COUNTED]),
    "bin weight": (scatter("scatterAdd(keys,bins[1],&bins);"), [302, 101, 506, 103, 104, 206, 106, 208]),
    "values are bins": (scatter("scatterAdd(keys,bins,&bins);"), [305, 101, 516, 103, 104, 208, 106, 213]),
    "values from bins": (scatter("scatterAdd(keys,map(bins,less,100),&bins);"),
                         [105, 101, 116, 103, 104, 108, 106, 113]),
    "keys are bins": (scatter("bins = map(keys,half); scatterAdd(bins,1,&bins);"), [3, 4, 2, 3, 0, 1, 3, 1]),
    "keys from bins": (scatter("scatterAdd(map(bins,less,100),values,&bins);"), [101 + 2*i for i in range(8)]),
    "keys are both": (scatter("bins = map(keys,half); scatterAdd(bins,bins,&bins);"), [1, 4, 3, 5, 0, 1, 3, 1]),
    "alias": (scatter("bins = map(keys,half);", call="run(); add(bins,bins,&bins);"), [1, 4, 3, 5, 0, 1, 3, 1]),
    "helper reads bins": (scatter("scatterAdd(keys,map(keys,old),&bins);", "gpu int old(int k) { return bins[k]; }"),
                          [300, 101, 510, 103, 104, 210, 106, 214]),
    "filtered": (scatter("kept = filter(keys,above,2); scatterAdd(kept,1,&bins);", KEPT),
                 [100, 101, 102, 103, 104, 106, 106, 108]),
    "filtered pair": (scatter("kept = filter(keys,above,2); other = map(kept,half); scatterAdd(kept,other,&bins);",
                              KEPT + " Array<int> other;"), [100, 101, 102, 103, 104, 107, 106, 110]),
    "empty": (scatter("kept = filter(keys,above,9); scatterAdd(kept,1,&bins);", KEPT), list(range(100, 108))),
    "filtered bins": (scatter("kept = filter(values,above,5); scatterAdd(map(values,zero),1,&kept);", KEPT,
                              "run(); print(kept.length()); print(kept[0]);"), [3, 14, *range(100, 108)]),
    "many": (scatter("many = map(many,zero); scatterAdd(many,1,&bins); scatterAdd(many,many,&bins);",
                     "Array<int> many(70001);"), [70101, *range(101, 108)]),
}
SHORT = "Array<int> few(7);"
SCATTER_FAULTS = {
    "low": (scatter("scatterAdd(map(keys,less,1),1,&bins);"), "E0201"),
    "high": (scatter("scatterAdd(map(keys,less,-1),values,&bins);"), "E0201"),
    "parameter": (scatter("", call="keys[4] = 8; add(keys,values,&bins);"), "E0201"),
    "filtered bins": (scatter("kept = filter(values,above,5); scatterAdd(keys,1,&kept);", KEPT), "E0201"),
    "few values": (scatter("scatterAdd(keys,few,&bins);", SHORT), "E0202"),
    "few keys": (scatter("scatterAdd(few,values,&bins);", SHORT), "E0202"),
    "few mapped": (scatter("scatterAdd(map(few,half),map(values,half),&bins);", SHORT), "E0202"),
    "few parameters": (scatter("", SHORT, "add(keys,few,&bins);"), "E0202"),
    "few arguments": (scatter("", SHORT, "add(few,values,&bins);"), "E0202"),
    "filtered few": (scatter("kept = filter(keys,above,2); scatterAdd(kept,values,&bins);", KEPT), "E0202"),
    "not borrowed": (scatter("scatterAdd(keys,1,bins);"), "E0103"),
    "plain update": (scatter("parallel for (int i : range(8)) bins[keys[i]] += 1;"), "E0203"),
}


class ScatterAddTest(unittest.TestCase):
    def test_array_rank_and_cpu_conversions(self):
        for args, message in [
            ("image,1,&bins", "keys.*one-dimensional"),
            ("bins,image,&bins", "values.*one-dimensional"),
            ("bins,1,&image", "bins.*one-dimensional"),
            ("flatten(image),1,&bins", "flatten requires the CPU"),
            ("reshape(bins,2,2),1,&bins", "reshape requires the CPU"),
        ]:
            source = f"""gpu void count(Array<int,2>& image, Array<int>& bins) {{
    scatterAdd({args});
}}
cpu void main() {{ Array<int,2> image(2,3); Array<int> bins(4); count(&image, &bins); }}"""
            with self.subTest(args), self.assertRaisesRegex(ValueError, "E0101.*" + message):
                parse(source)

    def compare(self, name, source):
        for target in APPLICATIONS:
            for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    check("scatter " + name, source, target, options)

    @each(SCATTERS)
    def test_values(self, name, source, expected):
        self.assertEqual(evaluate(source), (expected, None))
        self.compare(name, source)

    @each(SCATTER_FAULTS)
    def test_faults(self, name, source, code):
        self.assertEqual(evaluate(source), ([], code))
        self.compare(name, source)

    def test_position(self):
        source = scatter("scatterAdd(map(keys,less,1),1,&bins);").replace("gpu void run() { ", "gpu void run() {\n")
        line = source.split("scatterAdd(map(")[0].count("\n") + 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"case.vg"
            path.write_text(source)
            for target in APPLICATIONS:
                with self.subTest(target):
                    result = run(build(Path(folder), path, target), target)
                    self.assertIn("E0201", result.stderr)
                    self.assertIn(f"case.vg:{line}:1 in run()", result.stderr)
                    self.assertRegex(result.stderr, "iteration [14]")

    def test_merged_bins_stay_on_the_device(self):
        # The placement precedes the optional return destination and length-packet flag.
        uses = re.findall(r'call i8\* %"vg_alloc".*i32 (\d), i8\* [^,]+, i32 [01]\)', products(SCATTERS["count"][0]).host)
        self.assertEqual(uses[:3], ["2", "0", "1"])  # Keys: both. Values: CPU. Bins: GPU.

    def test_invalid(self):
        for body in ("scatterAdd(keys,1.5,&bins);", "scatterAdd(1,keys,&bins);", "scatterAdd(keys,values);",
                     "scatterAdd(filter(keys,above,2),1,&bins);", "scatterAdd(keys,map(keys,values,less),&bins);",
                     "scatterAdd(keys,scan(keys),&bins);"):
            with self.subTest(body), self.assertRaisesRegex(ValueError, "E0101.*scatterAdd expects"):
                parse(scatter(body))


class IndexedUpdatesTest(unittest.TestCase):
    def test_input_of_unknown_length(self):
        source = """gpu void twice(auto keys, auto& b) { USES }
gpu void add(Array<int>& b) { twice(b,&b); }
cpu void main() { int n = 4; Array<int> b(n); for (int i=0; i<n; ++i) b[i] = 3-i; add(&b); for (int i=0; i<n; ++i) print(b[i]); }"""
        once = "scatterAdd(keys,keys,&b);"  # Reads the values from before the launch. A second call needs a copy.
        for target in APPLICATIONS:
            for uses, expected in ((once, [3, 3, 3, 3]), (once*2, [3, 4, 5, 6])):
                with self.subTest(target=target, uses=uses):
                    self.assertEqual(observe(source.replace("USES", uses), target, {}), (expected, None))

    def test_plan(self):
        for target in ("native", "vulkan"):
            with self.subTest(target=target):
                row, mul, scatter, mix, sparse, advance, *_ = parse(SOURCE, target=target).plan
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
        self.assertEqual(evaluate(SOURCE), (EXPECTED, None))
        errors = ("E0201", "E0203", "E0203", "E0203")
        for mode, error in enumerate(errors, 1):
            self.assertEqual(evaluate(SOURCE.replace("mode=0", f"mode={mode}"))[1], error)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"indexed.vg"
            path.write_text(f'import "{(LIB/"system.vg").as_posix()}";\n' +
                            SOURCE.replace("mode=0", "mode=argumentCount()"))
            for target in APPLICATIONS:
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
