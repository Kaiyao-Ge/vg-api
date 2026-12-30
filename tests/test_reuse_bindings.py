"""Repeated calls through array parameters keep independent versions of their results."""
import os
from unittest.mock import patch

from .differential import observe
from .gpu import APPLICATIONS, GpuTest
from .programs import parse


STEP = """Array<int> x = {2,3,4}; Array<int> y(3);
gpu void step(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(dst.length())) dst[i] = src[i]+1;
}
"""


class ReuseBindingsTest(GpuTest):
    def compare(self, source, values, error=None):
        for target in APPLICATIONS:
            for mode in ("auto", "off"):
                with self.subTest(target=target, mode=mode), patch.dict(os.environ, VG_REUSE=mode):
                    self.assertEqual(observe(source, target, {}), (values, error))

    def test_forward_and_snapshot(self):
        source = STEP + """Array<int> z(3);
cpu void apply(Array<int> a, Array<int>& b) { step(a,&b); print(b[0]); }
cpu void pair(Array<int> a, Array<int>& b, Array<int>& c) { apply(a,&b); apply(b,&c); }
cpu void main() {
    pair(x,&y,&z); Array<int> old = y;
    pair(x,&y,&z); x[0] = 10; pair(x,&y,&z); print(old[0]);
}"""
        plan = parse(source)
        self.assertEqual(len(plan.reuse), 2)
        self.assertEqual({next(iter(r.inputs)): r.outputs for r in plan.reuse.values()}, {"x": {"y"}, "y": {"z"}})
        with patch.dict(os.environ, VG_REUSE="off"):
            self.assertFalse(parse(source).reuse)
        self.assertFalse(parse(source, reference=True).reuse)
        self.compare(source, [3, 4, 3, 4, 11, 12, 3])
        if "vulkan" in APPLICATIONS:
            self.compute(source, dispatches=4)

    def test_independent_prefixes(self):
        source = """Array<int> x = {1,-2,3}; Array<int> y = {-3,4,5};
Array<int> a(3); Array<int> b(3); Array<int> left; Array<int> right;
gpu int load(Array<int> data, int i) { if (i<0) return 0; return data[i]; }
gpu bool positive(int v) { return v>0; }
gpu void extract(Array<int> src, Array<int>& slots, Array<int>& ids) {
    parallel for (int i : range(slots.length())) slots[i] = load(src,i);
    ids = filter(slots,positive);
}
gpu void edit(int k) { parallel for (int j : range(1)) if (k>=0) x[k] = -9; }
cpu void main() {
    extract(x,&a,&left); extract(y,&b,&right); Array<int> old = left;
    edit(0); extract(x,&a,&left); extract(y,&b,&right);
    print(left.length()); print(left[0]); print(right.length()); print(right[0]); print(old[0]);
}"""
        plan = parse(source)
        self.assertEqual(len(plan.reuse), 2)
        self.assertEqual(sum(name == "ranks" for name in plan.names.values()), 1)
        for result in plan.reuse.values():
            first = result.inputs == {"x"}
            self.assertEqual(result.outputs, {"a", "left"} if first else {"b", "right"})
            self.assertEqual(result.writers, {"edit": 2} if first else {})
        self.compare(source, [1, 3, 2, 4, 1])

    def test_alternate_writer(self):
        source = STEP + """gpu void overwrite() { parallel for (int i : range(1)) y[i] = 99; }
cpu void main() {
    step(x,&y); print(y[0]); overwrite(); print(y[0]); step(x,&y); print(y[0]);
}"""
        self.assertEqual(parse(source).reuse["step"].writers, {"overwrite": 0})
        self.compare(source, [3, 99, 3])

    def test_unstable_or_aliased(self):
        for action, expected in [
            ("x = y;", [3, 4]),
            ("touch(&x);", [3, 10]),
            ("step(x,&x);", [3, 4]),
        ]:
            source = STEP + """cpu void touch(Array<int>& v) { v[0] = 9; }
cpu void main() { step(x,&y); print(y[0]); """ + action + " step(x,&y); print(y[0]); }"
            with self.subTest(action=action):
                self.assertFalse(parse(source).reuse)
                self.compare(source, expected)

    def test_wrapper_captures_input(self):
        for action in ("v[0] = 20;", "v = other;"):
            source = STEP + """Array<int> other = {20,21,22};
cpu void edit(Array<int>& v) { """ + action + """ }
cpu void inner(Array<int> snap, Array<int>& dst) { edit(&x); step(snap,&dst); }
cpu void apply(Array<int> snap, Array<int>& dst) { inner(snap,&dst); }
cpu void main() { apply(x,&y); print(y[0]); apply(x,&y); print(y[0]); }"""
            with self.subTest(action=action):
                self.assertFalse(parse(source).reuse)
                self.compare(source, [3, 21])

    def test_side_effect_and_recursion(self):
        source = STEP + """cpu Array<int> next() { print(7); return x; }
cpu void apply(Array<int> a, Array<int>& b) {
    if (a[0]<0) apply(a,&b);
    step(a,&b);
}
cpu void main() { apply(next(),&y); print(y[0]); apply(next(),&y); print(y[1]); }"""
        self.assertFalse(parse(source).reuse)
        self.compare(source, [7, 3, 7, 4])

    def test_unreachable_conflict(self):
        source = STEP.replace("dst[i] = src[i]+1;", "{ dst[0] = 9; dst[i] = src[i]+1; }") + """
cpu void main() {
    if (x[0]<0) { step(x,&y); print(y[0]); step(x,&y); }
    print(7);
}"""
        self.assertFalse(parse(source).reuse)
        self.compare(source, [7])

    def test_short_input(self):
        source = STEP.replace("y(3)", "y(4)") + """cpu void main() {
    print(7); step(x,&y); print(y[0]); step(x,&y); print(9);
}"""
        self.assertFalse(parse(source).reuse)
        self.compare(source, [7], "E0202")
