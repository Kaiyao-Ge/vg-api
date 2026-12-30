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
        self.assertEqual({r.function for r in plan.reuse.values()}, {"step"})
        self.assertEqual([q.name for q in plan.functions["step"].params], ["src", "dst"])
        self.assertEqual([batch.function for batch in plan.plan], ["step"])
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
        self.assertEqual({r.function for r in plan.reuse.values()}, {"extract"})
        self.assertEqual(len(plan.functions["extract"].params), 3)
        self.assertEqual(sum(name == "ranks" for name in plan.names.values()), 1)
        for result in plan.reuse.values():
            first = result.inputs == {"x"}
            self.assertEqual(result.outputs, {"a", "left"} if first else {"b", "right"})
            self.assertEqual(result.writers, {"edit": 2} if first else {})
        self.compare(source, [1, 3, 2, 4, 1])

    def test_shared_entry_and_distinct_commands(self):
        source = STEP + """Array<int> v = {8,9,10}; Array<int> w(3);
Array<int> p = {5,6,7}; Array<int> q(3);
gpu void editX() { parallel for (int i : range(1)) x[0] = 20; }
gpu void editV() { parallel for (int i : range(1)) v[1] = 40; }
cpu void apply(Array<int> x, Array<int>& y) { step(x,&y); }
cpu void main() {
    apply(p,&q); apply(x,&y); step(v,&w);
    editX(); editV(); apply(v,&w); step(p,&q); step(x,&y);
    print(y[0]); print(y[1]); print(w[0]); print(w[1]); print(q[0]);
}"""
        with patch.dict(os.environ, VG_REUSE="region"):
            plan = parse(source, fuse=False)
            self.assertEqual([b.function for b in plan.plan].count("step"), 1)
            by_source = {r.actual["src"]: r for r in plan.reuse.values()}
            self.assertEqual(set(by_source), {"x", "v", "p"})
            self.assertNotEqual(by_source["x"].packets, by_source["v"].packets)
            self.assertFalse(by_source["p"].packets)
            if "vulkan" in APPLICATIONS:
                self.assertEqual(self.compute(source, dispatches=7, indirect=2, fuse=False),
                                 ["21", "4", "9", "41", "6"])
        self.compare(source, [21, 4, 9, 41, 6])

    def test_mixed_extents_preserve_runtime_error(self):
        source = STEP + """Array<int> a = {7,8}; Array<int> b(3);
cpu void main() {
    step(x,&y); print(y[1]); step(x,&y); print(y[2]);
    step(a,&b); print(42);
}"""
        self.compare(source, [4, 5], "E0202")

    def test_shared_checked_and_unchecked_paths(self):
        source = STEP.replace("src[i]+1", "i==0 ? src[i] : src[i-1]") + """
Array<int> p = {1,2,3,4}; Array<int> q(6);
cpu void main() { step(x,&y); print(y[2]); step(p,&q); print(q[5]); }
"""
        for mode in ("off", "auto"):
            with self.subTest(mode=mode), patch.dict(os.environ, VG_REUSE=mode):
                plan = parse(source, fuse=False)
                generic, fast = plan.plan
                self.assertEqual(generic.fast, 1)
                self.assertTrue(fast.tests)
                self.assertFalse(any(n.op == "valid" for n in fast.loops[0].walk()))
        self.compare(source, [3], "E0201")

    def test_writer_with_borrowed_output(self):
        source = STEP + """gpu void edit(int flag, Array<int>& out) {
    parallel for (int i : range(1)) {
        if (flag!=0) x[0] = 20;
        out[0] = 92;
    }
}
cpu void forward(Array<int>& dst) { edit(0,&dst); }
cpu void main() { step(x,&y); print(y[0]); forward(&y); print(y[0]); step(x,&y); print(y[0]); }
"""
        self.assertEqual(parse(source).reuse["step"].writers, {"edit": 0})
        self.compare(source, [3, 92, 3])

    def test_one_plan_for_many_objects(self):
        for n in (1, 2, 3, 8, 32, 128):
            declarations = "".join(f"Array<int> v{i}(3);\n" for i in range(n))
            calls = "".join(f"step(x,&v{i}); print(v{i}[0]);\n" for i in range(n))
            source = STEP + declarations + "cpu void main() {" + calls + calls + "}"
            for mode in ("off", "auto"):
                with self.subTest(n=n, mode=mode), patch.dict(os.environ, VG_REUSE=mode):
                    plan = parse(source, fuse=False)
                    self.assertEqual([b.function for b in plan.plan], ["step"])
                    self.assertEqual(len(plan.functions["step"].params), 2)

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
