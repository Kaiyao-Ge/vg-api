"""Indirect commands can outlive several calls. Each result consumes its own direct input."""
import os
from unittest.mock import patch

from .differential import observe
from .gpu import APPLICATIONS, GpuTest
from .programs import parse


STEPS = ("gradient1", "square1", "gradient2", "square2")
CHAIN = """
Array<int> x(11); Array<int> a(11); Array<int> b(11); Array<int> c(11); Array<int> y(11);
gpu void edit(int k, int v) { parallel for (int i : range(1)) if (k>=0) x[k]=v; }
gpu void gradient1() { parallel for (int i : range(11)) a[i]=i==0 ? 0 : x[i]-x[i-1]; }
gpu void square1() { parallel for (int i : range(11)) b[i]=a[i]*a[i]; }
gpu void gradient2() { parallel for (int i : range(11)) c[i]=i==0 ? 0 : b[i]-b[i-1]; }
gpu void square2() { parallel for (int i : range(11)) y[i]=c[i]*c[i]; }
cpu void energy1() { gradient1(); square1(); }
cpu void energy2() { gradient2(); square2(); }
cpu void process() { energy1(); energy2(); }
cpu void show() { for (int i=0; i<11; ++i) print(y[i]); }
"""

WRAPPERS = """
gpu void gradient(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(dst.length())) dst[i]=i==0 ? 0 : src[i]-src[i-1];
}
gpu void square(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) dst[i]=src[i]*src[i];
}
cpu void energy(Array<int> input, Array<int>& temp, Array<int>& out) {
    gradient(input,&temp); print(temp[3]); square(temp,&out);
}
cpu void process(Array<int> src, Array<int>& p, Array<int>& q, Array<int>& r, Array<int>& dst) {
    energy(src,&p,&q); print(q[3]); energy(q,&r,&dst);
}
"""


@patch.dict(os.environ, VG_REUSE="region")
class RegionChainTest(GpuTest):
    def check(self, source, expected, indirect=None):
        if "native" in APPLICATIONS:
            self.assertEqual(observe(source, "native", {"fuse": False}), (expected, None))
        if "vulkan" in APPLICATIONS:
            values, stats = self.run_program(source, storage="mapped", fuse=False)
            self.assertEqual(values, expected)
            self.assertEqual(stats["control_downloads"], 0)
            if indirect is not None:
                self.assertEqual(stats["indirect"], indirect)

    def test_four_launches(self):
        calls = ["process();"]
        x, expected = [0]*11, []
        for k, v in [(4, 3), (-1, 0), (0, 1), (10, 2), (9, 4)]:
            calls.append(f"edit({k},{v}); process(); process(); show();")
            if k >= 0:
                x[k] = v
            y = x
            for _ in range(2):
                y = [0] + [(q-p)**2 for p, q in zip(y, y[1:])]
            expected.extend(y)
        source = CHAIN + "cpu void main() {" + "".join(calls) + "}"
        plan = parse(source, fuse=False)
        results = [plan.reuse[name] for name in STEPS]
        self.assertEqual([(r.before, r.after) for r in results], [(0,1), (0,1), (0,2), (0,2)])
        self.assertEqual([r.publisher for r in results], ["", "edit", "edit", "edit"])
        for parent, child in zip(("edit", *STEPS), results):
            self.assertEqual(child.writers, {parent: 2})
        a, b, c, y = [r.packets[0] for r in results]
        self.assertEqual(a, b)
        self.assertEqual(c, y)
        self.assertNotEqual(a, c)
        writer, = plan.functions["edit"].body
        self.assertCountEqual([n.args[0] for n in writer.walk() if n.op == "publish"], [a, c])
        for mode in ("region", "whole", "off"):
            with self.subTest(mode=mode), patch.dict(os.environ, VG_REUSE=mode):
                self.check(source, expected, 0 if mode == "off" else 20)

    def test_skipped_stages_and_lagging_branch(self):
        source = CHAIN + """
Array<int> z(11);
gpu void side() { parallel for (int i : range(11)) z[i]=i==10 ? 0 : c[i+1]; }
cpu void main() {
    process(); side();
    edit(3,2); gradient1(); energy2(); side(); print(y[5]);
    square1(); gradient2(); square2(); print(y[5]);
    edit(-1,0); side(); print(z[2]); process();
    edit(4,3); energy1(); edit(7,4); energy2(); print(y[6]); print(y[9]);
    process(); print(y[9]); side(); print(z[6]);
    edit(1,5); edit(-1,0); process(); print(y[1]);
    c[2]=12; square2(); print(y[2]); process(); print(y[2]);
}"""
        side = parse(source, fuse=False).reuse["side"]
        self.assertEqual((side.before, side.after), (1, 2))
        self.check(source, [0, 16, 4, 81, 0, 256, 16, 625, 144, 0])

    def test_parameterized_wrappers(self):
        source = """
Array<int> x(11); Array<int> a(11); Array<int> b(11); Array<int> c(11); Array<int> y(11);
gpu void edit(int k, int v) { parallel for (int i : range(1)) { if (k<0) continue; x[k]=v; } }
""" + WRAPPERS + """
cpu void main() {
    process(x,&a,&b,&c,&y); print(y[5]);
    edit(3,2); process(x,&a,&b,&c,&y); print(y[5]);
    edit(-1,1); process(x,&a,&b,&c,&y); print(y[5]);
}
"""
        plan = parse(source, fuse=False)
        ranges = {out: (r.before, r.after) for r in plan.reuse.values() for out in r.outputs}
        self.assertEqual(ranges, {"a": (0,1), "b": (0,1), "c": (0,2), "y": (0,2)})
        self.check(source, [0,0,0,0, 2,4,4,16, 2,4,4,16], 8)

    def test_local_arrays_including_empty(self):
        source = WRAPPERS.replace("[3]", ".length()") + """
gpu bool keep(int value, int n) { return value<n; }
gpu Array<int> prefix(Array<int> v, int n) { return filter(v,keep,n); }
cpu void run(int n) {
    Array<int> values={0,1,2}; Array<int> q=prefix(values,n);
    Array<int> a=q; Array<int> b=q; Array<int> c=q; Array<int> y=q;
    process(q,&a,&b,&c,&y); print(y.length());
}
cpu void main() { run(0); run(3); }
"""
        self.assertFalse(parse(source, fuse=False).reuse)
        for target in APPLICATIONS:
            self.assertEqual(observe(source, target, {"fuse": False}), ([0,0,0,0, 3,3,3,3], None))

    def test_union_through_two_outputs(self):
        source = """
Array<int> x(11); Array<int> a(11); Array<int> b(11); Array<int> c(11); Array<int> y(11);
gpu void edit(int k) { parallel for (int i : range(1)) x[k]=3; }
gpu void pair() { parallel for (int i : range(11)) { a[i]=x[i]; b[i]=2*x[i]; } }
gpu void both() { parallel for (int i : range(11)) c[i]=(i>1 ? a[i-2] : 0)+(i<10 ? b[i+1] : 0); }
gpu void copyAll() { parallel for (int i : range(11)) y[i]=c[i]; }
cpu void process() { pair(); both(); copyAll(); }
cpu void main() { process(); edit(5); process(); print(y[7]); print(y[4]); }
"""
        for index, bounds in [("i-2", (1,2)), ("(i+2147483647)-2147483647-2", (-1,-1))]:
            # A wrapping intermediate must not become an ordinary bounded offset.
            program = source.replace("a[i-2]", f"a[{index}]")
            plan = parse(program, fuse=False)
            for name in ("both", "copyAll"):
                result = plan.reuse[name]
                self.assertEqual((result.before, result.after), bounds)
            self.check(program, [3,6], 3)

    def test_unknown_relation_stays_full_downstream(self):
        source = CHAIN.replace("i==0 ? 0 : b[i]-b[i-1]", "b[10-i]") + """
cpu void main() {
    process(); edit(2,3); process(); print(y[8]); edit(-1,0); process(); print(y[7]);
}"""
        plan = parse(source, fuse=False)
        packet, = plan.reuse["gradient2"].packets
        self.assertEqual(plan.arrays[packet.name][1], 4)
        self.assertEqual(plan.reuse["square2"].packets, (packet,))
        self.check(source, [81,81], 8)

    def test_publisher_also_writes_a_saved_output(self):
        source = CHAIN.replace("if (k>=0) x[k]=v;", "{ if (k>=0) x[k]=v; c[7]=99; }") + """
cpu void main() {
    process(); edit(-1,0); square2(); print(y[7]); process(); print(y[7]);
    edit(3,4); process(); print(y[5]); print(y[7]);
}"""
        plan = parse(source, fuse=False)
        self.assertEqual(plan.reuse["gradient2"].writers["edit"], 0)
        self.assertFalse(plan.reuse["gradient2"].packets)
        self.check(source, [9801,0,256,0])

    def test_distinct_windows_exhaust_budget(self):
        source = "Array<int> x0(21); gpu void edit() { parallel for (int i : range(1)) x0[3]=7; }"
        calls = ""
        for k in range(1, 11):
            source += f"""
Array<int> x{k}(21);
gpu void step{k}() {{ parallel for (int i : range(21)) x{k}[i]=i==0 ? 0 : x{k-1}[i-1]; }}
"""
            calls += f"step{k}();"
        source += "cpu void main() {" + calls + "edit();" + calls + "print(x10[13]);}"
        plan = parse(source, fuse=False)
        self.assertEqual(plan.reuse["step8"].after, 8)
        self.assertFalse(plan.reuse["step9"].packets)
        self.assertFalse(plan.reuse["step10"].packets)
        self.check(source, [7], 8)
