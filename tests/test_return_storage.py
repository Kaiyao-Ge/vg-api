"""A GPU result may use the destination's storage only when the old value is no longer needed."""
import unittest

from .cases import each
from .differential import observe
from .gpu import APPLICATIONS, STORAGE, GpuTest
from .reference import evaluate


SIZE = 1 << 18  # One MiB of int elements.


def repeated(rounds, capacity=None):
    """The control writes the global directly. The return version starts with the given capacity."""
    direct = capacity is None
    return f"""
Array<int> out({SIZE if direct else capacity});
gpu bool keep(int x, int k) {{ return x % 3 == k; }}
gpu {'void' if direct else 'Array<int>'} pick(int k) {{
    Array<int> data({SIZE});
    parallel for (int i : range(data.length())) data[i] = i;
    {'out =' if direct else 'return'} filter(data,keep,k);
}}
cpu void main() {{
    for (int j=0; j<{rounds}; ++j) {'' if direct else 'out = '}pick(j%4);
    print(out.length());
    if (out.length()>0) print(out[0]);
}}"""


SNAPSHOT = """
Array<int> values = {8,1,9,2,7,3};
Array<int> out(6);
Array<int> seen(6);
gpu bool above(int x, int k) { return x > k; }
gpu Array<int> pick(Array<int> x, int k) { return filter(x,above,k); }
gpu int inc(int x) { return x+1; }
gpu void consume() { seen = map(out,inc); }
cpu void show(Array<int> a) {
    print(a.length());
    for (int i=0; i<a.length(); ++i) print(a[i]);
}
cpu void main() {
    out = pick(values,1);
    Array<int> saved = out;
    out = pick(values,7); show(out); show(saved);
    out = pick(out,8); show(out);
    out = pick(values,0); consume();
    out = pick(values,10); show(out); show(seen);
    print(out[0]);
}
"""

CAPTURE = """
Array<int> order = {0,1,2,3};
Array<int> out = {5,0,9,0};
gpu int readOld(int i) { return i < out.length() ? out[i] : 0; }
gpu bool selected(int i) { return readOld(i)>0; }
gpu Array<int> pick() { return filter(order,selected); }
cpu void main() {
    for (int j=0; j<2; ++j) out = pick();
    print(out.length()); print(out[0]);
}
"""

CAPACITY = """
Array<int> out(6);
Array<int> few = {5,6};
Array<int> many = {1,2,3,4,5,6};
gpu bool keep(int x) { return x>0; }
gpu Array<int> pick(Array<int> a) { return filter(a,keep); }
gpu void refill(Array<int>& a) { a = filter(many,keep); }
cpu void main() {
    out = pick(few); print(out.length()); print(out[1]);
    refill(&out); print(out.length());
}
"""

SHAPE = """
gpu int inc(int x) { return x+1; }
gpu Array<int,2> bump(Array<int,2> a) { return map(a,inc); }
cpu void main() {
    Array<int,2> a(2,3); Array<int,2> b(3,2); Array<int,2> out(1,1);
    a[1,2]=7; b[2,1]=11;
    out = bump(a); print(out[1,2]);
    out = bump(b); print(out.length(0)); print(out.length(1)); print(out[2,1]);
}
"""

PARTIAL = """
gpu Array<int> patch(int k) {
    Array<int> a(4);
    parallel for (int i : range(4)) if (i==k) a[i]=7;
    return a;
}
cpu void main() {
    Array<int> out = {9,9,9,9};
    for (int k=0; k<2; ++k) {
        out = patch(k);
        for (int i=0; i<4; ++i) print(out[i]);
    }
}
"""


class ReturnStorageTest(GpuTest):
    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan counters")
    def test_return_uses_producer_placement(self):
        # The old destination has no GPU users. Reusing it must not force every
        # GPU result through host memory on a discrete device.
        source = """
Array<int> input(262144);
Array<int> out(262144);
gpu int inc(int x) { return x+1; }
gpu Array<int> make() { return map(input,inc); }
cpu void main() {
    INIT
    for (int i=0; i<4; ++i) out=make();
    print(out[31]);
}
"""
        for init in ("", "out[0]=7;"):
            with self.subTest(init=init):
                values, stats = self.run_program(source.replace("INIT", init), storage="auto")
                self.assertEqual(values, [1])
                if stats["device_only_memory"]:
                    self.assertEqual(stats["download_bytes"], 4)

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan counters")
    def test_filter_storage(self):
        for rounds, capacity, expected in ((4, 1, [0]), (6, SIZE, [SIZE//3, 1])):
            with self.subTest(rounds=rounds, capacity=capacity):
                # Host-side clears of mapped buffers are absent from zero_bytes.
                values, control = self.run_program(repeated(rounds))
                self.assertEqual(values, expected)
                values, stats = self.run_program(repeated(rounds, capacity))
                self.assertEqual(values, expected)
                self.assertGreaterEqual(stats["dispatches"], rounds)
                self.assertEqual(stats["dispatches"], control["dispatches"])
                self.assertLessEqual(stats["control_downloads"], control["control_downloads"])
                # Allow device padding and small packets, but no additional full-sized buffer or transfer.
                for counter in ("peak_pool_bytes", "zero_bytes", "copy_bytes"):
                    with self.subTest(counter=counter):
                        self.assertLess(stats[counter], control[counter] + 4*SIZE)

    @each({"snapshots and stale tail": (SNAPSHOT,), "hidden global": (CAPTURE,), "smaller capacity": (CAPACITY,),
           "reshaped output": (SHAPE,), "partial initialization": (PARTIAL,)})
    def test_values(self, _, source):
        expected = evaluate(source)
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {"storage": STORAGE}), expected)


if __name__ == "__main__":
    unittest.main()
