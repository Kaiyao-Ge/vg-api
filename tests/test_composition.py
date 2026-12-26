"""Result identity, observation and access bounds across GPU calls."""
import subprocess
import unittest

import demo
from .differential import observe
from .gpu import GpuTest
from .test_app import APPLICATIONS


ACCESS = """
Array<int> a(8);
Array<int> b(8);
gpu void step() {
    parallel for (int i : range(8)) { BODY }
}
cpu void main() { step(); }
"""

VALUES = """
Array<int> data(8);
Array<int> selected;
Array<int> answers(2);
int total = 0;
gpu bool keep(int n) { return n > 0; }
gpu void calculate() {
    selected = filter(data, keep);
    total = sum(selected);
}
gpu void record(int at, int weight, int count) {
    parallel for (int j : range(1)) { answers[at] = weight * 10 + count; }
}
cpu void forward(int slot, int w, int n) { record(slot, w, n); }
cpu void main() {
    data[0] = 42;
    calculate();
    BODY
}
"""

PICK = """
Array<int> data(8);
gpu bool keep(int x, int limit) { return x > limit; }
gpu int twice(int x) { return x * 2; }
gpu void pick(Array<int> src, Array<int>& dst, int limit) {
    dst = filter(src, keep, limit);
}
"""

RETURNS = """
Array<int> data(8);
gpu bool keep(int x, int limit) { return x > limit; }
gpu int twice(int x) { return x * 2; }
gpu Array<int> selectValues(Array<int> src, int limit) {
    Array<int> chosen = filter(src, keep, limit);
    return map(chosen, twice);
}
gpu int measure(Array<int> x) { return sum(x); }
Array<int> answers(1);
gpu void combine(int a, int b) {
    parallel for (int i : range(1)) { answers[i] = a*10+b; }
}
cpu void main() {
    data[0] = 1; data[7] = 4;
    Array<int> a = selectValues(data, 0);
    int wa = measure(a);
    Array<int> b = selectValues(data, 2);
    int wb = measure(b);
    combine(wa, wb);
    print(answers[0]);
    print(b.length()); print(a.length()); print(a[0]);
}
"""


class AccessTest(unittest.TestCase):
    def test_fixed_local_and_parameter_lengths_stay_on_the_cpu(self):
        program = VALUES.replace("BODY", """
    Array<int> local(3);
    int n = local.length();
    print(n); print(size(local));""") + """
cpu int size(Array<int> x) { return x.length(); }
"""
        host = demo.codegen.lower(demo.parse(program))[-1]
        self.assertNotIn("vg_snapshot", host)
        self.assertNotIn("vg_word", host)

    def test_reject_conflicts_and_static_overflow(self):
        for body, message in (("b[0] = i;", "conflict"),
                              ("b[i] = a[i + 1];", "bounds"),
                              ("a[-1] = i;", "bounds"),
                              ("b[i] = a[8];", "bounds")):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                demo.parse(ACCESS.replace("BODY", body))

    def test_repeated_index_is_the_same_lane(self):
        program = demo.parse(ACCESS.replace("BODY", "b[i] = a[i + 7 - i];"))
        self.assertIsNone(program.fault)
        with self.assertRaisesRegex(ValueError, "conflict"):
            demo.parse(ACCESS.replace("BODY", "b[i - i] = i;"))

    def test_explicit_upper_bound_needs_no_fault_buffer(self):
        body = "if (i + 1 < a.length()) b[i] = a[i + 1];"
        self.assertIsNone(demo.parse(ACCESS.replace("BODY", body)).fault)
        # The same condition does not protect the false branch.
        other = "b[i] = i + 1 < a.length() ? 0 : a[i + 1];"
        self.assertIsNotNone(demo.parse(ACCESS.replace("BODY", other)).fault)

    def test_filter_alias_or_insufficient_space(self):
        for dst, code in (("data", None), ("small", "E0202")):
            source = PICK + "Array<int> small(2); cpu void main(){pick(data,&" + dst + ",0);}"
            for target in APPLICATIONS:
                with self.subTest(dst=dst, target=target):
                    self.assertEqual(observe(source, target, {}), ([], code))

    def test_cannot_launch_from_one_element(self):
        with self.assertRaisesRegex(ValueError, "entry|region"):
            demo.parse(PICK + """
gpu void other() { parallel for (int i : range(8)) { pick(data, &data, 0); } }
cpu void main() { other(); }
""")

    def test_only_expanded_calls_need_scratch_space(self):
        source = PICK.replace("dst = filter(src,", """
            Array<int> projected = map(src, twice);
            dst = filter(projected,""")
        idle = demo.parse(source + "cpu void main() { print(data[0]); }")
        self.assertEqual(set(idle.arrays), {"data"})
        active = demo.parse(source + """
Array<int> dst(8);
gpu void run() { pick(data, &dst, 3); }
cpu void main() { run(); print(dst[0]); }
""")
        self.assertEqual(sum(n.startswith("vg_projected") for n in active.arrays), 1)


class CompositionGpuTest(GpuTest):
    def test_stale_tail_is_not_a_gpu_element(self):
        code = VALUES.replace("BODY", """
    first(); data[0] = 0; calculate(); first(); print(answers[0]);""") + """
gpu void first() {
    parallel for (int j : range(1)) { answers[j] = selected[0]; }
}
"""
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(code)
        self.assertIn("out of bounds", error.exception.stdout)
        safe = code.replace("selected[0]", "selected.length() > 0 ? selected[0] : -1")
        self.assertIsNone(demo.parse(safe).fault)
        self.assertEqual(self.compute(safe, reads=1), ["-1"])

    def test_guard_and_indirect_index(self):
        code = ACCESS.replace("BODY", "if (i + 1 < a.length()) b[i] = a[i + 1];")
        self.assertEqual(self.compute(code.replace("step();", "a[7]=9; step(); print(b[6]);")), ["9"])
        bad = ACCESS.replace("BODY", "b[i] = a[b[i]];").replace("step();", "b[0]=9; step();")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(bad)
        self.assertIn("out of bounds", error.exception.stdout)

    def test_transit_is_not_observation(self):
        program = VALUES.replace("BODY", """
    record(0, total, selected.length());
    forward(1, total, selected.length());
    print(answers[0]); print(answers[1]);""")
        self.assertEqual(self.compute(program, reads=2), ["421", "421"])

    def test_device_length_through_alias_and_cpu_return(self):
        program = VALUES.replace("BODY", """
    Array<int> alias = selected;
    int n = size(alias);
    data[0] = 0; calculate();
    record(1, total, n);
    print(answers[1]);""") + """
cpu int size(Array<int> x) { return x.length(); }
"""
        self.assertEqual(self.compute(program, reads=1), ["1"])

    def test_value_snapshot_survives_overwrite(self):
        program = VALUES.replace("BODY", """
    int old = total;
    int count = selected.length();
    data[0] = 0;
    calculate();
    record(0, total, selected.length());
    forward(1, old, count);
    print(answers[0]); print(answers[1]);""")
        self.assertEqual(self.compute(program, reads=2), ["0", "421"])
        observed = program.replace("print(answers[0]);", "if (old == 42) print(old + 1);")
        self.assertEqual(self.compute(observed), ["43", "421"])

    def test_call_captures_parameters_before_the_callee_writes(self):
        code = VALUES.replace("BODY", "save(total); print(answers[0]); print(total);") + """
gpu int twice(int a) { return a * 2; }
gpu void save(int old) {
    total = sum(map(data, twice));
    parallel for (int i : range(1)) { answers[i] = old; }
}
"""
        self.assertEqual(self.compute(code, reads=2), ["42", "84"])

    def test_length_capture_survives_element_elimination(self):
        code = VALUES.replace("total = sum(selected);", "").replace("BODY", """
    data[0]=0;
    replaceItems(selected.length());
    print(answers[0]); print(selected.length());""") + """
gpu void replaceItems(int old) {
    selected = filter(data, keep);
    parallel for (int i : range(1)) { answers[i] = old; }
}
"""
        ir = demo.parse(code)
        self.assertIn("selected", ir.eliminated)
        self.assertIn("vg_snapshot", demo.codegen.lower(ir)[-1])
        self.assertEqual(self.compute(code, reads=2), ["1", "0"])

    def test_forwarded_length_can_launch_a_range(self):
        code = VALUES.replace("BODY", """
    int n = selected.length();
    data[0]=0; calculate();
    launch(n); launch(selected.length()); print(answers[0]);""") + """
gpu void launch(int n) {
    parallel for (int i : range(n)) { answers[i]=n; }
}
"""
        self.assertEqual(self.compute(code, reads=1, indirect=2), ["1"])

    def test_index_in_compute_helper_is_checked(self):
        code = VALUES.replace("BODY", "data[0]=0; calculate(); probe();") + """
gpu int head(int x) { return selected[x]; }
gpu void probe() { parallel for(int i : range(1)){ answers[i]=head(i); } }
"""
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(code)
        self.assertIn("out of bounds", error.exception.stdout)

    def test_named_and_local_outputs(self):
        code = PICK + """
Array<int> other(8);
cpu Array<int> choose(Array<int> src, int limit) {
    Array<int> dst(8);
    pick(src, &dst, limit);
    return dst;
}
cpu void main() {
    data[0]=2; data[1]=6;
    Array<int> a = choose(data, 0);
    Array<int> b = choose(data, 3);
    pick(data, &other, 6);
    print(other.length()); print(b.length()); print(a.length()); print(a[0]);
}
"""
        self.assertEqual(self.compute(code), ["0", "1", "2", "2"])

    def test_typed_gpu_composition(self):
        code = PICK + """
Array<int> chosen(8);
gpu void run() { pick(data, &chosen, 1); }
cpu void main() { data[3]=5; run(); print(chosen.length()); print(chosen[0]); }
"""
        self.assertEqual(self.compute(code), ["1", "5"])

    def test_same_step_can_consume_its_previous_result(self):
        code = PICK + """
Array<int> a(8);
Array<int> b(8);
cpu void main() {
    data[2]=3; data[5]=7;
    pick(data, &a, 0);
    pick(a, &b, 4);
    print(a.length()); print(b.length()); print(b[0]);
}
"""
        self.assertEqual(self.compute(code), ["2", "1", "7"])

    def test_independent_returned_objects_and_scalars(self):
        for fuse, reference in ((True, False), (False, True)):
            self.assertEqual(self.compute(RETURNS, fuse=fuse, reference=reference, reads=5),
                             ["108", "1", "2", "2"])

    def test_different_input_capacities_use_their_own_bound(self):
        code = RETURNS.replace("Array<int> b = selectValues(data, 2);", """
            Array<int> small(2); small[0] = 4;
            Array<int> b = selectValues(small, 2);""")
        self.assertEqual(self.compute(code, reads=5), ["108", "1", "2", "2"])
