"""Source semantics must survive changes to representation and scheduling."""
import subprocess
import unittest

import demo
from .gpu import GpuTest

FIXED = """
Array<int> a(4);
gpu void fill(Array<int>& x) {
    parallel for (int i : range(4)) { x[i] = x.length(); }
}
cpu void main() { fill(&a); print(a[0]); }
"""
OTHER = """
Array<int> other(4);
Array<int> selected;
gpu bool keep(int x) { return x > 0; }
gpu void choose() { selected = filter(other, keep); }
"""
ORDER = """
Array<int> a(1);
cpu int value() { BODY }
cpu void main() { a[0] = 7; print(value()); }
"""
EARLY = ORDER.replace("BODY", "int saved = a[0]; a[0] = 0; return saved;")
LATE = ORDER.replace("BODY", "a[0] = 0; return a[0];")
MULTI = """
Array<int> data(5);
Array<int> result(5);
gpu void integral(auto src, auto& dst) {
    Array<int> tmp(src.length());
    tmp = scan(src);
    parallel for (int i : range(src.length())) { dst[i] = tmp[i] + 1; }
}
gpu void run() { integral(data, &result); integral(result, &data); }
cpu void main() { data[1] = 2; run(); print(result[4]); print(data[4]); }
"""


class CoreTest(unittest.TestCase):
    def test_unrelated_filter_cannot_change_fixed_entry(self):
        for fuse in (False, True):
            for count in ("4", "x.length()"):
                base = FIXED.replace("range(4)", f"range({count})")
                for other in (OTHER, OTHER + "cpu void wrapper() { choose(); }"):
                    source = base + other
                    if "wrapper" in other:
                        source = source.replace("fill(&a);", "wrapper(); fill(&a);")
                    ir = demo.parse(source, fuse=fuse)
                    self.assertEqual(ir.functions["fill"], demo.parse(base, fuse=fuse).functions["fill"])
                    self.assertNotIn("vg.domain(", demo.codegen.lower(ir)[-1])

    def test_returned_value_keeps_the_definition_read_inside_print(self):
        for fuse in (False, True):
            early, late = [demo.parse(s, fuse=fuse).dump().split("definitions")[-1]
                           for s in (EARLY, LATE)]
            self.assertNotEqual(early, late)
            self.assertRegex(early, r"let a#1 -> saved#1")
            self.assertRegex(early, r"return saved#1 -> value.result#1")
            self.assertRegex(late, r"return a#2 -> value.result#1")
            self.assertIn("print value.result#1", early)
            self.assertNotIn("print a#1 -> a#2", late)

    def test_reduction_inside_a_user_helper_matches_builtin_dot(self):
        src = """
Array<int> x(5); int total = 0;
gpu auto times(auto a, auto b) { return a * b; }
gpu auto norm(auto a) { return sum(map(a, a, times)); }
gpu void run() { total = norm(x); }
cpu void main() { run(); print(total); }
"""
        own, library = (demo.parse(text).dump() for text in (src, src.replace("norm(x)", "dot(x, x)")))
        self.assertEqual(own.replace("times", "vgProduct"), library)

    def test_one_final_plan(self):
        program = demo.parse((demo.EXAMPLES / "lanterns.vg").read_text(encoding="utf-8"))
        plan = program.batches()
        demo.codegen.lower(program)
        self.assertIs(plan, program.batches())

    def test_no_fusion_preserves_the_loop_locals(self):
        src = """
Array<int> a(4); Array<int> b(4);
gpu void run() {
    parallel for (int i : range(4)) { int v = a[i] + 1; b[i] = v * 2; }
}
cpu void main() { run(); }
"""
        ir = demo.parse(src)
        self.assertEqual([s.op for s in ir.functions["run"].body[0].body], ["let", "store"])
        self.assertEqual(ir.source["run"], demo.parse(src, fuse=False).source["run"])
        self.assertIn("let", ir.dump())

    def test_length_stays_logical_until_backend(self):
        ir = demo.parse(OTHER + "cpu void main() { choose(); }")
        self.assertIn((None, "selected"), ir.lengths)
        self.assertFalse(any(n.op == "indirect" for f in ir.source.values()
                             for s in f.body for n in s.walk()))
        self.assertIn("publish", [n.op for s in ir.functions["choose"].body for n in s.walk()])

    def test_host_length_remains_an_observation_in_either_declaration_order(self):
        entry = "cpu void main() { choose(); score(); print(selected.length()); }"
        gpu = OTHER + "int total = 0; gpu void score() { total = sum(other); }"
        for src in (entry + gpu, gpu + entry):
            host = demo.lower(src)[-1]
            self.assertIn("vg.length(v_selected)", host)

    def test_capacity_does_not_prove_loop_coverage(self):
        src = OTHER + """
Array<int> a(4); Array<int> b(4);
gpu void run() {
    parallel for (int i : range(selected.length())) { b[i] = a[i] + 1; }
}
cpu void main() { choose(); run(); print(b[3]); }
"""
        for fuse in (True, False):
            loop, = demo.parse(src, fuse=fuse).functions["run"].body
            self.assertEqual(loop.args[1].op, "indirect")

    def test_conditional_return_can_carry_a_device_length(self):
        for body in ("if (k > 0) return selected; return other;",
                     "return k > 0 ? selected : other;"):
            code = OTHER + """
cpu Array<int> get(int k) { BODY }
gpu void run(Array<int>& a) {
    parallel for (int i : range(a.length())) { a[i] += 1; }
}
cpu void main() { choose(); Array<int> items=get(1); run(&items); }
""".replace("BODY", body)
            for fuse in (True, False):
                loop, = demo.parse(code, fuse=fuse).functions["run"].body
                self.assertEqual(loop.args[1].op, "indirect")

    def test_publish_requires_a_library_owned_result(self):
        code = OTHER + """
gpu void run() { vgCompact(other, other, other); }
cpu void main() { choose(); run(); }
"""
        with self.assertRaisesRegex(ValueError, "publish|private|reserved"):
            demo.parse(code)

    def test_stream_projection_must_not_lose_a_second_input(self):
        src = OTHER + """
Array<int> b(4);
gpu int add(int a, int b) { return a + b; }
gpu void run() { b = map(other, filter(other, keep), add); }
cpu void main() { run(); }
"""
        with self.assertRaisesRegex(ValueError, "single input"):
            demo.parse(src)

    def test_unsafe_generic_arguments_are_rejected(self):
        # A changing array element must not be re-evaluated in each invocation.
        src = MULTI.replace("auto& dst", "auto& dst, auto x").replace(" + 1;", " + x;")
        src = src.replace("integral(data, &result)", "integral(data, &result, data[0])")
        src = src.replace("integral(result, &data)", "integral(result, &data, 1)")
        with self.assertRaisesRegex(ValueError, "argument|snapshot"):
            demo.parse(src)

    def test_expanded_regions_have_private_temporaries(self):
        ir = demo.parse(MULTI)
        self.assertEqual(len(ir.source["run"].body), 4)
        self.assertEqual(len(ir.functions["run"].body), 3)
        self.assertNotIn("integral", ir.functions)
        self.assertEqual(len(ir.arrays), 4)


class CoreGpuTest(GpuTest):
    def test_order(self):
        self.assertEqual(self.compute(EARLY), ["7"])
        self.assertEqual(self.compute(LATE), ["0"])

    def test_multi_statement_library(self):
        for fuse in (True, False):
            self.assertEqual(self.compute(MULTI, fuse=fuse, dispatches=3 if fuse else 4), ["3", "14"])

    def test_fixed_and_device_calls(self):
        code = FIXED.replace("fill(&a);", "other[0] = 9; choose(); fill(&a); fill(&selected);") + OTHER
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(code)
        self.assertIn("E0201", error.exception.stdout)
        valid = code.replace("range(4)", "range(x.length())").replace(
            "print(a[0]);", "print(a[0]); print(selected[0]);")
        self.assertEqual(self.compute(valid), ["4", "1"])

    def test_library_index_cannot_shadow_the_callers_array(self):
        source = OTHER.replace("other", "i") + """
cpu void main() { i[2] = 9; choose(); print(selected[0]); }
"""
        self.assertEqual(self.compute(source), ["9"])

    def test_length_and_scalar_bindings_can_share_a_kernel(self):
        src = OTHER + """
int total = 0;
Array<int> seen(4);
cpu Array<int> get(int k) { if (k > 0) return selected; return other; }
gpu void score() { total = sum(other); }
gpu void visit(Array<int> x) {
    parallel for (int i : range(x.length())) { seen[i] = total + x.length(); }
}
cpu void main() {
    other[3] = 7;
    choose(); score();
    visit(get(0)); visit(get(1));
    print(seen[0]); print(seen[1]);
}
"""
        self.assertEqual(self.compute(src, reads=2), ["8", "11"])

    def test_cannot_traverse_the_tail_through_another_parameter(self):
        code = FIXED.replace("x.length()", "1").replace("fill(&a);", "choose(); fill(&selected);") + OTHER
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(code)
        self.assertIn("E0201", error.exception.stdout)
