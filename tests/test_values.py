"""A scalar binds at its definition. Consumers decide where it is observed."""
import subprocess
import unittest

import demo
from compiler.collectives import GROUP_SIZE
from .gpu import GpuTest


CAPTURE = """
Array<int> input(8);
Array<int> out(1);
int total = 0;
gpu int twice(int x) {return x*2;}
gpu void measure() { total = sum(input); }
gpu void save(int old) {
    total = sum(map(input,twice));
    parallel for (int i : range(1)) {out[i] = old;}
}
gpu void wrap() {save(total);}
cpu void main() {
    input[0] = 42; measure();
    CALL
    print(out[0]); print(total);
}
"""

ORDER = """
Array<int> a(1);
Array<int> out(1);
int total = 0;
gpu void run(){ total = sum(a); }
cpu int change() { a[0]=7; run(); return total; }
gpu void show(int x,int y) {
    parallel for (int i : range(1)) { out[i] = x*100+y; }
}
cpu void main() {
    a[0]=3; run();
    CALL
    print(out[0]);
}
"""

WORK = """
Array<int> data(8);
Array<int> chosen;
Array<int> one(1);
Array<int> dst(8);
int count = 0;
gpu bool keep(int v) { return v > 0; }
gpu void prepare() {
    chosen = filter(data,keep);
    count = sum(data);
    parallel for (int i : range(1)) {one[i]=count;}
}
gpu void mark(int n) {
    parallel for (int i : range(n)) { dst[i]=n; }
}
cpu void main(){
    data[0]=1; data[1]=1; data[2]=1;
    prepare(); mark(VALUE);
    print(dst[2]); print(dst[3]);
}
"""

ITEM = """
Array<float> state(3);
Array<float> dst(2);
gpu void advance() {
    parallel for (int j : range(3)) { state[j] += 2.5; }
}
gpu void display(float a, float b) {
    parallel for (int j : range(1)) { dst[0]=a; dst[1]=b; }
}
cpu float readSlot(Array<float> data, int at) { return data[at]; }
cpu void main() {
    advance();
    int k=1;
    float prev=readSlot(state,k);
    ++k;
    advance();
    display(prev,state[k]);
    print(dst[0]); print(dst[1]);
}
"""

COMPOSE = """
Array<int> data(8);
Array<int> chosen(8);
int total = 0;
gpu bool keep(int x) { return x > 1; }
gpu Array<int> pick(Array<int> src) { return filter(src, keep); }
gpu int measure(Array<int> src) { return sum(src); }
gpu void run() { chosen = pick(data); total = measure(chosen); }
cpu void main() {
    data[0]=1; data[1]=3; data[7]=4; run();
    print(chosen.length()); print(total);
}
"""

REGION = """
Array<int> data(4);
Array<int> items;
Array<int> dst(2);
gpu bool keep(int x) { return x > 0; }
gpu void replaceItems(int first, int n) {
    items = filter(data, keep);
    parallel for (int j : range(1)) { dst[0] = first; dst[1] = n; }
}
gpu void run() {
    items = filter(data, keep);
    parallel for (int i : range(4)) { data[i]=0; }
    replaceItems(items[0], items.length());
}
cpu void main() {
    data[0]=17; run();
    print(dst[0]); print(dst[1]); print(items.length());
}
"""


class ValueTest(unittest.TestCase):
    def test_order_in_definitions(self):
        trace = demo.parse(ORDER.replace("CALL", "show(total,change());")).dump().split("definitions")[1]
        self.assertIn("total#1 ->", trace)
        self.assertLess(trace.index("total#1 ->"), trace.index("-> total#2"))
        self.assertRegex(trace, r"parallel .*x#1.*y#1.* -> out#1")

    def test_conditional_dependencies_join(self):
        code = ORDER.replace("CALL", "show(total, a[0]==3 ? 2 : change()); print(total);")
        trace = demo.parse(code).dump().split("definitions")[1]
        self.assertRegex(trace, r"join total#1 or total#2 -> total#3")
        self.assertIn("print total#3", trace)

    def test_no_collective_from_one_lane(self):
        invalid = COMPOSE.replace("chosen = pick(data); total = measure(chosen);",
                                  "parallel for(int i : range(8)){chosen[i]=measure(data);}")
        with self.assertRaisesRegex(ValueError, "entry|region"):
            demo.parse(invalid)

    def test_typed_argument_is_bound_before_refilter(self):
        trace = demo.parse(REGION).dump().split("definitions")[1]
        self.assertLess(trace.index("items.length#1 ->"), trace.index("items.length#2"))


class ValueGpuTest(GpuTest):
    def test_typed_region_arguments(self):
        self.assertEqual(self.compute(REGION, reads=3), ["17", "1", "0"])

    def test_element_result(self):
        code = COMPOSE.replace("return sum(src);", "return src[0];")
        self.assertEqual(self.compute(code), ["2", "3"])
        host = code.replace("total = measure(chosen);", "").replace(
            "print(total);", "print(measure(chosen));")
        self.assertEqual(self.compute(host, reads=3), ["2", "3"])  # The CPU reads the element itself.

    def test_capture_in_gpu_region(self):
        for call in ("wrap();", "save(total);"):
            for fuse, ref in ((True, False), (False, True)):
                with self.subTest(call=call, fuse=fuse):
                    self.assertEqual(self.compute(CAPTURE.replace("CALL", call), reads=2,
                                                  fuse=fuse, reference=ref), ["42", "84"])

    def test_order_and_single_evaluation(self):
        for call in ("show(total,change());", "int x=total; int y=change(); show(x,y);"):
            with self.subTest(call=call):
                self.assertEqual(self.compute(ORDER.replace("CALL", call), reads=1), ["307"])
        nested = ORDER.replace("CALL", "show(change(),change());").replace("a[0]=7;", "a[0]+=1;")
        self.assertEqual(self.compute(nested), ["405"])

    def test_conditional_keeps_effects_in_the_taken_arm(self):
        code = ORDER.replace("CALL", "show(total, a[0]==3 ? 2 : change()); print(total);")
        self.assertEqual(self.compute(code), ["3", "302"])

    def test_array_values_through_cpu_return(self):
        self.assertEqual(self.compute(ITEM, reads=2), ["2.5", "5"])
        observed = ITEM.replace("display(prev,state[k]);", "print(prev); display(prev,state[k]);")
        self.assertEqual(self.compute(observed, reads=3), ["2.5", "2.5", "5"])

    def test_capture_before_mutation_through_an_alias(self):
        code = ITEM.replace("float prev=readSlot(state,k);", """
            Array<float> alias=state;
            float prev=alias[k];""").replace("++k;", "state[k]=12.0; ++k;")
        self.assertEqual(self.compute(code, reads=2), ["2.5", "5"])

    def test_dynamic_element_keeps_its_original_bounds(self):
        code = WORK.replace("prepare(); mark(VALUE);", """
            prepare();
            int old = chosen[2];
            data[2]=0; prepare();
            mark(old);""").replace("print(dst[2]);", "print(dst[0]);")
        self.assertEqual(self.compute(code, reads=2), ["1", "0"])
        bad = code.replace("chosen[2];", "chosen[3];").replace("data[2]=0;", "data[3]=1;")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(bad)
        self.assertIn("out of bounds", error.exception.stdout)

    def test_indirect_range_from_all_sources(self):
        for value in ("count", "one[0]", "chosen.length()"):
            with self.subTest(source=value):
                self.assertEqual(self.compute(WORK.replace("VALUE", value), reads=2,
                                              indirect=1), ["3", "0"])

    def test_indirect_subscript_from_a_gpu_value(self):
        code = WORK.replace("mark(VALUE);", "int k = count; mark(data[k]);")
        self.assertEqual(self.compute(code, reads=2, indirect=1), ["0", "0"])

    def test_ranges_in_composed_gpu_entry(self):
        code = WORK[:WORK.index("gpu void mark")] + """
gpu int countOnes(Array<int> xs) { return sum(xs); }
gpu void run() {
    int n = countOnes(data);
    parallel for (int i : range(n)) { dst[i]=n; }
    parallel for (int j : range(one[0])) { dst[j]+=1; }
    parallel for (int k : range(count)) { dst[k]+=1; }
}
cpu void main() {
    data[0]=1; data[1]=1; data[2]=1;
    prepare(); run(); print(dst[2]); print(dst[3]);
}
"""
        self.assertEqual(self.compute(code, reads=2, indirect=3), ["5", "0"])

    def test_boundary_sizes_without_observation(self):
        g = GROUP_SIZE
        capacity = 2 * g + 2
        program = """
Array<int> data(1);
Array<int> dst(SIZE);
int count=0;
gpu void size() { count = sum(data); }
gpu void fill(int n) { parallel for (int i : range(n)) { dst[i]=n; } }
cpu void main() { BODY }
""".replace("SIZE", str(capacity))
        sizes = [capacity, 0, g+1, g, g-1, 1, 0]
        calls = " ".join(f"data[0]={n}; size(); fill(count);" for n in sizes)
        check = " ".join(f"print(dst[{i}]);" for i in [0, 1, g-2, g-1, g, g+1, capacity-1])
        self.assertEqual(self.compute(program.replace("BODY", calls + check), reads=7, indirect=7),
                         list(map(str, [1, g-1, g-1, g, g+1, capacity, capacity])))
        for n in (-1, capacity+1, 2147483647):
            with self.subTest(n=n):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.compute(program.replace("BODY", f"data[0]={n}; size(); fill(count);"))
                self.assertIn("out of bounds", error.exception.stdout)

    def test_whole_result_call_in_gpu_region(self):
        for fuse, ref in ((True, False), (False, True)):
            self.assertEqual(self.compute(COMPOSE, fuse=fuse, reference=ref, reads=2), ["2", "7"])
