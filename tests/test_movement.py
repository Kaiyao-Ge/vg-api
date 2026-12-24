"""Traffic is counted separately from the values observed by a VG program."""
import subprocess
import unittest

import demo
from .differential import observe
from .gpu import GpuTest


PAINT = """
Array<int> a(1024);
gpu void paint() {
    parallel for (int i:range(a.length())) { a[i]=i+1; }
}
gpu int total(Array<int> x) { return sum(x); }
cpu void main() { paint(); BODY }
"""
SUM = "int s=0; for (int i=0; i<a.length(); ++i) s+=a[i]; print(s);"

POOL = """
gpu void fill(Array<int>& a) {
    parallel for (int i:range(a.length())) { a[i]=a.length(); }
}
cpu void main() {
    int s=0;
    for (int k=1; k<=256; ++k) {
        Array<int> x(k);
        fill(&x);
        s+=x[0];
    }
    print(s);
}
"""


class HostLoopTest(unittest.TestCase):
    def test_only_unconditional_unit_stride(self):
        for body in ("if(i<2) s+=a[i];", "s+=a[1023-i];", "s+=a[i]+a[0];",
                     "s+=a[i]; i+=1;", "s+=a[i]; paint();", "s=int(nextFrame())+a[i];"):
            source = PAINT.replace("BODY", SUM.replace("s+=a[i];", "{" + body + "}"))
            self.assertNotIn("vg.each(", demo.lower(source)[-1])
        self.assertIn("vg.each(", demo.lower(PAINT.replace("BODY", SUM))[-1])


    def test_fill_in_runs(self):
        source = "cpu void main() { Array<int> a(9); Array<int,2> g(9,9); for (int i=0; i<9; ++i) STEP; print(a[8]); }"
        for step, runs in (("a[i] = 2*i", True), ("a[i] = a[8-i]", False), ("a[8-i] = i", False), ("a[0] = i", False),
                           ("g[0,i] = i", False)):
            with self.subTest(step):
                code = demo.compile_object(demo.parse(source.replace("STEP", step), target="cpu-ref"))
                self.assertEqual(b"vg_each" in code, runs)


class MovementTest(GpuTest):
    def test_group_submits_and_observe_partial_groups(self):
        src = """
Array<int> a(32);
gpu void add(int v) {
    parallel for (int i:range(a.length())) a[i]+=v;
}
cpu void main() {
    for (int j=1; j<=83; ++j) add(j);
    print(a[0]);
    a[0]=7;
    add(42);
    print(a[0]);
    print(a[1]);
}
"""
        for mode in ("mapped", "device"):
            values, stats = self.run_program(src, mode)
            total = sum(range(1, 84))
            self.assertEqual(values, [total, 49, total + 42])
            self.assertLess(stats["queue_submits"], stats["dispatches"])
            if mode == "mapped":
                # Two full 32-job batches, then two partial batches forced by CPU reads.
                self.assertEqual(stats["queue_submits"], 4)

    def test_mapped_temporaries_wait_for_reuse(self):
        source = (demo.HERE / "tests/bench/temps.vg").read_text(encoding="utf-8")
        values, stats = self.run_program(source, "mapped")
        self.assertEqual(values, [796])
        # One accumulator and at most eight inputs awaiting completion.
        self.assertLessEqual(stats["array_allocations"], 9)

    def test_range_and_single_read(self):
        for body, value, size in ((SUM, 524800, 4096), (SUM.replace("i=0", "i=4").replace(
                "i<a.length()", "i<8"), 26, 16), ("print(a[1023]);", 1024, 4)):
            values, stats = self.run_program(PAINT.replace("BODY", body))
            self.assertEqual(values, [value])
            self.assertEqual((stats["downloads"], stats["download_bytes"]), (1, size))

    def test_read_modify_write(self):
        body = "for(int i=0; i<a.length(); ++i) a[i]+=1; print(total(a));"
        values, stats = self.run_program(PAINT.replace("BODY", body))
        self.assertEqual(values, [525824])
        self.assertEqual((stats["downloads"], stats["uploads"]), (2, 1))
        self.assertEqual((stats["download_bytes"], stats["upload_bytes"]), (4100, 4096))

    def test_float_windows_and_saved_value(self):
        source = """
Array<float> a(16388);
gpu void init() {
    parallel for (int i:range(a.length())) { a[i]=1.5; }
}
cpu void main() {
    init();
    Array<float> x=a;
    for (int i=1; i<16386; ++i) x[i]+=0.5;
    float s=0;
    for (int i=0; i<a.length(); ++i) s+=a[i];
    print(int(2*s));
    print(int(2*x[1])); print(int(2*x[16385]));
}
"""
        values, stats = self.run_program(source)
        self.assertEqual(values, [3*16388, 4, 4])
        self.assertEqual((stats["downloads"], stats["uploads"]), (6, 2))
        self.assertEqual((stats["download_bytes"], stats["upload_bytes"]), (4*(16385+16388+2), 4*16385))

    def test_fill(self):
        """A loop that only writes reads nothing back, also when the values of the GPU stay around it."""
        source = """
Array<int> a(40000);
gpu void init() { parallel for (int i:range(a.length())) a[i]=1; }
cpu void main() {
    init();
    Array<int> old=a;
    int k=3;
    for (int i=1; i<39999; ++i) a[i]=k*i;
    for (int i=5; i<5; ++i) a[i]=9;
    print(a[0]); print(a[1]); print(a[20000]); print(a[39998]); print(a[39999]); print(old[1]);
    for (int i=39990; i<LAST; ++i) a[i]=7;
    print(a[39999]);
}
"""
        values, stats = self.run_program(source.replace("LAST", "a.length()"))
        self.assertEqual(values, [1, 3, 60000, 119994, 1, 1, 7])
        self.assertEqual(stats["download_bytes"], 4*6)  # The last one is still in the write buffer.
        self.assertEqual(stats["upload_bytes"], 4*39998)  # Nothing reads the last ten.
        self.assertEqual(observe(source.replace("LAST", "40001"), "vulkan", {}), ([1, 3, 60000, 119994, 1, 1], "E0201"))

    def test_filter_length_and_values(self):
        src = (demo.EXAMPLES / "filter.vg").read_text(encoding="utf8")
        for cached in (False, True):
            loop = SUM.replace("a[", "transformed[").replace("a.length()", "transformed.length()")
            if cached:
                loop = "int n=transformed.length();" + loop.replace("transformed.length()", "n")
            values, stats = self.run_program(src.replace("    run();", "    run();" + loop))
            self.assertEqual(values, [11267])
            self.assertEqual((stats["control_downloads"], stats["downloads"], stats["download_bytes"]),
                             (1, 1, 348))

    def test_new_length_and_empty_iteration(self):
        src = (demo.EXAMPLES / "filter.vg").read_text(encoding="utf8")
        code = src.replace("    run();", """
    for (int j=0; j<3; ++j) {
        limit=float(j);
        run();
        int s=0;
        for (int i=0; i<transformed.length(); ++i) s+=transformed[i];
        print(s);
    }""")
        values, stats = self.run_program(code)
        self.assertEqual(values, [0, sum(2*i+1 for i in range(0,130,3)), 11267])
        self.assertEqual((stats["control_downloads"], stats["downloads"]), (3, 2))

    def test_empty_and_invalid_range(self):
        code = PAINT.replace("BODY", "for (int i=1024; i<1024; ++i) print(a[i]);")
        self.assertEqual(self.run_program(code)[1]["downloads"], 0)
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(code.replace("i=1024", "i=1022").replace("i<1024", "i<1025"))
        self.assertIn("out of bounds", error.exception.stdout)
        self.assertIn("1023\n1024\n", error.exception.stdout)

    def test_reuse_capacity_preserves_length(self):
        for storage in ("device", "mapped"):
            values, stats = self.run_program(POOL, storage)
            self.assertEqual(values, [32896])
            self.assertLessEqual(stats["arrays"], 2)
            self.assertLessEqual(stats["array_allocations"], 10)
            self.assertGreater(stats["array_reuses"], 240)
            self.assertLessEqual(stats["pool_bytes"], 2048)

    def test_smaller_view_is_zero_and_does_not_expose_capacity(self):
        src = """
Array<int> result(1);
gpu void check(Array<int> a) {
    parallel for (int i:range(1)) {result[i]=100*a.length()+a[2];}
}
cpu void main() {
    for (int k=0; k<2; ++k) {
        Array<int> a(65-62*k);
        if (k==0) a[2]=77;
        check(a);
        print(result[0]);
    }
}
"""
        for storage in ("device", "mapped"):
            values, stats = self.run_program(src, storage)
            self.assertEqual(values, [6577, 300])
            self.assertGreater(stats["array_reuses"], 0)

    def test_idle_budget_and_live_aliases(self):
        code = "cpu void main(){\n"
        for i in range(12):
            code += f"Array<int> a{i}(64); a{i}[0]={i};\n"
        code += "Array<int> big(1100000); big[1]=77; print(big[1]);\n"
        code += "".join(f"print(a{i}[0]);\n" for i in range(12))+"}"
        values, stats = self.run_program(code)
        self.assertEqual(values, [77, *range(12)])
        self.assertLessEqual(stats["arrays"], 8)
        self.assertLessEqual(stats["pool_bytes"], 4*1024*1024)
        self.assertGreater(stats["peak_pool_bytes"], stats["pool_bytes"])

    def test_changing_sizes_wait_for_memory(self):
        """Every round needs a larger array, so none can be used again while its job runs."""
        values, stats = self.run_program("""
gpu void fill(Array<int>& a) { parallel for (int i : range(a.length())) a[i] = i; }
cpu void main() {
    for (int k = 0; k < 10; ++k) { Array<int> a(33554432+k); fill(&a); }
    print(1);
}""")
        self.assertEqual(values, [1])
        self.assertLess(stats["peak_pool_bytes"], 900 << 20)
        self.assertGreaterEqual(stats["array_releases"], 5)

    def test_automatic_placement(self):
        source = """
Array<int> field(65536);
gpu void compute(Array<int>& row) {
    parallel for (int i:range(field.length())) {field[i]=i;}
    parallel for (int i:range(row.length())) {row[i]=field[i];}
}
cpu int readRow(Array<int> r) {
    int s=0;
    for (int i=0; i<r.length(); ++i) s+=r[i];
    return s;
}
cpu void main(){
    Array<int> row(16384);
    compute(&row);
    Array<int> alias=row;
    print(readRow(alias));
}
"""
        values, stats = self.run_program(source, "auto")
        self.assertEqual(values, [sum(range(16384))])
        self.assertGreaterEqual(stats["mapped_arrays"], 1)
        self.assertGreaterEqual(stats["device_arrays"], 1)
        self.assertEqual(stats["download_bytes"], 0)
        sparse = source.replace("readRow(alias)", "alias[1]")
        for n, downloaded in ((16383, 0), (16384, 4)):
            values, stats = self.run_program(sparse.replace("row(16384)", f"row({n})"), "auto")
            self.assertEqual(values, [1])
            self.assertEqual(stats["download_bytes"], downloaded)
