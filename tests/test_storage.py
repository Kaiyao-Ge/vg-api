"""Value semantics and storage policy must remain independent."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import demo
from .gpu import GpuTest


INDEX = """
Array<int> a(2);
int calls=0;
gpu void init() {
    parallel for (int i : range(2)) { a[i] = 10 * (i+1); }
}
cpu int nextIndex() {
    calls += 1;
    return calls - 1;
}
cpu void main() {
    init();
    UPDATE
    print(calls); print(a[0]); print(a[1]);
}
"""

DEFERRED = """
Array<int> idx(1);
Array<int> a(2);
gpu void init() { parallel for (int j:range(1)) { idx[j]=1; } }
gpu void consume(int n) { parallel for (int j:range(2)) { a[j]=n+j; } }
cpu void main(){
    init();
    int i=idx[0];
    consume(i);
    a[i]+=1;
    print(a[1]);
}
"""

RESIZE = """
Array<int> src(2);
Array<int> chosen;
gpu bool positive(int n){ return n>0; }
gpu void select(){ chosen=filter(src,positive); }
cpu int refilter(){ src[1]=0; select(); return 1; }
cpu void main(){
    src[0]=1; src[1]=2; select();
    chosen[1] += refilter();
    print(chosen.length());
}
"""

FIELD = """
struct Pair { vec3 p; int n; };
Array<Pair> items(3);
gpu void init(){
    parallel for (int i:range(3)){ items[i]={vec3(1,2,3), i+10}; }
}
gpu int value(Pair p) { return int(100*p.p.y)+p.n; }
gpu int total(Array<Pair> p) { return sum(map(p,value)); }
cpu void main(){
    init(); items[1].p.y=9; print(total(items)); print(items[1].n);
}
"""


class StorageTest(unittest.TestCase):
    def test_index_call_occurs_once(self):
        for update in ("a[nextIndex()] += 1;", "++a[nextIndex()];", "a[nextIndex()]--;"):
            host = demo.lower(INDEX.replace("UPDATE", update))[-1]
            self.assertEqual(host.split("void main()")[-1].count("fn_nextIndex()"), 1)

    def test_field_updates_do_not_escape(self):
        self.assertNotIn("vg.edit(", demo.lower(FIELD)[-1])

    def test_deferred_index_is_observed_once(self):
        self.assertEqual(demo.lower(DEFERRED)[-1].count("vg.word(v_i)"), 1)

    def test_member_store_uses_vg_width(self):
        # An unqualified host math function may return double.
        source = """
struct Pair { float x; int n; };
Array<Pair> a(1);
cpu void main() { a[0].n=17; a[0].x=sqrt(4.0); print(a[0].n); }
"""
        self.assertIn("vg.write<float>(v_a, 0, sqrt(", demo.lower(source)[-1])


class BindingGpuTest(GpuTest):
    def test_read_modify_write(self):
        for update, expected in (("a[nextIndex()] += 1;", "11"), ("++a[nextIndex()];", "11"),
                                 ("a[nextIndex()]--;", "9")):
            with self.subTest(update=update):
                self.assertEqual(self.compute(INDEX.replace("UPDATE", update)), ["1", expected, "20"])

    def test_writeback_checks_new_extent(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(RESIZE)
        self.assertIn("out of bounds", error.exception.stdout)

    def test_field_write_preserves_neighbours(self):
        self.assertEqual(self.compute(FIELD, reads=2), ["1333", "11"])


PARTIAL = """
Array<int> a(4);
gpu void paint() {
    parallel for (int i : range(4)) { if (i < 1) a[i] = 7; }
}
cpu void main() {
    a[3] = 91;
    paint();
    print(a[0]); print(a[1]); print(a[3]);
}
"""

ALIAS = """
Array<int> a(4);
Array<int> result(4);
gpu void init() { parallel for (int i : range(4)) { a[i] = i+10; } }
gpu void combine(int old) {
    parallel for (int i : range(4)) { result[i]=100*old+a[i]; }
}
cpu void main() {
    Array<int> alias=a;
    init();
    int old = a[1];
    alias[1]=99;
    combine(old);
    print(result[0]); print(result[1]); print(result[2]); print(result[3]);
}
"""


class PlacementGpuTest(GpuTest):
    def run_program(self, source, storage="device", **options):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            demo.render(source, Path(tmp), "RTX", storage=storage, **options)
        text = log.getvalue()
        values = [int(s) for s in text.splitlines() if re.fullmatch(r"-?\d+", s)]
        stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", text)}
        if storage == "device":
            self.assertEqual(stats["mapped_arrays"], 0)
            self.assertEqual(stats["device_arrays"], stats["arrays"])
        return values, stats

    def test_arrays_and_partial_write(self):
        source = (demo.EXAMPLES / "arrays.vg").read_text(encoding="utf-8")
        for n in (1024, 65536):
            values, stats = self.run_program(source.replace("1024", str(n)))
            self.assertEqual(values, [84])
            self.assertEqual((stats["upload_bytes"], stats["download_bytes"]), (4, 4))
        for src in (PARTIAL, PARTIAL.replace("range(4)", "range(1)").replace("if (i < 1) ", "")):
            self.assertEqual(self.run_program(src)[0], [7, 0, 91])

    def test_snapshot_before_alias_write(self):
        values, stats = self.run_program(ALIAS)
        self.assertEqual(values, [1110, 1199, 1112, 1113])
        self.assertEqual((stats["upload_bytes"], stats["download_bytes"]), (4, 16))
        self.assertEqual(stats["copy_bytes"], 4)

    def test_member_transfer(self):
        values, stats = self.run_program(FIELD)
        self.assertEqual(values, [1333, 11])
        self.assertEqual((stats["upload_bytes"], stats["download_bytes"]), (4, 8))

    def test_deferred_index_traffic(self):
        values, stats = self.run_program(DEFERRED)
        self.assertEqual(values, [3])
        # The final print can observe the pending CPU patch directly.
        self.assertEqual((stats["host_reads"], stats["download_bytes"]), (3, 8))

    def test_device_error_reporting(self):
        invalid = PARTIAL.replace("if (i < 1) a[i] = 7;", "a[i+1] = 7;").replace(
            "range(4)", "range(n)").replace("void paint()", "void paint(int n)").replace("paint();", "paint(4);")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(invalid)
        self.assertIn("GPU array index out of bounds", error.exception.stdout)

    def test_chain_placements(self):
        source = (demo.EXAMPLES / "chain.vg").read_text(encoding="utf-8")
        # Both arrays are used by both processors. Swap only their placements.
        for policy, mapped, calls, size in (("mapped", 2, 0, 0), ("device", 0, 2, 264),
                                             ("mixed", 1, 1, 4), ("mixed-reverse", 1, 1, 260)):
            with self.subTest(policy=policy):
                values, stats = self.run_program(source, policy)
                self.assertEqual(values, [129, 66])
                self.assertEqual((stats["mapped_arrays"], stats["device_arrays"]), (mapped, 2-mapped))
                self.assertEqual((stats["uploads"], stats["upload_bytes"]), (calls, size))
                self.assertLessEqual(stats["download_bytes"], 12)

    def test_large_update_and_pool_reuse(self):
        source = """
Array<int> input(16385);
Array<int> output(40);
gpu void take(Array<int> a, int n) {
    parallel for (int j : range(1)) { output[n]=a[1]+input[16384]; }
}
cpu void main() {
    for (int k=0; k<input.length(); ++k) input[k]=k;
    for (int n=0; n<40; ++n) {
        Array<int> a(2);
        if (n==0) a[1]=99;
        take(a,n);
    }
    print(output[0]); print(output[1]); print(output[39]);
}
"""
        values, stats = self.run_program(source)
        self.assertEqual(values, [16483, 16384, 16384])
        self.assertEqual((stats["uploads"], stats["upload_bytes"]), (3, 65544))
        self.assertLess(stats["arrays"], 10)

    def test_single_element_over_update_limit(self):
        fields = " ".join(f"vec4 f{i};" for i in range(4097))
        source = """
struct Big { FIELDS };
Array<Big> a(2);
cpu void main(){
    a[1].f4096.x = 9;
    a[0] = a[1];
    print(a[0].f4096.x);
}
"""
        self.assertEqual(self.run_program(source.replace("FIELDS", fields))[0], [9])

    def test_dynamic_values_and_errors(self):
        from .test_values import REGION, WORK
        for policy in ("device", "mixed", "mixed-reverse"):
            with self.subTest(policy=policy):
                values, stats = self.run_program(REGION, policy)
                self.assertEqual(values, [17, 1, 0])
                self.assertEqual(stats["host_reads"], 3)
                for arg in ("chosen.length()", "count", "one[0]"):
                    values, stats = self.run_program(WORK.replace("VALUE", arg), policy)
                    self.assertEqual(values, [3, 0])
                    self.assertEqual((stats["host_reads"], stats["indirect"]), (2, 1))
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.run_program(RESIZE, policy)
                self.assertIn("out of bounds", error.exception.stdout)
