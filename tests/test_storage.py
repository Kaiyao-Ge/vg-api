"""Value semantics and storage policy must remain independent."""
import re
import subprocess
import unittest

from . import tools
from .cases import each
from .gpu import GpuTest
from .programs import products
from .shaders import host_calls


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

RESHAPED = """
Array<int> a(4096);
Array<int> kept;
gpu bool even(int x) { return x % 2 == 0; }
gpu void fill(Array<int>& v) { parallel for (int i : range(v.length())) v[i] = i; }
gpu void trim() { kept = filter(a, even); }
gpu int total(Array<int> v) { return sum(v); }
gpu void bump(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0), p.length(1))) p[y,x] += 1;
}
cpu void again(Array<int>& v) {
    Array<int,2> p = reshape(v,64,64);
    bump(&p);
    v = flatten(p);
}
cpu void main() {
    fill(&a);
    BODY
}
"""


class StorageTest(unittest.TestCase):
    def test_index_call_occurs_once(self):
        for update in ("a[nextIndex()] += 1;", "++a[nextIndex()];", "a[nextIndex()]--;"):
            host = products(INDEX.replace("UPDATE", update)).host
            self.assertEqual(host_calls(host, "main").count("fn.nextIndex"), 1)

    def test_field_updates_do_not_escape(self):
        self.assertNotIn("edit", host_calls(products(FIELD).host, "main"))

    def test_deferred_index_is_observed_once(self):
        self.assertEqual(host_calls(products(DEFERRED).host, "main").count("word"), 1)

    def test_member_store_uses_vg_width(self):
        # The math call and the field write must both preserve VG's float width.
        source = """
struct Pair { float x; int n; };
Array<Pair> a(1);
cpu void main() { a[0].n=17; a[0].x=sqrt(4.0); print(a[0].n); }
"""
        # One axis with its index and two unused ones, the offset, the size, the value, and 1 for a write.
        stores = re.findall(r"i32 1, i32 0, i32 0, i32 0, i32 (\d+), i32 (\d+), i8\* [^,]*, i32 1,",
                            products(source).host)
        self.assertEqual(stores, [("4", "4"), ("0", "4")])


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
    def test_arrays_and_partial_write(self):
        source = tools.example("arrays.vg").read_text(encoding="utf-8")
        for n in (1024, 65536):
            values, stats = self.run_program(source.replace("1024", str(n)))
            self.assertEqual(values, [84])
            self.assertEqual((stats["upload_bytes"], stats["download_bytes"]), (4, 4))
        for src in (PARTIAL, PARTIAL.replace("range(4)", "range(1)").replace("if (i < 1) ", "")):
            self.assertEqual(self.run_program(src)[0], [7, 0, 91])

    def test_snapshot_before_alias_write(self):
        values, stats = self.run_program(ALIAS)
        self.assertEqual(values, [1110, 1111, 1112, 1113])
        # The CPU patch belongs to the saved value. No GPU operation observes it.
        # The second read of the result fetches all of it.
        self.assertEqual((stats["upload_bytes"], stats["download_bytes"]), (0, 4 + 16))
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

    def test_reshape_shares_storage(self):
        """docs/library.md states what reshape and flatten cost."""
        def run(body):
            values, stats = self.run_program(RESHAPED.replace("BODY", body))
            return values, [stats[k] for k in ("host_waits", "host_reads", "array_allocations", "copy_bytes")]

        # A fixed length: nothing is waited for, read, allocated or copied.
        plain = run("print(a[4095]);")
        self.assertEqual(run("Array<int,2> p = reshape(a,64,64); Array<int> q = flatten(p); print(q[4095]);"), plain)
        # A length that only the GPU knows: reshape reads it. That is one wait and one word. No element is copied.
        values, (waits, reads, allocations, copied) = run("trim(); print(total(kept));")
        self.assertEqual(run("trim(); Array<int,2> p = reshape(kept,64,32); print(total(flatten(p)));"),
                         (values, [waits + 1, reads + 1, allocations + 1, copied]))
        self.assertEqual((values, copied), ([4192256], 0))
        # A write while the other value still holds the old elements copies the array once.
        values, (*_, copied) = run("Array<int,2> p = reshape(a,64,64); bump(&p); print(a[4095]); print(p[63,63]);")
        self.assertEqual((values, copied), ([4095, 4096], 4 * 4096))
        # A local that is assigned the result before its next use gives its storage away.
        for body in ("Array<int> b(4096); fill(&b); Array<int,2> p = reshape(b,64,64); bump(&p); b = flatten(p);"
                     " print(b[4095]);", "Array<int> b(4096); fill(&b); again(&b); print(b[4095]);"):
            values, (*_, copied) = run(body)
            self.assertEqual((values, copied), ([4096], 0))

    def test_device_error_reporting(self):
        invalid = PARTIAL.replace("if (i < 1) a[i] = 7;", "a[i+1] = 7;").replace(
            "range(4)", "range(n)").replace("void paint()", "void paint(int n)").replace("paint();", "paint(4);")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(invalid)
        self.assertIn("GPU array index out of bounds", error.exception.stdout)

    def test_chain_placements(self):
        source = tools.example("chain.vg").read_text(encoding="utf-8")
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

    @each(("device", "mixed", "mixed-reverse"))
    def test_dynamic_values_and_errors(self, policy):
        from .test_values import REGION, WORK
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
