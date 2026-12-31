"""Multiple readers see CPU and GPU writes in program order."""
from .differential import observe
from .gpu import APPLICATIONS, GpuTest


CHAIN = """
Array<int> x(259); Array<int> sums(259); Array<int> twice(259);
gpu void edit(int k, int v) { parallel for (int i : range(1)) if (k>=0) x[k]=v; }
gpu void refresh() {
    parallel for (int i : range(259)) sums[i]=i==0 ? x[i] : x[i]+x[i-1];
}
gpu void scale() { parallel for (int i : range(259)) twice[i]=2*sums[i]; }
cpu void first() { refresh(); print(sums[201]); }
cpu void second() { scale(); print(twice[201]); }
"""


class RegionTest(GpuTest):
    def check(self, source, expected):
        if "native" in APPLICATIONS:
            self.assertEqual(observe(source, "native", {}), (expected, None))
        if "vulkan" in APPLICATIONS:
            values, stats = self.run_program(source, storage="mapped")
            self.assertEqual(values, expected)
            self.assertEqual(stats["indirect"], 0)
            self.assertEqual(stats["control_downloads"], 0)

    def test_conditional_write_at_exact_and_partial_group_sizes(self):
        source = CHAIN + """cpu void main() {
    first(); edit(-1,9); first(); edit(200,5); first();
}"""
        for n in (4096, 4097):
            with self.subTest(n=n):
                self.check(source.replace("259", str(n)), [0,0,5])

    def test_three_axes(self):
        source = """
Array<int,3> grid(3,4,5);
Array<int> out(180);
gpu int at(int z, int y, int x) {
    if (z<0 || y<0 || x<0) return 0;
    return grid[z,y,x];
}
gpu void project() {
    parallel for (int i : range(180)) {
        int k=i/3; int x=k%5; int y=(k/5)%4; int z=k/20; int side=i%3;
        out[i] = grid[z,y,x]+at(side==0 ? z-1:z, side==1 ? y-1:y, side==2 ? x-1:x);
    }
}
gpu void edit(int z, int y, int x, int v) {
    parallel for (int i : range(1)) {
        grid[z,y,x]=v;
        if (v==10) grid[0,0,0]=11;
    }
}
cpu void show() { for (int i=0; i<180; ++i) print(out[i]); }
cpu void main() {
    project(); edit(0,0,0,7); project(); show();
    edit(1,2,3,8); project(); show();
    edit(2,3,4,9); project(); show();
    edit(2,3,4,10); project(); show();
}"""
        grid, expected = [0]*60, []
        for pos, value in [(0,7), (33,8), (59,9), (59,10)]:
            grid[pos] = value
            if value == 10:
                grid[0] = 11  # Opposite corners cover the entire volume.
            for i in range(60):
                for step, width in [(20,3), (5,4), (1,5)]:
                    expected.append(grid[i] + (grid[i-step] if i//step % width else 0))
        self.check(source, expected)

    def test_repeated_pointwise_reader(self):
        source = CHAIN + """cpu void main() {
    first(); second();
    edit(-1,9); first(); second();
    edit(200,5); first(); first(); second();
}"""
        self.check(source, [0,0,0,0,5,5,10])

    def test_neighbor_two_steps_away(self):
        # Slot 201 observes a change at 199 via 200.
        source = CHAIN.replace("2*sums[i]", "i==0 ? sums[i] : sums[i-1]+sums[i]") + """
cpu void main() {
    first(); second();
    edit(199,5); first(); second();
    edit(-1,0); first(); second();
}"""
        self.check(source, [0,0,0,5,0,5])

    def test_conditional_store_between_readers(self):
        source = CHAIN + """cpu void main() {
    first(); second();
    edit(200,7); first(); edit(-1,0); second();
    first(); second();
    edit(201,3); edit(-1,0); first(); second();
    edit(200,9); first(); edit(-1,0); first(); second();
}"""
        self.check(source, [0,0,7,14,7,14,10,20,12,12,24])

    def test_host_writes_and_windows(self):
        source = CHAIN + """
cpu int readFirst() { first(); return 4; }
cpu void main() {
    first(); second();
    x[200]=3; x[201]=readFirst(); first(); second();
    for (int i=0; i<x.length(); ++i) x[i]=2;
    first(); second();
    for (int i=0; i<twice.length(); ++i) twice[i]+=1;
    second();
    sums[201]=17; second(); first(); second();
}"""
        self.check(source, [0,0,3,7,14,4,8,8,34,4,8])

    def test_two_gpu_writers(self):
        source = CHAIN + """
gpu void change(int k) { parallel for (int i : range(1)) x[k]=2; }
cpu void main() {
    first(); second();
    edit(200,7); first(); second();
    change(201); first(); second();
}"""
        self.check(source, [0,0,7,14,9,18])

    def test_relay_consumers_progress_independently(self):
        source = CHAIN + """
Array<int> more(259);
gpu void addOne() { parallel for (int i : range(259)) more[i]=sums[i]+1; }
cpu void third() { addOne(); print(more[201]); }
cpu void main() {
    first(); second(); third();
    edit(200,4); first(); second();
    edit(-1,0); first(); third(); second();
}"""
        self.check(source, [0,0,1,4,8,4,5,8])

    def test_two_windows_and_tail(self):
        # Read neighbors in both directions, including the last partial workgroup.
        source = """
Array<int> x(259); Array<int> a(259); Array<int> b(259);
gpu void left() { parallel for (int i : range(259)) a[i]=i==0 ? x[i] : x[i]+x[i-1]; }
gpu void right() { parallel for (int i : range(259)) b[i]=i==258 ? x[i] : x[i]+x[i+1]; }
gpu void edit(int first, int last) {
    parallel for (int i : range(1)) { x[first]=1; x[last]=2; }
}
cpu void show() { for (int i=0; i<259; ++i) { print(a[i]); print(b[i]); } }
cpu void main() {
    left(); print(a[0]); right(); edit(128,128); left(); print(a[0]); right(); show();
    edit(0,258); right(); print(b[0]); left(); show();
}"""
        x, expected = [0]*259, [0,0]
        for first, last in [(128,128), (0,258)]:
            x[first], x[last] = 1, 2
            if first == 0:
                expected.append(1)
            for i, v in enumerate(x):
                expected.extend([v + (x[i-1] if i else 0), v + (x[i+1] if i < 258 else 0)])
        self.check(source, expected)

    def test_address_before_store(self):
        source = """
Array<int> x(257); Array<int> y(257);
gpu void copyAll() { parallel for (int i : range(257)) y[i]=x[i]; }
gpu void edit(int v) { parallel for (int i : range(1)) x[x[0]]=v; }
cpu void main() {
    copyAll(); edit(256); copyAll(); print(y[0]);
    edit(7); copyAll(); print(y[256]);
}"""
        self.check(source, [256,7])

    def test_original_iteration_on_failure(self):
        source = """
Array<int> x(259); Array<int> y(259); Array<int> table={7,8};
gpu void lookup() { parallel for (int i : range(259)) y[i]=table[x[i]]; }
gpu void edit(int k) { parallel for (int i : range(1)) x[k]=2; }
cpu void main() { lookup(); print(y[200]); edit(200); lookup(); print(91); }
"""
        before, error = self.report(source)
        self.assertEqual(before, (7,))
        self.assertRegex(error, r"(?s)^E0201 .*index 2, length 2.*iteration 200")

    def test_indirect_read_keeps_full_domain(self):
        source = """
Array<int> x(5); Array<int> order={4,0,4,1,4}; Array<int> y(5);
gpu void gather() { parallel for (int i : range(5)) y[i]=x[order[i]]; }
gpu void edit(int k) { parallel for (int i : range(1)) x[k]=11; }
cpu void main() { gather(); edit(4); gather(); for (int i=0; i<5; ++i) print(y[i]); }
"""
        self.check(source, [11,0,11,0,11])

    def test_many_readers_and_a_second_input(self):
        source = """
Array<int> x(5); Array<int> z(5);
gpu void edit(int v) { parallel for (int i : range(1)) x[2]=v; }
gpu void other(int v) { parallel for (int i : range(1)) z[2]=v; }
"""
        calls = ""
        for k in range(10):
            extra = "+z[i]" if k == 9 else ""
            source += f"""
Array<int> out{k}(5);
gpu void calc{k}() {{ parallel for (int i : range(5)) out{k}[i]=x[i]+{k}{extra}; }}
"""
            calls += f"calc{k}(); print(out{k}[2]); "
        calls += "shift(); print(neighbor[3]); point(); print(sameSlot[2]);"
        source += f"""
Array<int> neighbor(5); Array<int> sameSlot(5);
gpu void shift() {{ parallel for (int i : range(5)) neighbor[i]=i==0 ? 0 : out7[i-1]; }}
gpu void point() {{ parallel for (int i : range(5)) sameSlot[i]=out7[i]; }}
cpu void main() {{
    {calls}
    edit(20); {calls}
    other(3); calc9(); print(out9[2]);
    edit(30); calc9(); print(out9[2]);
}}"""
        self.check(source, list(range(10)) + [7,7] + list(range(20,30)) + [27,27,32,42])
