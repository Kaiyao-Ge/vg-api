"""Versioned dispatches must preserve values without retaining a spare per slot."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .cases import each
from .differential import launched, mismatch, observe
from .gpu import GpuTest
from .programs import parse, products
from .reference import evaluate
from .shaders import host_calls, indirect
from .test_app import APPLICATIONS, DEVICE, build, run


SOURCE = """
gpu void shift(Array<int>& a, int n) {
    parallel for (int i:range(n)) a[i]=i==0 ? 10 : a[i-1]+3;
}
gpu void guarded(Array<int>& a, int n) {
    parallel for (int i:range(n)) {
        if (i>0) if (i<a.length()) a[i]=a[i-1]+3;
    }
}
Array<int> data(4);
Array<int> kept;
gpu bool keep(int x) { return x>0; }
gpu void choose() { kept=filter(data,keep); }
gpu void firstPair(Array<int>& s) {
    parallel for (int i:range(2)) s[i]=i==0 ? 10 : s[i-1]+3;
}
cpu void main() {
    int n=parseInt(argument(0));
    if (n>=10) {
        for (int j=0; j<n-10; ++j) data[j]=j+1;
        choose(); firstPair(&kept);
        print(kept.length()); print(kept[0]); print(kept[1]);
    }
    if (n==8) {
        int size=1100000;
        Array<int> a(size); Array<int> b(size); Array<int> c(size); Array<int> d(size);
        Array<int> e(size); Array<int> f(size); Array<int> g(size); Array<int> h(size);
        shift(&a,size); shift(&b,size); shift(&c,size); shift(&d,size);
        shift(&e,size); shift(&f,size); shift(&g,size); shift(&h,size);
        print(a[0]+b[0]+c[0]+d[0]+e[0]+f[0]+g[0]+h[0]);
    }
    if (n!=8 && n<10) {
        Array<int> p(4); p[0]=1; p[1]=2; p[2]=3; p[3]=4;
        Array<int> old=p;
        shift(&p,4);
        if (n<0) guarded(&p,0-n);
        if (n>=0) shift(&p,n);
        print(p[0]); print(p[1]); print(p[2]); print(p[3]); print(old[1]);
    }
}
"""

# The guards let every range run, but only one with the sides of the array visits each element.
SIDES = """
struct Pair { int u; int v; };
TYPE grid(4,6);
gpu void part(GRID& a, int h, int w) {
    parallel for (int y, int x : range(h,w)) if (x>0 && y<a.length(0) && x<a.length(1)) a[y,x]FIELD = a[y,x-1]FIELD+1;
}
gpu void whole() { parallel for (int y, int x : range(4,6)) if (x>0) grid[y,x]FIELD = grid[y,x-1]FIELD+1; }
gpu void turned() { parallel for (int y, int x : range(6,4)) if (x>0 && y<4) grid[y,x]FIELD = grid[y,x-1]FIELD+1; }
gpu void fill(GRID& a) { parallel for (int y, int x : range(a.length(0),a.length(1))) a[y,x]FIELD = y*y*5+x*7%4; }
gpu void read(GRID a, Array<int,2>& b) { parallel for (int y, int x : range(4,6)) b[y,x] = int(a[y,x]FIELD); }
cpu void show(GRID a) { Array<int,2> b(4,6); read(a,&b); for (int i=0; i<24; ++i) print(b[i/6,i%6]); }
cpu void trial(int h, int w) {
    TYPE a(4,6);
    fill(&a); part(&a,h,w); show(a);
}
cpu void main() {
    fill(&grid);
    CALLS
}
"""
KINDS = {"elements": ("Array<int,2>", "Array<int,2>", ""), "field": ("Array<Pair,2>", "Array<Pair,2>", ".v"),
         "image": ("Image<float,f32>", "Image<float>", "")}
CALLS = {"covered": ("trial(4,6); whole(); show(grid);", 0),
         "partial": ("trial(6,4); trial(2,12); trial(4,5); trial(5,7); turned(); show(grid);", 5)}

# The loop axes are not in the order of the array. NEAR reads the old neighbours in both directions.
TURNED = "int x, int y : range(w,h)"
OWN = "int x, int y : range(p.length(1),p.length(0))"
NEAR = "p[y,x]*3 + (y>0 ? p[y-1,x] : 7) - (x+1<p.length(1) ? p[y,x+1] : 2)"
UPDATE = """
gpu void update{number}(Array<int,2> a, Array<int,2>& p, Array<Pair,2>& r, int w, int h) {{
    parallel for ({head}) {{ {body} }}
}}
cpu void trial{number}() {{
    Array<int,2> p(3,5); Array<Pair,2> r(3,5);
    for (int i=0; i<15; ++i) {{ p[i/5,i%5] = i*i%23; r[i/5,i%5] = Pair{{i,i*7%31}}; grid[i/5,i%5] = i*5%13; }}
    Array<int,2> old=p;
    update{number}(p,&p,&r,{args});
    for (int i=0; i<15; ++i) {{
        print(p[i/5,i%5]); print(old[i/5,i%5]); print(r[i/5,i%5].u); print(r[i/5,i%5].v); print(grid[i/5,i%5]);
    }}
}}
"""
# The array with a new version, and whether this version starts with the old elements. None: the launch compares.
UPDATES = {
    "straight": ("int y, int x : range(p.length(0),p.length(1))", f"p[y,x] = {NEAR};", "5,3", ("p", False)),
    "own sides": (OWN, f"p[y,x] = {NEAR};", "5,3", ("p", False)),
    "literals": ("int x, int y : range(5,3)", f"p[y,x] = {NEAR};".replace("p[", "grid[").replace("p.", "grid."),
                 "5,3", ("grid", False)),
    "parameters": (TURNED, f"p[y,x] = {NEAR};", "5,3", ("p", None)),
    "no columns": (TURNED, f"p[y,x] = {NEAR};", "0,3", ("p", None)),
    "no rows": (TURNED, f"p[y,x] = {NEAR};", "5,0", ("p", None)),
    "fewer columns": (TURNED, f"p[y,x] = {NEAR};", "3,3", ("p", None)),
    "fewer rows": (TURNED, f"p[y,x] = {NEAR};", "5,2", ("p", None)),
    "fewer literals": ("int x, int y : range(4,3)", "grid[y,x] = y>0 ? grid[y-1,x] : 7;", "5,3", ("grid", True)),
    "repeated axis": (TURNED, "p[x,x] = p[x,x+1] + y;", "3,1", ("p", True)),
    "condition": (OWN, f"if (x != y) p[y,x] = {NEAR};", "5,3", ("p", True)),
    "field": ("int x, int y : range(r.length(1),r.length(0))", "r[y,x].v = y>0 ? r[y-1,x].v : 7;", "5,3", ("r", True)),
    "read after the store": (OWN, f"p[y,x] = {NEAR}; grid[y,x] = p[y,x];", "5,3", ("p", True)),
    "two stores": (OWN, f"p[y,x] = {NEAR}; p[y,x] += x;", "5,3", ("p", True)),
    "two names": (OWN, "p[y,x] = a[2-y,x];", "5,3", None),
    "part without a load": (TURNED, "p[y,x] = x*10+y;", "4,2", None),
}
STEPS = """
Array<int,2> grid(H,W);
gpu void fill(Array<int,2>& p) { parallel for (int y, int x : range(H,W)) p[y,x] = (y*5+x*x)%7; }
gpu void straight(Array<int,2>& p) { parallel for (int y, int x : range(p.length(0),p.length(1))) p[y,x] = NEAR; }
gpu void literals() { parallel for (int x, int y : range(W,H)) grid[y,x] = GRID; }
gpu void sides(Array<int,2>& p) { parallel for (OWN) p[y,x] = NEAR; }
gpu void given(Array<int,2>& p, int w, int h) { parallel for (TURNED) p[y,x] = NEAR; }
cpu void show(Array<int,2> p) { for (int i=0; i<H*W; ++i) print(p[i/W,i%W]); }
cpu void main() {
    Array<int,2> a(H,W); Array<int,2> b(H,W); Array<int,2> c(H,W);
    fill(&a); fill(&b); fill(&c); fill(&grid);
    for (int k=0; k<4; ++k) {
        straight(&a); literals(); sides(&b); given(&c,W,H);
        if (k>1) { show(a); show(grid); show(b); show(c); }
    }
}
""".replace("GRID", NEAR.replace("p[", "grid[").replace("p.", "grid.")).replace("OWN", OWN).replace(
    "TURNED", TURNED).replace("NEAR", NEAR)


def updates(*names):
    """One program that runs these updates, each on arrays of its own."""
    parts = [UPDATE.format(number=n, head=head, body=body, args=args)
             for n, (head, body, args, _) in enumerate(map(UPDATES.get, names))]
    return ("struct Pair { int u; int v; };\nArray<int,2> grid(3,5);\n" + "".join(parts) +
            f"cpu void main() {{ {' '.join(f'trial{n}();' for n in range(len(parts)))} }}")


class VersionStorageTest(unittest.TestCase):
    def test_axis_order_plan(self):
        for target in ("native", "vulkan"):
            for name, (*_, version) in UPDATES.items():
                with self.subTest(name, target=target):
                    for batch in parse(updates(name), target=target).plan:
                        self.assertEqual(list(batch.versions.values()), [version] * bool(version))
                        if name in ("straight", "own sides", "literals"):
                            output, = batch.versions
                            self.assertFalse(batch.owners)
                            order = (0, 1) if name == "straight" else (1, 0)
                            self.assertEqual(batch.accesses[0].writes_each[output], order)

    @each(APPLICATIONS)
    def test_axis_order_values(self, target):
        source = updates(*UPDATES)
        self.assertFalse(mismatch(evaluate(source), observe(source, target, {})))

    def test_device_extent_stays_on_device(self):
        source = """
Array<int> data(5);
Array<int> kept;
gpu bool keep(int x) { return x>0; }
gpu void choose() { kept=filter(data,keep); }
gpu void update(Array<int>& a) {
    parallel for (int i:range(a.length())) if (i>0) a[i]=a[i-1];
}
cpu void main() { data[0]=3; data[1]=5; choose(); update(&kept); print(kept[1]); }
"""
        host = products(source).host
        self.assertEqual(indirect(host, "update"), 1)
        self.assertIn("fit", host_calls(host, "update"))  # The CPU knows this length unless the GPU stores it.
        self.assertRegex(host, r"zext i1 0 to i32\n.*vg_successor")  # The old contents are not kept.
        self.assertNotIn("length", host_calls(host, "update"))

    def test_plan(self):
        from .test_versions import SCATTER
        source = SOURCE.split("Array<int> data")[0]
        source += "cpu void main() { Array<int> a(4); shift(&a,4); guarded(&a,4); }"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"app.vg"

            def shown(source, target):
                path.write_text(source)
                return subprocess.check_output([tools.VG, "build", path, "--target", target, "--out", path.parent/"out",
                                                "--dump-plan"], text=True)

            for target in ("vulkan", "native"):
                with self.subTest(target=target):
                    lines = re.findall(" version .*", shown(source, target))
                    self.assertEqual(len(lines), len(parse(source, target=target).plan))
                    for line in lines:
                        for word in ("cross-lane", "dynamic", "copy"):
                            self.assertIn(word, line)
                    self.assertIn("check writers b", shown(SCATTER, target))

    @each(APPLICATIONS)
    def test_execution(self, target):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_PROFILE="1"):
            root = Path(folder)
            path = root / "storage.vg"
            path.write_text(f'import "{(tools.LIB/"system.vg").as_posix()}";\n' + SOURCE)
            exe = build(root, path, target)
            for n, expected in [(4, [10,13,7,8,2]), (2, [10,13,5,6,2]), (0, [10,4,5,6,2]),
                                (-4, [10,13,7,8,2]), (-6, [10,13,7,8,2]), (8, [80]),
                                (12, [2,10,4]), (14, [4,10,4])]:
                with self.subTest(n=n):
                    result = run(exe, target, str(n))
                    log = result.stdout + result.stderr
                    self.assertEqual(result.returncode, 0, log)
                    self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
                    self.assertEqual([int(v) for v in re.findall(r"(?m)^-?\d+$", result.stdout)], expected)
                    stats = {k:int(v) for k,v in re.findall(r"\b(\w+)=(\d+)", log)}
                    if n == 8:
                        self.assertLessEqual(stats["peak_pool_bytes"], 9*4400000 + 65536)
                    if target == "vulkan":
                        if n in (4, -4, 8):
                            self.assertEqual((stats["copies"], stats["copy_bytes"]), (0,0))
                        if n == 2:
                            self.assertEqual((stats["copies"], stats["copy_bytes"]), (1,16))
            bad = run(exe, target, "5")
            self.assertNotEqual(bad.returncode, 0)
            self.assertRegex(bad.stderr, r"E0202.*count 5.*length 4")
            self.assertIn("storage.vg:", bad.stderr)
            for n in (10, 11):
                bad = run(exe, target, str(n))
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("E0201", bad.stderr)
                self.assertIn("storage.vg:", bad.stderr)

    @each({f"{name} {kind}": (*KINDS[kind], *call) for kind in KINDS for name, call in CALLS.items()})
    def test_sides(self, name, declared, kind, field, calls, copies):
        source = SIDES
        for word, text in (("CALLS", calls), ("TYPE", declared), ("GRID", kind), ("FIELD", field)):
            source = source.replace(word, text)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_PROFILE="1"):
            path = Path(folder) / "sides.vg"
            path.write_text(source)
            for target in APPLICATIONS if "Image" not in kind else ["vulkan"] * bool(DEVICE):
                with self.subTest(target=target):
                    result = run(build(Path(folder), path, target), target)
                    log = result.stdout + result.stderr
                    self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
                    shown = [int(v) for v in re.findall(r"(?m)^-?\d+$", log)]
                    self.assertFalse(mismatch(evaluate(source), (shown, None)))
                    if target == "vulkan":
                        self.assertIn(f" copies={copies} ", log)

    def test_loop_step_releases_its_values(self):
        source = launched("""
cpu void main() {
    int rounds=parseInt(argument(0));
    Array<int,2> p(256,256);
    Array<int> a(1);
    for (int i=0; i<rounds; a=flatten(p)) { p[0,0]=i; ++i; }
    print(a[0]);
}
""")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_PROFILE="1"):
            root = Path(folder)
            path = root / "step.vg"
            path.write_text(f'import "{(tools.LIB/"system.vg").as_posix()}";\n' + source)
            for target in APPLICATIONS:
                exe = build(root, path, target)
                peaks = set()
                for n in (8, 32):
                    with self.subTest(target=target, n=n):
                        result = run(exe, target, str(n))
                        log = result.stdout + result.stderr
                        self.assertEqual(result.returncode, 0, log)
                        self.assertEqual(re.findall(r"(?m)^-?\d+$", result.stdout), [str(n-1)])
                        peaks.update(re.findall(r"peak_pool_bytes=(\d+)", log))
                self.assertEqual(len(peaks), 1, (target, peaks))


class AxisOrderTest(GpuTest):
    @each({f"{h} by {w}": (h, w) for h, w in ((3, 5), (4, 4), (1, 6), (6, 1), (1, 1))})
    def test_steps(self, name, h, w):
        source = STEPS.replace("H", str(h)).replace("W", str(w))
        expected, _ = evaluate(source)
        self.assertEqual(expected[:h*w], expected[h*w:2*h*w])
        self.assertFalse(mismatch((expected, None), observe(source, "native", {})))
        if DEVICE:
            values, stats = self.run_program(source)
            self.assertEqual(values, expected)
            self.assertEqual((stats["copies"], stats["copy_bytes"]), (0, 0))


@unittest.skipUnless(DEVICE, "requires Vulkan")
class VulkanStorageTest(unittest.TestCase):
    def counters(self, result, expected, storage):
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, log)
        self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
        self.assertIn("Vulkan:", result.stdout)
        self.assertIn("storage=" + storage, result.stdout)
        self.assertEqual(re.findall(r"(?m)^-?\d+$", result.stdout), [str(expected)])
        return {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)", result.stdout)}

    def test_only_observed_path_moves_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "mixed.vg"
            path.write_text(f'import "{(tools.LIB/"system.vg").as_posix()}";\n' + """
cpu Array<float> make() { Array<float> x(4); x[0]=3; return x; }
gpu void twice(Array<float>& a) {
    parallel for (int i:range(a.length())) a[i] *= 2;
}
cpu void main() {
    Array<float> a=make();
    Array<float> b=a;
    if (argumentCount()>0) {
        string path=argument(0);
        if (a[0]>0) path=path+".bin";
        twice(&b);
        writeFloats(path,b);
    }
    print(a[0]);
}
""")
            exe = build(root, path, "vulkan")
            storage = "device"
            result = run(exe, "vulkan", "--storage", storage)
            if result.returncode and "No compatible device memory for VG arrays" in result.stderr:
                self.assertNotRegex(result.stdout + result.stderr, "VUID-|SYNC-HAZARD|Validation Error")
                storage = "mapped"
                result = run(exe, "vulkan", "--storage", storage)
            cpu = self.counters(result, 3, storage)
            self.assertEqual((cpu["array_allocations"], cpu["dispatches"]), (1, 0))
            self.assertEqual((cpu["uploads"], cpu["downloads"], cpu["transfer_submits"]), (0, 0, 0))
            self.assertFalse((root/"result.bin").exists())
            gpu = self.counters(run(exe, "vulkan", "--storage", storage, root/"result"), 3, storage)
            self.assertEqual((gpu["array_allocations"], gpu["dispatches"]), (2, 1))
            self.assertEqual((gpu["copies"], gpu["copy_bytes"]), (1, 16))
            # Only x[0] was patched. The download of b for the file also provides a[0] for print.
            self.assertEqual((gpu["uploads"], gpu["upload_bytes"], gpu["downloads"], gpu["download_bytes"]),
                             (1, 4, 1, 16) if storage == "device" else (0, 0, 0, 0))
            self.assertEqual((root/"result.bin").read_bytes(), bytes.fromhex("0000c040") + bytes(12))

    def test_replaced_source_is_written_in_place(self):
        source = """
gpu void bump(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0),p.length(1))) p[y,x] += 1;
}
cpu void main() {
    Array<int> a(4);
    for (int i=0; i<5; ++i) {
        Array<int,2> p = reshape(a,2,2);
        bump(&p);
        a = flatten(p);
    }
    print(a[3]);
}
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replaced.vg"
            path.write_text(source)
            stats = self.counters(run(build(Path(folder), path, "vulkan"), "vulkan"), 5, "auto")
            self.assertEqual((stats["array_allocations"], stats["array_reuses"], stats["copies"]), (1, 0, 0))

    def test_loop_reuses_buffers_of_different_sizes(self):
        source = """
gpu void fill(Array<int> src, Array<int>& dst) {
    parallel for (int i:range(dst.length())) dst[i]=src[i]+1;
}
cpu void main() {
    int rounds=parseInt(argument(0));
    int total=0;
    int unit=parseInt(argument(1));
    Array<int> p(14*unit);
    for (int t=0; t<rounds; ++t) {
        Array<int> a(14*unit); fill(p,&a);
        Array<int> b(10*unit); fill(a,&b);
        Array<int> c(6*unit); fill(b,&c);
        total+=c[0];
    }
    print(total);
}
"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "sizes.vg"
            path.write_text(f'import "{(tools.LIB/"system.vg").as_posix()}";\n' + source)
            exe = build(root, path, "vulkan")
            for unit in (25000, 100000):
                with self.subTest(unit=unit):
                    counts = {}
                    for rounds in (2, 12):
                        result = run(exe, "vulkan", str(rounds), str(unit))
                        stats = self.counters(result, 3 * rounds, "auto")
                        self.assertEqual(stats["dispatches"], 3 * rounds)
                        self.assertGreater(stats["array_reuses"], 0)
                        counts[rounds] = stats["array_allocations"]
                    # The free blocks of a round stay within the budget, so no later round allocates.
                    self.assertEqual(counts[12], counts[2])

    def test_temporaries_of_repeated_sizes_share_storage(self):
        source = f'import "{(tools.LIB/"system.vg").as_posix()}";' + """
gpu bool odd(int x) { return x % 2 == 1; }
gpu void number(Array<int>& a) { parallel for (int i : range(a.length())) a[i] = i; }
gpu int pick(Array<int> a, int n) {
    Array<int> k = filter(a,odd); Array<int> l = scan(k); Array<int> m(2*n); m = map(l,l,add); return sum(m);
}
gpu int add(int x, int y) { return x+y; }
cpu void main() {
    int total = 0;
    for (int t = 0; t < parseInt(argument(0)); ++t)
        for (int n = 10; n < 40; n += 10) { Array<int> a(n); number(&a); total += pick(a,n); }
    print(total);
}"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "sizes.vg"
            path.write_text(source)
            exe = build(root, path, "vulkan")
            counts = set()
            for rounds in (4, 40):
                expected = rounds * sum(2 * k*k for n in (10, 20, 30) for k in range(1, n//2 + 1))
                counts.add(self.counters(run(exe, "vulkan", str(rounds)), expected, "auto")["array_allocations"])
            self.assertEqual(len(counts), 1, counts)
