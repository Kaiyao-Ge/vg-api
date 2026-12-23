"""Versioned dispatches must preserve values without retaining a spare per slot."""
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from compiler.frontend import LIB, parse
from .test_app import BACKENDS, build, run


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


class VersionStorageTest(unittest.TestCase):
    def test_device_extent_stays_on_device(self):
        from demo import lower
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
        host = lower(source, target="vulkan")[-1].split("void fn_update")[-1].split("void main")[0]
        self.assertIn("DeviceRange::Indirect", host)
        self.assertIn("vg.successor(v_a.view, false)", host)
        self.assertNotIn("vg.length(", host)

    def test_plan(self):
        from .test_versions import SCATTER
        for target in ("vulkan", "cuda", "cpu-ref"):
            with self.subTest(target=target):
                src = SOURCE.split("Array<int> data")[0]
                src += "cpu void main() { Array<int> a(4); shift(&a,4); guarded(&a,4); }"
                plans = parse(src, target=target).plan
                for batch in plans:
                    line, = batch.storage_plan()
                    self.assertIn("cross-lane", line)
                    self.assertIn("dynamic", line)
                    self.assertIn("copy", line)
                scatter, = parse(SCATTER, target=target).plan
                self.assertIn("check writers b", " ".join(scatter.storage_plan()))

    @unittest.skipUnless(os.environ.get("VG_TEST_CUDA"), "requires CUDA")
    def test_loop_reuses_buffers_of_different_sizes(self):
        from .test_aot import NATIVE, NativeTest
        targets = [t for t in BACKENDS + NATIVE if "cuda" in t]
        if getattr(NativeTest, "__unittest_skip__", False):
            targets.remove("native-cuda")
        source = """
gpu void fill(Array<int> src, Array<int>& dst) {
    parallel for (int i:range(dst.length())) dst[i]=src[i]+1;
}
cpu void main() {
    int rounds=parseInt(argument(0));
    int total=0;
    Array<int> p(1400000);
    for (int t=0; t<rounds; ++t) {
        Array<int> a(1400000); fill(p,&a);
        Array<int> b(1000000); fill(a,&b);
        Array<int> c(600000); fill(b,&c);
        total+=c[0];
    }
    print(total);
}
"""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_PROFILE="1"):
            root = Path(folder)
            path = root / "sizes.vg"
            path.write_text(f'import "{(LIB/"system.vg").as_posix()}";\n' + source)
            for target in targets:
                with self.subTest(target=target):
                    exe = build(root, path, target)
                    counts = {}
                    for rounds, expected in ((2, "6"), (12, "36")):
                        result = run(exe, target, str(rounds))
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout.splitlines()[0], expected)
                        counts[rounds] = int(re.search(r"device_allocations=(\d+)", result.stderr)[1])
                    # Later rounds only revisit sizes the first rounds already allocated.
                    self.assertEqual(counts[12], counts[2])

    def test_execution(self):
        from .test_aot import NATIVE, NativeTest
        targets = BACKENDS + (() if getattr(NativeTest, "__unittest_skip__", False) else NATIVE)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VG_PROFILE="1"):
            root = Path(folder)
            path = root / "storage.vg"
            path.write_text(f'import "{(LIB/"system.vg").as_posix()}";\n' + SOURCE)
            for target in targets:
                exe = build(root, path, target)
                for n, expected in [(4, [10,13,7,8,2]), (2, [10,13,5,6,2]), (0, [10,4,5,6,2]),
                                    (-4, [10,13,7,8,2]), (-6, [10,13,7,8,2]), (8, [80]),
                                    (12, [2,10,4]), (14, [4,10,4])]:
                    with self.subTest(target=target, n=n):
                        result = run(exe, target, str(n))
                        log = result.stdout + result.stderr
                        self.assertEqual(result.returncode, 0, log)
                        self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
                        self.assertEqual([int(v) for v in re.findall(r"(?m)^-?\d+$", result.stdout)], expected)
                        stats = {k:int(v) for k,v in re.findall(r"\b(\w+)=(\d+)", log)}
                        if n == 8:
                            self.assertLessEqual(stats["peak_pool_bytes"], 9*4400000 + 65536)
                        if target in ("cuda", "native-cuda", "vulkan"):
                            if n in (4, -4, 8):
                                self.assertEqual((stats["copies"], stats["copy_bytes"]), (0,0))
                            if n == 2:
                                self.assertEqual((stats["copies"], stats["copy_bytes"]), (1,16))
                if target in ("cuda", "native-cuda"):
                    with patch.dict(os.environ, VG_TRACE="1"):
                        trace = run(exe, target, "2")
                    self.assertIn("VG device_copy bytes=16", trace.stderr)
                    self.assertIn("copies=1 copy_bytes=16", trace.stderr)
                bad = run(exe, target, "5")
                self.assertNotEqual(bad.returncode, 0)
                self.assertRegex(bad.stderr, r"E0202.*count 5.*length 4")
                self.assertIn("storage.vg:", bad.stderr)
                for n in (10, 11):
                    bad = run(exe, target, str(n))
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertIn("E0201", bad.stderr)
                    self.assertIn("storage.vg:", bad.stderr)
