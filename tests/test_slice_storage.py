"""Array prefixes keep local results and borrow the parent's physical storage."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .gpu import APPLICATIONS, DEVICE, STORAGE
from .test_layouts import reader
from .test_result_values import SCALE, actions


SWEEP = SCALE + """
cpu void trial(int n, int w) {
    Array<int,2> x(n,w);
    Array<int,2> y(n,w);
    for (int i=0; i<n; ++i) x[i,w-1]=i+1;
    for (int i=0; i<n; ++i) scale(x[i],3,&y[i]);
    x[n/2,w-1]=777;
    for (int i=0; i<n; ++i) scale(x[i],3,&y[i]);
    int errors=0;
    for (int i=0; i<n; ++i) {
        if (y[i,w-1]!=3*(i==n/2 ? 777 : i+1)) ++errors;
        if (w>1 && y[i,0]!=0) ++errors;
    }
    print(errors);
}
"""


class SliceStorageTest(unittest.TestCase):
    def observe(self, source, target, expected, fuse=False, **env):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, VG_TRACE="1", **env), \
                redirect_stdout(io.StringIO()) as output:
            tools.render(source, Path(tmp), DEVICE or "", storage=STORAGE, target=target, fuse=fuse)
            log = output.getvalue()
        self.assertEqual([int(x) for x in re.findall(r"(?m)^-?\d+$", log)], expected, log)
        return log

    def test_plan_preserves_local_bounds_through_choice(self):
        source = SCALE + """
cpu void choose(Array<int> a, Array<int> b, int useA, Array<int>& result) {
    scale(useA>0 ? a : b, 3, &result);
}
cpu void main() {
    Array<int,2> rows(5,29);
    Array<int> y(29);
    choose(rows[1],rows[2],0,&y);
    print(y[0]);
}
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "choice.vg"
            path.write_text(source, encoding="utf8")
            output = subprocess.check_output([tools.VG, "check", path, "--plan"], timeout=60)
        batches = json.loads(output)["entries"][0]["plan"]
        parts = [a["projection"] for b in batches for a in b["arrays"] if "projection" in a]
        self.assertTrue(parts)
        self.assertTrue(all(p["rank"] == 1 and p["bounds"] == "local shape" for p in parts))

    def test_change_one_row(self):
        sizes = [(1,1), (2,3), (8,127), (32,129), (128,3)]
        source = SWEEP + "cpu void main() {" + "".join(f"trial({n},{w});" for n, w in sizes) + "}"
        expected = []
        for n, _ in sizes:
            expected += ["run"]*n + ["run" if i == n//2 else "reuse" for i in range(n)]
        for target in APPLICATIONS:
            for fuse in (False, True):
                for reuse in ("off", ""):
                    with self.subTest(target=target, fuse=fuse, reuse=reuse):
                        log = self.observe(source, target, [0]*len(sizes), fuse, VG_REUSE=reuse)
                        self.assertEqual(actions(log, "scale"), [] if reuse else expected)
                        self.assertNotRegex(log, "vg_slice action=(save|writeback|evict)")
                        if target == "vulkan":
                            calls = len(expected) if reuse else expected.count("run")
                            self.assertRegex(log, rf"\bdispatches={calls}\b")
                            self.assertRegex(log, r"\bcopy_bytes=0\b")
                            self.assertRegex(log, r"\bcontrol_downloads=0\b")

    def test_eviction_only_costs_hits(self):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(SWEEP + "cpu void main() { trial(260,3); }", target, [0])
                self.assertIn("vg_slice action=evict", log)
                self.assertGreater(actions(log, "scale").count("run"), 261)

    def test_reshape_rebind_and_release(self):
        source = SCALE + """
cpu void trial(int k) {
    Array<int,2> x(2,3); Array<int,2> y(2,3);
    x[1,0]=k;
    scale(x[1],3,&y[1]); scale(x[1],3,&y[1]);
    Array<int,2> saved=y;
    x=reshape(flatten(x),3,2); y=reshape(flatten(y),3,2);
    x[1,0]=k+1;
    scale(x[1],3,&y[1]); print(y[1,0]); print(saved[1,0]);
    Array<int,2> fresh(3,2); y=fresh;
    scale(x[1],3,&y[1]); print(y[1,0]);
}
cpu void main() { for (int i=0;i<20;++i) trial(i); }
"""
        expected = [v for i in range(20) for v in (3*i+3,3*i,3*i+3)]
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(source, target, expected)
                self.assertEqual(actions(log, "scale"), "run reuse run run".split()*20)
                self.assertEqual(re.findall(r"vg_result producer=scale .*? live=(\d+)", log)[::4], ["0"]*20)

    def test_forked_outputs_and_sibling_writes(self):
        source = SCALE + """
gpu void two(Array<int>& a, Array<int>& b) {
    parallel for (int i:range(a.length())) { a[i]=11+i; b[i]=21+i; }
}
cpu void main() {
    Array<int> x={2,4,5}; Array<int> y={7,8,9}; Array<int,2> a(3,3);
    a[2,1]=17;
    scale(x,3,&a[0]);
    Array<int,2> b=a;
    scale(y,3,&a[0]); print(b[0,1]);
    scale(y,3,&b[0]); print(b[0,1]);
    scale(y,3,&a[0]);
    Array<int,2> saved=a;
    two(&a[1],&a[2]);
    scale(y,3,&a[0]); print(a[1,1]); print(a[2,1]); print(saved[2,1]);
    Array<int> old=a[1]; two(&a[1],&b[1]); a[1,1]=91; print(old[1]); print(b[1,1]);
    a[0,1]=0; scale(y,3,&a[0]); print(a[0,1]);
}
"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(source, target, [12,24,12,22,17,12,22,24])
                self.assertEqual(actions(log, "scale"), "run run run reuse reuse run".split())
                self.assertIn("vg_slice action=save base=3 count=3", log)

    def test_layer_write_expires_its_rows(self):
        source = SCALE + """
cpu void sweep(Array<int,3> x, Array<int,3>& y) {
    for (int l=0;l<2;++l)
        for (int i=0;i<2;++i) scale(x[l,i],3,&y[l,i]);
}
cpu void main() {
    Array<int,3> x(2,2,3); Array<int,3> y(2,2,3);
    x[0,0,0]=7; x[1,0,0]=8; x[1,1,0]=9;
    sweep(x,&y);
    x[1,0,0]=4; sweep(x,&y); print(y[1,0,0]);
    x[1]=x[0]; sweep(x,&y); print(y[1,0,0]); print(y[1,1,0]);
    y[0]=y[1]; sweep(x,&y); print(y[0,0,0]);
}
"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(source, target, [12,21,0,21])
                self.assertEqual(actions(log, "scale"), "run run run run reuse reuse run reuse "
                                 "reuse reuse run run run run reuse reuse".split())

    def test_successor_window_and_snapshots(self):
        source = """
gpu void shift(Array<int>& a) {
    parallel for (int i:range(a.length())) a[i] = i==0 ? 10 : a[i-1]+3;
}
cpu void fill(Array<int>& a) {
    for (int i=0; i<a.length(); ++i) a[i]=i+1;
}
cpu Array<int> replace(Array<int>& a, Array<int> b) {
    Array<int> saved=a; a=b; return saved;
}
cpu void main() {
    Array<int,2> a(3,16385);
    a[0,0]=71; a[2,0]=72;
    fill(&a[1]); shift(&a[1]);
    Array<int> old=replace(&a[1],a[2]);
    print(old[0]); print(old[1]); print(old[16384]);
    print(a[0,0]); print(a[1,0]); print(a[1,16384]); print(a[2,0]);
}
"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(source, target, [10,4,16387,71,72,0,72])
                self.assertIn("vg_slice action=writeback base=16385 count=16385", log)

    def test_scan_levels_and_reductions(self):
        source = """
gpu void scans(Array<int> x, Array<int>& y) { y=scan(x); }
gpu int total(Array<int> x) { return sum(x); }
cpu void main() {
    Array<int,2> x(3,17000); Array<int,2> y(3,17000);
    x[1,0]=70; x[2,0]=8; x[1,129]=11; x[1,16999]=13;
    y[0,0]=91; y[2,0]=99;
    scans(x[1],&y[1]);
    print(y[1,129]); print(y[1,16999]); print(y[2,0]); print(y[0,0]);
    print(total(x[1])); print(total(x[2]));
}
"""
        for target in APPLICATIONS:
            with self.subTest(target=target):
                log = self.observe(source, target, [81,94,99,91,94,8])
                if target == "vulkan":
                    self.assertRegex(log, r"\bcopy_bytes=0\b")

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan")
    def test_layout_cache_uses_absolute_position(self):
        source = reader("across", "Array<float,2> m, int columns", "m[o,i]", "columns") + """
cpu void main() {
    Array<float,3> m(2,4,5); Array<float,2> y(3,4);
    m[1,3,2]=5; m[0,3,2]=7;
    across(m[1],5,&y); print(int(y[0,3]));
    across(m[0],5,&y); print(int(y[0,3]));
    across(m[1],5,&y); print(int(y[0,3]));
}
"""
        log = self.observe(source, "vulkan", [25,35,25], VG_LAYOUT="force", VG_REUSE="off")
        self.assertEqual(re.findall(r"VG layout action=(\w+).*? base=(\d+)", log),
                         [("made","20"), ("made","0"), ("reused","20")])

    def test_failed_sessions_do_not_publish_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app app.vg init runRow change getItem)
""")
            (root / "app.vg").write_text("""
Array<int,2> src(3,3);
Array<int,2> dst(3,3);
extern cpu void edit(in Array<int> a, out Array<int> b, int status);
gpu void gather(Array<int> x, int k, Array<int>& y) {
    parallel for (int i:range(y.length())) y[i]=x[i+k];
}
cpu void init() { src[0,0]=31; src[1,0]=41; src[2,0]=51; }
cpu void runRow(int row, int k) { gather(src[row],k,&dst[row]); }
cpu void change(int i, int j, int status) { edit(src[i],src[j],status); }
cpu int getItem(int i) { return src[i,0]; }
""")
            (root / "main.cpp").write_text(r"""
#include "vg_module.hpp"
extern "C" int32_t vg_ext_edit(vg_context*, const int32_t* x, int32_t n, int32_t* y, int32_t m, int32_t status) {
    if (n!=3 || m!=3) return 9;
    y[0] = x[0]+1;
    return status;
}
int main(int, char** argv) {
    vg::run({.device=argv[1]}, [](vg::Module& a) {
        auto expect = [](const char* code, auto call) {
            try { call(); }
            catch (const std::exception& e) {
                if (std::string(e.what()).find(code) == std::string::npos) throw;
                return;
            }
            throw std::runtime_error(code);
        };
        a.init();
        a.runRow(1,0); a.runRow(1,0);
        for (int i : {0,1}) {
            for (int j=0; j<2; ++j)
                expect("index 3, length 3", [&] { a.runRow(i,1); });
        }
        a.runRow(1,0); a.runRow(1,0);
        expect("E0302", [&] { a.change(1,1,0); });
        expect("E0301", [&] { a.change(1,2,3); });
        if (a.getItem(2)!=51) throw std::runtime_error("committed a failed call");
        a.change(1,2,0);
        if (a.getItem(2)!=42 || a.getItem(1)!=41 || a.getItem(0)!=31) throw std::runtime_error("offset");
    });
}
""")
            for target in APPLICATIONS:
                with self.subTest(target=target):
                    out = root / target
                    tools.cmake(root, out, "app", f"-DVG_TARGET={target}", f"-DVG_COMPILER={tools.VG}")
                    p = subprocess.run([out / ("app" + tools.EXE), DEVICE or ""], capture_output=True,
                                       text=True, env=dict(os.environ, VG_TRACE="1"))
                    self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                    self.assertNotRegex(p.stdout + p.stderr, "SYNC-HAZARD|VUID-|Validation Error")
                    self.assertEqual(actions(p.stderr, "gather"), "run reuse run run run run run reuse".split(), p.stderr)
