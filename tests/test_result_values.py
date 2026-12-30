"""A complete result follows the output value, including through ordinary CPU calls."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .gpu import APPLICATIONS, DEVICE, STORAGE


SCALE = """gpu void scale(Array<int> x, int gain, Array<int>& y) {
    parallel for (int i : range(x.length())) y[i] = x[i] * gain;
}
"""


def actions(log, name):
    return re.findall(rf"vg_result producer={name} action=(\w+)", log)


class ResultValueTest(unittest.TestCase):
    def check(self, source, expected, name, decisions, targets=APPLICATIONS):
        logs = []
        for target in targets:
            for option in ("off", ""):
                with self.subTest(target=target, reuse=option), tempfile.TemporaryDirectory() as tmp, \
                        patch.dict(os.environ, VG_REUSE=option, VG_TRACE="1"), redirect_stdout(io.StringIO()) as output:
                    tools.render(source, Path(tmp), DEVICE or "", target=target, storage=STORAGE, fuse=False)
                    log = output.getvalue()
                    self.assertEqual([int(x) for x in re.findall(r"(?m)^-?\d+$", log)], expected, log)
                    self.assertEqual(actions(log, name), [] if option == "off" else decisions, log)
                    if target == "vulkan":
                        launches = re.findall(rf"VG launch .*? function={name} ", log)
                        self.assertEqual(len(launches), len(decisions) if option == "off" else decisions.count("run"), log)
                    if option != "off":
                        logs.append(log)
        return logs

    def test_values_at_one_call_site(self):
        source = SCALE + """
cpu void apply(Array<int> x, int k, Array<int>& y) { scale(x,k,&y); print(y[0]); }
cpu void main() {
    Array<int> a = {2,4}; Array<int> b = {7,8}; Array<int> y(2); Array<int> z(2);
    apply(a,3,&y); apply(a,3,&y); apply(b,3,&z); apply(a,3,&y);
    Array<int> saved = y;
    scale(a,3,&saved); print(saved[0]);
    apply(a,5,&y); print(saved[0]);
    apply(a,3,&z);
    y = saved; apply(a,3,&y);
    y[0] = 0; apply(a,3,&y);
    Array<int> old = a;
    a[0] = 9; apply(a,3,&y); apply(old,3,&saved);
    apply(a,3,&a); apply(a,3,&a);
}"""
        self.check(source, [6,6,21,6,6,10,6,6,6,6,27,6,27,81], "scale",
                   "run reuse run reuse reuse run run reuse run run reuse run run".split())

    def test_mixed_outputs_require_the_same_production(self):
        source = """gpu void pair(Array<int> a, Array<int>& b, Array<int>& c) {
    parallel for (int i : range(a.length())) { b[i]=a[i]+1; c[i]=a[i]+2; }
}
cpu void main() {
    Array<int> x={5,6}; Array<int> b(2); Array<int> c(2); Array<int> d(2); Array<int> e(2);
    pair(x,&b,&c); pair(x,&d,&e); pair(x,&b,&e); pair(x,&b,&e);
    pair(x,&e,&b); print(e[1]); print(b[1]);
    b[1]=0; pair(x,&e,&b); print(b[1]); print(c[1]); print(d[1]);
}"""
        self.check(source, [7,8,8,8,7], "pair", "run run run reuse run run".split())

    def test_actuals_are_evaluated_once_and_captures_are_current(self):
        source = """int offset=2; int calls=0;
cpu int tick() { calls+=1; return 3; }
gpu void calc(Array<int> x, int k, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = x[i]*k+offset;
}
cpu void main() {
    Array<int> x = {10,11}; Array<int> y(2);
    calc(x,tick(),&y); calc(x,tick(),&y); print(y[0]);
    offset=4; calc(x,tick(),&y); calc(x,tick(),&y); print(y[1]); print(calls);
}"""
        self.check(source, [32,37,4], "calc", ["run","reuse"]*2)

    @unittest.skipUnless("vulkan" in APPLICATIONS, "native keeps floating-point operations")
    def test_signed_zero_uses_the_scalar_bits(self):
        source = """gpu void calc(Array<int> x, float k, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = x[i]+(k==0.0 ? 1 : 2);
}
cpu void main() {
    Array<int> x = {10,11}; Array<int> y(2);
    calc(x,0.0,&y); calc(x,0.0,&y); calc(x,-0.0,&y); calc(x,-0.0,&y); print(y[1]);
}"""
        self.check(source, [12], "calc", ["run","reuse"]*2, ("vulkan",))

    def test_short_write_and_fresh_storage(self):
        source = SCALE + """
cpu void main() {
    Array<int> a = {3,5}; Array<int> b = {9,9,9};
    scale(a,2,&b); scale(a,2,&b); print(b[1]); print(b[2]);
    for (int i=0; i<100; ++i) {
        Array<int> tmp(2);
        scale(a,2,&tmp); scale(a,2,&tmp); print(tmp[1]);
    }
}"""
        for log in self.check(source, [10,9] + [10]*100, "scale", ["run"]*2 + ["run","reuse"]*100):
            self.assertEqual(log.count("coverage=unknown"), 2)
            self.assertEqual(re.findall(r"vg_result producer=scale .*? live=(\d+)", log),
                             ["0"]*2 + ["0","1"]*100)

    def test_old_output_is_an_input(self):
        source = SCALE + """
gpu void relax(Array<int> x, Array<int>& p) {
    parallel for (int i : range(p.length())) p[i] += x[i];
}
cpu void main() {
    Array<int> x = {3,5}; Array<int> p(2); Array<int> y(2);
    for (int step=0; step<20; ++step) {
        relax(x,&p); scale(p,2,&y); scale(p,2,&y); print(y[1]);
    }
}"""
        self.check(source, list(range(10, 201, 10)), "scale", ["run","reuse"]*20)

    def test_live_length_without_element_dependency(self):
        source = """
Array<int> data = {1,2,3};
Array<int> selected;
gpu bool keep(int x, int n) { return x <= n; }
gpu void choose(int n) { selected = filter(data, keep, n); }
gpu void add(Array<int> x, Array<int> z, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = x[i]+z.length();
}
cpu void main() {
    Array<int> x = {10,11}; Array<int> y(2);
    choose(2); add(x,selected,&y); print(y[0]);
    selected[0]=7; add(x,selected,&y); print(y[1]);
    Array<int> saved=selected; print(saved[0]); add(x,saved,&y);
    choose(0); add(x,selected,&y); print(y[0]);
    add(x,selected,&y); print(y[1]);
    add(x,saved,&y); print(y[0]);
}"""
        self.check(source, [12,13,7,10,11,12], "add", "run reuse reuse run reuse run".split())

    def test_sessions_spans_external_writes_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25)
project(client LANGUAGES CXX)
add_subdirectory("{tools.HERE.as_posix()}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app app.vg gather alter)
""")
            (root / "app.vg").write_text("""
extern cpu void edit(inout Array<int> data);
cpu void alter(Array<int>& data) { edit(data); }
gpu void gather(Array<int> x, int k, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = x[i+k];
}
""")
            (root / "main.cpp").write_text(r"""
#include "vg_module.hpp"
extern "C" int32_t vg_ext_edit(vg_context*, int32_t* data, int32_t n) {
    if (n) data[0] += 10;
    return 0;
}
int main(int, char** argv) {
    vg::run({.device=argv[1]}, [&](vg::Module& a) {
        std::vector<int> host{1,2};
        auto x = a.array(host), y = a.array<int>(2);
        a.gather(x,0,y);
        vg::run({.device=argv[1]}, [&](vg::Module& b) {
            auto u = b.array(host), v = b.array<int>(2);
            b.gather(u,0,v); b.gather(u,0,v);
            std::cout << "other " << b.values(v)[0] << "\n";
        });
        a.gather(x,0,y);
        a.alter(y); a.gather(x,0,y);
        std::cout << "restored " << a.values(y)[0] << "\n";
        a.alter(x); a.gather(x,0,y);
        std::cout << "changed " << a.values(y)[0] << "\n";
        a.gather(host,0,y); host[0] = 8; a.gather(host,0,y);
        std::cout << "span " << a.values(y)[0] << "\n";
        for (int i = 0; i < 2; ++i) {
            try { a.gather(x,1,y); }
            catch (const std::exception& e) {
                if (std::string(e.what()).find("VG E0201") == std::string::npos) throw;
                std::cout << "expected failure\n";
            }
        }
        a.gather(x,0,y); a.gather(x,0,y);
        std::cout << "recovered " << a.values(y)[0] << "\n";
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
                    self.assertIn("other 1\nrestored 1\nchanged 11\nspan 8\nexpected failure\nexpected failure\n"
                                  "recovered 11\n", p.stdout)
                    self.assertEqual(actions(p.stderr, "gather"),
                                     "run run reuse reuse run run run run run run run reuse".split(), p.stderr)
