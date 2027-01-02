from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .differential import observe
from .programs import products


PRODUCT = """
gpu void update(Array<float,2> a, Array<float,2> b, Array<float,2>& c, int depth) {
    parallel for (int j, int r : range(c.length(1),c.length(0))) {
        float acc = 0;
        for (int t=0; t<depth; ++t) acc += a[r,t] * b[t,j];
        c[r,j] += acc;
    }
}
cpu void run(int width, int depth) {
    Array<float,2> a(3,5);
    Array<float,2> b(5,width);
    Array<float,2> c(3,width);
    for (int i=0; i<3; ++i) {
        for (int k=0; k<5; ++k) a[i,k] = float(i+2*k);
        for (int j=0; j<width; ++j) c[i,j] = -3;
    }
    for (int k=0; k<5; ++k)
        for (int j=0; j<width; ++j) b[k,j] = float(3*k-j);
    update(a,b,&c,depth);
    for (int i=0; i<3; ++i) for (int j=0; j<width; ++j) print(c[i,j]);
}
"""

NEIGHBORS = """
gpu void advance(Array<float,2> forcing, Array<float,2>& grid) {
    parallel for (int x, int y : range(grid.length(1),grid.length(0))) {
        float a = x>0 ? grid[y,x-1] : 1;
        float b = x+1<grid.length(1) ? grid[y,x+1] : 2;
        float c = y>0 ? grid[y-1,x] : 3;
        float d = y+1<grid.length(0) ? grid[y+1,x] : 4;
        grid[y,x] = a+b+c+d+forcing[y,x];
    }
}
cpu void run(int h, int w, int steps) {
    Array<float,2> src(h,w);
    Array<float,2> dst(h,w);
    src[0,0] = 5;
    dst[0,0] = 7;
    SAVE
    for (int k=0; k<steps; ++k) advance(src,&dst);
    for (int i=0; i<h; ++i) for (int j=0; j<w; ++j) print(dst[i,j]);
    CHECK
}
"""


def stencil(h, w, steps):
    grid = [[0] * w for _ in range(h)]
    grid[0][0] = 7
    for _ in range(steps):
        grid = [[(grid[y][x-1] if x else 1) + (grid[y][x+1] if x+1 < w else 2)
                 + (grid[y-1][x] if y else 3) + (grid[y+1][x] if y+1 < h else 4)
                 + (5 if x == y == 0 else 0) for x in range(w)] for y in range(h)]
    return sum(grid, [])


class NativeScheduleTest(unittest.TestCase):
    def test_vector_steps(self):
        source = """gpu void advance(Array<vec3,2> src, Array<vec3,2>& grid) {
    parallel for (int y, int x : range(grid.length(0), grid.length(1)))
        grid[y,x] = (x > 0 ? grid[y,x-1] : src[y,x]) + src[y,x];
}
cpu void main() {
    Array<vec3,2> src(513,529);
    Array<vec3,2> grid(513,529);
    grid[512,525] = vec3(3,4,5);
    src[512,528] = vec3(6,7,8);
    for (int i=0; i<3; ++i) advance(src,&grid);
    print(grid[512,528].x); print(grid[512,528].y); print(grid[512,528].z);
}"""
        with patch.dict(os.environ, VG_TRACE="1"), tempfile.TemporaryDirectory() as folder:
            with redirect_stdout(io.StringIO()) as output:
                tools.render(source, Path(folder), target="native")
        log = output.getvalue()
        self.assertIn("vg_steps rows=513 cols=529 steps=3", log)
        self.assertEqual(re.findall(r"(?m)^\d+$", log), ["9", "11", "13"])

    def test_vector_rows(self):
        source = """Array<vec3,2> a(513,529); Array<vec3,2> b(513,529);
gpu void run(vec3 v) {
    parallel for (int y,int x : range(513,529)) a[y,x] = vec3(y,x,y+x);
    parallel for (int y,int x : range(513,529)) b[y,x] = a[y,x] + v;
}
cpu void main() {
    run(vec3(1,2,3));
    int bad = 0;
    for (int y=0;y<513;++y) for (int x=0;x<529;++x) {
        vec3 p = b[y,x];
        if (p.x != y+1 || p.y != x+2 || p.z != y+x+3) bad += 1;
    }
    print(bad);
}"""
        for single in (False, True):
            with self.subTest(single), patch.dict(os.environ, VG_TRACE="1"), tempfile.TemporaryDirectory() as folder:
                if single:
                    os.environ["VG_THREADS"] = "1"
                with redirect_stdout(io.StringIO()) as output:
                    tools.render(source, Path(folder), target="native", fuse=False)
                log = output.getvalue()
                self.assertIn("vg_rows rows=513 cols=529", log)
                self.assertEqual(re.findall(r"(?m)^\d+$", log), ["0"])

    def callback(self, source, suffix):
        host = products(source, target="native").host
        match = re.search(r'define internal void @"rows\d+\.swap\.' + suffix + r'"[^}]*?\n\{(.*?)\n\}', host, re.S)
        self.assertIsNotNone(match)
        self.assertNotIn("call ", match[1])
        self.assertNotIn("sdiv ", match[1])
        self.assertIn('call void %"vg_rows"', host)
        return host

    def test_independent_accumulators_and_tail(self):
        cases = [(3, 2), (4, 5), (11, 5), (6, 0)]
        source = PRODUCT + "cpu void main() {" + "".join(f"run({w},{d});" for w, d in cases) + "}"
        self.callback(source, "four")
        expected = [-3 + sum((i+2*k)*(3*k-j) for k in range(d))
                    for w, d in cases for i in range(3) for j in range(w)]
        self.assertEqual(observe(source, "native", {}), (expected, None))

    def test_interior_and_boundaries(self):
        cases = [(1, 1, 0), (1, 8, 2), (5, 1, 3), (4, 2, 2), (5, 9, 3), (7, 5, 4)]
        main = "cpu void main() {" + "".join(f"run({h},{w},{n});" for h, w, n in cases) + "}"
        for shared in (False, True):
            source = NEIGHBORS.replace("SAVE", "Array<float,2> old = dst;" if shared else "")
            source = source.replace("CHECK", "print(old[0,0]);" if shared else "") + main
            self.callback(source, "interior")
            expected = sum((stencil(*case) + ([7] if shared else []) for case in cases), [])
            self.assertEqual(observe(source, "native", {}), (expected, None))

    def test_repeated_dispatch_guards(self):
        source = NEIGHBORS.split("cpu void run")[0] + """
        cpu void twice(Array<float,2>& field, Array<float,2> input) {
            for (int i=0; i<2; ++i) advance(input,&field);
        }
        cpu void main() {
            Array<float,2> src(513,529);
            Array<float,2> dst(513,529);
            dst[0,0] = 7;
            for (int i=0; i<0; ++i) advance(src,&dst);
            for (int i=0; i<4; ++i) advance(src,&dst);
            print(dst[0,0]);
            Array<float,2> old = dst;
            for (int i=0; i<3; ++i) advance(src,&dst);
            print(old[0,0]);
            for (int i=0; i<2; ++i) advance(dst,&dst);
            print(dst[0,0]);
            twice(&src,dst);
            print(src[0,0]);
        }
        """
        expected, error = observe(source, "native", {"reference": True})
        self.assertIsNone(error)
        self.assertEqual(expected[0], expected[1])
        with patch.dict(os.environ, VG_TRACE="1"), tempfile.TemporaryDirectory() as folder:
            with redirect_stdout(io.StringIO()) as output:
                tools.render(source, Path(folder), target="native")
            host = (Path(folder) / "app.ll").read_text(encoding="utf8")
            self.assertEqual(host.count('define internal void @"steps'), 1)
            # Both dispatch paths capture two dimensions per array once, including the guards.
            for function in ("advance", "twice"):
                body = host.split(f'define internal void @"fn.{function}"', 1)[1].split("\n}", 1)[0]
                self.assertEqual(body.count('call i32 %"vg_axis"'), 4, function)
        log = output.getvalue()
        self.assertEqual(re.findall(r"vg_steps rows=513 cols=529 steps=(\d+)", log), ["4", "2"])
        self.assertEqual(log.count("vg_rows rows=513 cols=529"), 5)
        self.assertEqual([float(line) for line in log.splitlines() if re.fullmatch(r"[0-9.e+]+", line)], expected)
