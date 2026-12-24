"""Arrays with two and three axes: values, shapes and required errors."""
from pathlib import Path
import tempfile
import unittest

from .differential import check, generate_shapes
from .reference import evaluate
from .test_app import APPLICATIONS, build, run

GRID = """
cpu Array<int,2> grid(int h, int w) {
    Array<int,2> p(h,w);
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) p[y,x] = 10*y+x;
    return p;
}
cpu void show(Array<int,2> p) {
    for (int y=0; y<p.length(0); ++y) for (int x=0; x<p.length(1); ++x) print(p[y,x]);
}
"""
# RANGE and BODY see two grids of the same shape and two host integers.
STEP = GRID + """
gpu void step(Array<int,2> src, Array<int,2>& dst, int a, int b) {
    parallel for (int y, int x : range(RANGE)) { BODY }
}
cpu void main() {
    Array<int,2> p = grid(SIZE);
    step(p,&p,ARGS);
    show(p);
}
"""
CUBE = """
gpu void step(Array<int,3> src, Array<int,3>& dst, int a, int b, int c) {
    parallel for (int z, int y, int x : range(src.length(0),src.length(1),src.length(2)))
        dst[z,y,x] = src[z+a,y+b,x+c]+1;
}
cpu void main() {
    Array<int,3> p(2,3,4); Array<int,3> q(2,3,4);
    p[1,2,3] = 7; p[1,0,2] = 5;
    step(p,&q,ARGS);
    print(q[1,2,3]); print(q[1,0,2]); print(q[0,2,3]); print(q.length()); print(q.length(1));
}
"""
RELAX = """
gpu void relax(Array<float,2>& p) {
    parallel for (int y, int x : range(p.length(0), p.length(1))) {
        float s = 0.0;
        if (x > 0) s += p[y,x-1];
        if (x+1 < p.length(1)) s += p[y,x+1];
        if (y > 0) s += p[y-1,x];
        if (y+1 < p.length(0)) s += p[y+1,x];
        p[y,x] = s*0.25;
    }
}
cpu void main() {
    Array<float,2> p(5,7);
    for (int y=0; y<5; ++y) for (int x=0; x<7; ++x) p[y,x] = float(10*y+x);
    relax(&p);
    print(p[0,0]); print(p[0,3]); print(p[0,6]); print(p[2,3]); print(p[4,0]); print(p[4,6]);
}
"""
MULTIPLY = """
gpu void multiply(Array<float,2> a, Array<float,2> b, Array<float,2>& c, int rows, int use) {
    parallel for (int row, int col : range(rows, c.length(1))) {
        float value = 0.0;
        if (use > 0) for (int k = 0; k < a.length(1); ++k) value += a[row,k]*b[k,col];
        c[row,col] = value;
    }
}
cpu void run(int ah, int aw, int bh, int bw, int rows, int use) {
    Array<float,2> a(ah,aw); Array<float,2> b(bh,bw); Array<float,2> c(3,6);
    for (int y=0; y<ah; ++y) for (int x=0; x<aw; ++x) a[y,x] = float(y+x);
    for (int y=0; y<bh; ++y) for (int x=0; x<bw; ++x) b[y,x] = float(y*x);
    c[2,0] = 9.0;
    multiply(a,b,&c,rows,use);
    print(c[0,1]); print(c[1,2]); print(c[2,5]); print(c[2,0]);
}
cpu void main() { run(ARGS); }
"""
CELLS = """
struct Cell { int a; int b; };
gpu void step(Array<Cell,2>& c) {
    parallel for (int y, int x : range(c.length(0),c.length(1))) if (x > 0) c[y,x].a = c[y,x-1].b;
}
cpu void main() {
    Array<Cell,2> c(2,2);
    for (int y=0; y<2; ++y) for (int x=0; x<2; ++x) { c[y,x].a = 5; c[y,x].b = 10*y+x; }
    c[1,1].b += 3;
    step(&c);
    print(c[0,1].a); print(c[1,0].a); print(c[1,1].a); print(c[1,1].b);
}
"""
GATHER = GRID + """
gpu void gather(Array<int,2> p, Array<int> row, Array<int> col, Array<int>& dst) {
    parallel for (int i : range(dst.length())) dst[i] = p[row[i],col[i]];
}
cpu void main() {
    Array<int> row(3); Array<int> col(3); Array<int> dst(3);
    row[0] = 2; row[2] = 1; col[0] = 3; col[1] = LAST;
    gather(grid(3,4),row,col,&dst);
    print(dst[0]); print(dst[1]); print(dst[2]);
}
"""
TRANSPOSE = GRID + """
gpu void transpose(Array<int,2> p, Array<int,2>& t) {
    parallel for (int y, int x : range(p.length(0),p.length(1))) t[x,y] = p[y,x];
}
cpu void main() { Array<int,2> t(3,2); transpose(grid(2,3),&t); show(t); }
"""
# Every source is replaced before its next use, except where a copy still reads it.
REPLACED = """
struct Field { Array<int> v; };
gpu void bump(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0),p.length(1))) p[y,x] += 1;
}
Array<int> data(4);
cpu void update(Array<int>& a) {
    Array<int,2> p = reshape(a,2,2);
    bump(&p);
    a = flatten(p);
}
cpu void observed(Array<int>& a) {
    Array<int,2> p = reshape(a,2,2);
    bump(&p);
    print(a[0]);
    a = flatten(p);
}
cpu void main() {
    Array<int> a(4);
    Array<int> old = a;
    for (int i=0; i<3; ++i) update(&a);
    observed(&a);
    print(a[3]); print(old[3]);
    Array<int,2> p = reshape(data,2,2);
    bump(&p);
    print(data[0]);
    data = flatten(p);
    Field f = Field{a};
    p = reshape(f.v,2,2);
    bump(&p);
    Field g = f;
    f.v = flatten(p);
    print(data[0]); print(f.v[1]); print(g.v[1]);
}
"""
# One axis is not the element count, also after a global takes another shape.
AXES = GRID + """
Array<int,2> board(2,3);
Array<int,2> thin(1,8);
Array<int> s(6);
Array<int> q(6);
int total = 0;
gpu void ones(Array<int>& a, int v) { parallel for (int i : range(a.length())) a[i] = v; }
gpu void partial() {
    parallel for (int i : range(board.length(0))) q[i] = s[i]*2;
    total = sum(q);
}
gpu void backwards() { parallel for (int y : range(board.length(0))) q[board.length(0)-1-y] = y; }
gpu void once() { parallel for (int y : range(thin.length(0))) q[0] = y+7; }
gpu void guarded() { parallel for (int i : range(8)) if (i < thin.length(0)) q[1] = i+9; }
gpu void columns(int dx) {
    parallel for (int y, int x : range(board.length(0),board.length(1))) board[y,x] += 1;
    parallel for (int y, int x : range(4,5)) if (x == 0) board[y,x+dx] = y;
}
cpu int update(Array<int>& a, int n) {
    Array<int> b = a;
    ones(&b,5);
    if (n > 0) return 1;
    a = b;
    return 0;
}
cpu void main() {
    ones(&s,1); ones(&q,100);
    partial(); print(total); print(q[1]); print(q[2]);
    backwards(); print(q[0]); print(q[1]);
    once(); guarded(); print(q[0]); print(q[1]);
    print(update(&s,1)); print(s[0]); print(update(&s,0)); print(s[0]);
    board = grid(4,5);
    ones(&q,0);
    backwards(); print(q[3]);
    columns(DX); print(board[3,4]); print(board[2,1]);
}
"""
VALUES = GRID + """
struct Field { Array<int,2> v; int n; };
gpu void erase(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0),p.length(1))) p[y,x] = 0;
}
cpu Field make(int h) { return Field{grid(h,2),h}; }
cpu void main() {
    Array<int,2> p = grid(2,3);
    Array<int,2> old = p;
    p = grid(3,1);
    print(old.length(0)); print(old.length(1)); print(p.length(0)); print(p.length(1)); print(p.length());
    print(old[1,2]); print(p[2,0]);
    Field f = make(3);
    Field g = f;
    f.v = old;
    erase(&f.v);
    print(f.v.length(0)); print(f.v.length(1)); print(g.v.length(0)); print(g.v[2,1]); print(f.v[1,2]); print(old[1,1]);
    Array<int> line = flatten(old);
    old = reshape(line,3,2);
    old[2,1] = 99;
    Array<int,3> cube = reshape(line,1,3,2);
    print(line.length()); print(line[3]); print(line[5]);
    print(old.length(0)); print(old[1,1]); print(old[2,0]); print(cube[0,2,1]); print(cube.length(2));
    Array<int,1> same = line;
    print(same[4]);
}
"""
FILTERED = """
Array<int> data(130);
Array<int> kept;
gpu bool positive(int x) { return x > 0; }
gpu void trim() { kept = filter(data,positive); }
cpu void main() {
    data[77] = LIVE;
    trim();
    Array<int,2> p = reshape(kept,SIZE);
    print(p[0,0]); print(p.length());
}
"""
POKE = GRID + """
cpu void poke(Array<int,2>& p, int y, int x) { BODY print(8); }
cpu void main() { Array<int,2> p = grid(3,4); poke(&p,ARGS); }
"""
STREAMS = GRID + """
int total = 0; int top = 0; int both = 0;
gpu int twice(int x, int k) { return x*2+k; }
gpu int less(int x, int y) { return x-y; }
gpu Array<int,2> scaled(Array<int,2> a) { return map(a,twice,1); }
gpu void pair(Array<int,2> a, Array<int,2> b, Array<int,2>& dst) { dst = map(a,b,less); }
gpu void product(Array<int,2> a, Array<int,2> b) { both = dot(a,b); }
gpu void reduce(Array<int,2> a) { total = sum(a); top = max(a); }
cpu void main() { BODY }
"""


def step(body, size="2,3", args="0,0", span="src.length(0),src.length(1)"):
    return STEP.replace("RANGE", span).replace("BODY", body).replace("SIZE", size).replace("ARGS", args)


COPY = "dst[y,x] = src[y+a,x+b];"
PROGRAMS = {
    "row": (step("dst[y,x] = src[y,x]+x;", "1,5"), [0, 2, 4, 6, 8]),
    "column": (step("dst[y,x] = src[y,x]+y;", "5,1"), [0, 11, 22, 33, 44]),
    "single": (step("dst[y,x] = src[y,x]+3;", "1,1"), [3]),
    "cube": (CUBE.replace("ARGS", "0,0,0"), [8, 6, 1, 24, 3]),
    "empty": (step("dst[y+9,x] = 1;", args="0,7", span="a,b"), [0, 1, 2, 10, 11, 12]),
    "empty inner": (step("dst[y+9,x] = 1;", args="7,0", span="a,b"), [0, 1, 2, 10, 11, 12]),
    "relax": (RELAX, [2.75, 4.75, 5.25, 23.0, 17.75, 20.25]),
    "multiply": (MULTIPLY.replace("ARGS", "3,4,4,6,3,1"), [14.0, 40.0, 130.0, 0.0]),
    "multiply empty": (MULTIPLY.replace("ARGS", "2,4,3,5,0,1"), [0.0, 0.0, 0.0, 9.0]),
    "multiply unused": (MULTIPLY.replace("ARGS", "2,4,3,5,3,0"), [0.0, 0.0, 0.0, 0.0]),
    "guard": (step("if (x > 0) dst[y,x] = src[y,x-1];"), [0, 0, 1, 10, 10, 11]),
    "guard subscript": (step("dst[y,x] = src[y, x > 0 ? x-1 : 0]+1;"), [1, 1, 2, 11, 11, 12]),
    "guard local": (step("int left = x > 0 ? x-1 : 0; dst[y,x] = src[y,left]+2;"), [2, 2, 3, 12, 12, 13]),
    "gather": (GATHER.replace("LAST", "1"), [23, 1, 10]),
    "neighbour": (step("if (x > 0) dst[y,x] = dst[y,x-1]*2;"), [0, 0, 2, 10, 20, 22]),
    "own write": (step("dst[y,x] += 1; dst[y,x] *= 2;"), [2, 4, 6, 22, 24, 26]),
    "conditional": (step("if (x > y) dst[y,x] = dst[x-1,y];"), [0, 0, 10, 10, 11, 11]),
    "fields": (CELLS, [0, 5, 10, 14]),
    "reversed": (step("dst[y,x] = src[y,2-x];"), [2, 1, 0, 12, 11, 10]),
    "two columns": (step("dst[y,2*x] = 10*y+x; dst[y,2*x+1] = 10*y+x+5;", "2,6", span="2,3"),
                    [0, 5, 1, 6, 2, 7, 10, 15, 11, 16, 12, 17]),
    "transpose": (TRANSPOSE, [0, 10, 1, 11, 2, 12]),
    "partial": (step("if (x < dst.length(1)) dst[y,x] = 100;", "3,4", "2,6", "a,b"), [100]*8 + [20, 21, 22, 23]),
    "values": (VALUES, [2, 3, 3, 1, 3, 12, 20, 2, 3, 3, 21, 0, 11, 6, 10, 12, 3, 10, 11, 12, 2, 11]),
    "axes": (AXES.replace("DX", "1"), [404, 2, 100, 1, 0, 7, 9, 1, 1, 0, 5, 0, 35, 2]),
    "replaced": (REPLACED, [3, 4, 0, 0, 1, 5, 4]),
    "filtered": (FILTERED.replace("LIVE", "5").replace("SIZE", "1,1"), [5, 1]),
    "streams": (STREAMS.replace("BODY", """Array<int,2> a = grid(2,3);
    Array<int,2> b = scaled(a); show(b); print(b.length(1));
    Array<int,2> d(2,3); pair(b,a,&d); show(d);
    product(a,a); reduce(a); print(both); print(total); print(top);"""),
                [1, 3, 5, 21, 23, 25, 3, 1, 2, 3, 11, 12, 13, 370, 36, 12]),
}
FAULTS = {
    "negative": (step(COPY, args="0,-1", span="a,b"), "E0202"),
    "negative first": (step(COPY, args="-1,0", span="a,b"), "E0202"),
    "multiply a rows": (MULTIPLY.replace("ARGS", "2,4,4,6,3,1"), "E0201"),
    "multiply b rows": (MULTIPLY.replace("ARGS", "3,4,3,6,3,1"), "E0201"),
    "multiply b columns": (MULTIPLY.replace("ARGS", "3,4,4,5,3,1"), "E0201"),
    "gather": (GATHER.replace("LAST", "4"), "E0201"),
    "rebound columns": (AXES.replace("DX", "5").replace("print(", "ignore(") + "cpu void ignore(int x) {}", "E0201"),
    "same column": (step("dst[y,0] = x;"), "E0203"),
    "overlap": (step("dst[y,x] = 1; dst[y,x+1] = 2;", "2,4", span="2,3"), "E0203"),
    "zero axis": (GRID + "cpu void main() { grid(0,3); }", "E0202"),
    "negative axis": (GRID + "cpu void main() { grid(3,-1); }", "E0202"),
    "negative axes": (GRID + "cpu void main() { grid(-2,-3); }", "E0202"),
    "borrowed reshape": (STREAMS.replace("BODY", """Array<int,2> a = grid(2,3);
    pair(a,a,&reshape(flatten(a),2,3));"""), "E0103"),
    "filtered capacity": (FILTERED.replace("LIVE", "5").replace("SIZE", "13,10"), "E0202"),
    "filtered empty": (FILTERED.replace("LIVE", "0").replace("SIZE", "1,1"), "E0202"),
    "reshape count": (POKE.replace("BODY", "p = reshape(flatten(p),y,x);").replace("ARGS", "5,2"), "E0202"),
    "reshape sign": (POKE.replace("BODY", "p = reshape(flatten(p),y,x);").replace("ARGS", "-3,-4"), "E0202"),
    "map shapes": (STREAMS.replace("BODY", "Array<int,2> d(2,6); pair(grid(2,6),grid(3,4),&d); show(d);"), "E0202"),
    "dot shapes": (STREAMS.replace("BODY", "product(grid(2,6),grid(3,4)); print(both);"), "E0202"),
}
for offset in ("-1,0", "1,0", "0,-1", "0,1"):
    FAULTS["write " + offset] = step("dst[y+a,x+b] = 1;", "3,4", offset), "E0201"
FAULTS["cpu read"] = POKE.replace("BODY", "print(p[y,x]);").replace("ARGS", "0,4"), "E0201"
for at in ("-1,0", "3,0", "1,-1", "1,4"):
    FAULTS["cpu write " + at] = POKE.replace("BODY", "p[y,x] += 1;").replace("ARGS", at), "E0201"
for offset in ("-1,0,0", "1,0,0", "0,-1,0", "0,1,0", "0,0,-1", "0,0,1"):
    FAULTS["cube " + offset] = CUBE.replace("ARGS", offset), "E0201"


class ShapesTest(unittest.TestCase):
    def compare(self, programs, *vulkan):
        # Only Vulkan has unchecked variants. Its reference mode always runs the checks.
        for target in APPLICATIONS:
            for options in ({}, *vulkan) if target == "vulkan" else ({},):
                for name, source in programs:
                    with self.subTest(name, target=target, options=options):
                        check("shape " + name, source, target, options)

    def test_values(self):
        for name, (source, expected) in PROGRAMS.items():
            with self.subTest(name):
                self.assertEqual(evaluate(source), (expected, None))
        self.compare([(name, source) for name, (source, _) in PROGRAMS.items()],
                     {"fuse": False}, {"reference": True})

    def test_faults(self):
        for name, (source, code) in FAULTS.items():
            with self.subTest(name):
                self.assertEqual(evaluate(source), ([], code))
        self.compare([(name, source) for name, (source, _) in FAULTS.items()], {"reference": True})

    def test_generated_programs(self):
        self.compare([(f"seed{seed}", generate_shapes(seed)) for seed in range(8)], {"reference": True})

    def test_native_function_and_fault_text(self):
        source = """
extern cpu int transpose(in Array<int,2> a, inout Array<int,2> b);
gpu void shift(Array<int,2>& a, int dx) {
    parallel for (int y, int x : range(a.length(0),a.length(1)))
        if (y == 3) if (x == 0) a[y,x+dx] = 1;
}
cpu void main() {
    Array<int,2> a(2,4);
    Array<int,2> b(4,2);
    a[1,3] = 7;
    b[0,0] = 5;
    print(transpose(a,b));
    print(b[3,1]); print(b[0,0]);
    shift(&b,1);
    print(b[3,1]);
    shift(&b,-1);
    print(b[0,0]);
}
"""
        native = """
#include "vg_native.h"
int32_t vg_ext_transpose(vg_context* c, const int32_t* a, int32_t h, int32_t w,
                         int32_t* b, int32_t m, int32_t n, int32_t* r) {
    if (h!=n || w!=m) return vg_error(c, "bad shape");
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) b[x*n+y] += a[y*w+x];
    *r = 100*h+w;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, hooks = root/"grid.vg", root/"hooks.c"
            path.write_text(source)
            hooks.write_text(native)
            for target in APPLICATIONS:
                with self.subTest(target=target):
                    result = run(build(root, path, target, "--native", hooks), target)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual([s for s in result.stdout.splitlines() if s.isdigit()], ["204", "7", "5", "1"])
                    self.assertIn("(index [3, -1], shape [4, 2], axis 1)", result.stderr)
                    self.assertIn("grid.vg:5:33 in shift()", result.stderr)
                    self.assertIn("iteration (3, 0)", result.stderr)
