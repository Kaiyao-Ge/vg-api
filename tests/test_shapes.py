"""Arrays with two and three axes: values, shapes and required errors."""
from pathlib import Path
import re
import tempfile
import unittest

from .cases import each
from .differential import check, generate_shapes, launched, observe
from .programs import parse, products
from .reference import evaluate
from .shaders import calls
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
# RANGE and BODY can use two grids of the same shape and two host integers.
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
# The length of an axis is not the element count, also after a global takes another shape.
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
# A CPU assignment gives a global another length, which the host reads at each launch.
REBOUND = """
Array<int> data(4);
Array<int> kept;
Array<int> a(1);
Array<int,2> p(1,1);
int t = 0;
DECL
gpu bool positive(int x) { return x > 0; }
gpu int inc(int x) { return x+1; }
gpu void trim() { kept = filter(data,positive); }
gpu void run() { BODY }
cpu void main() {
    Array<int,2> c(2,2);
    data[0] = 5; data[2] = 2; c[0,0] = 5;
    trim();
    a = data; p = c;
    SET
    run();
    PRINT
}
"""


def rebound(decl, body, show="", then=""):
    return REBOUND.replace("DECL", decl).replace("BODY", body).replace("PRINT", show).replace("SET", then)


# A filter reads the current value of its source, which may have another length after an assignment.
REFILTER = {
    "shorter": "Array<int> d(3); d[2] = 7; a = d;",
    "longer": "Array<int> d(300); d[1] = 3; d[299] = 7; a = d;",
    "filtered": "a = kept;",
    "empty": "wipe(); a = none;",
    "saved": "run(); Array<int> old = b; Array<int> d(3); d[2] = 7; a = d;",
}
REFILTER_DECL = """Array<int> b(400);
Array<int> none;
Array<int> seen(400);
gpu bool never(int x) { return x < 0; }
gpu bool large(int x) { return x > 3; }
gpu void wipe() { none = filter(data,never); }
gpu void pick(Array<int> q, Array<int>& r) { r = filter(q,large); }
"""
SWAP = """
Array<int> data(8);
Array<int> x;
Array<int> y;
gpu bool above(int v, int k) { return v > k; }
gpu void init() { x = filter(data,above,0); y = filter(data,above,2); }
gpu void step(int k) { y = filter(x,above,k); }
cpu void main() {
    for (int i=0; i<8; ++i) data[i] = i-3;
    init();
    for (int k=0; k<4; ++k) { step(k); Array<int> s = x; x = y; y = s; print(x.length()); }
    print(x[0]);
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
POKE = launched(GRID + """
cpu void poke(Array<int,2>& p, int y, int x) { BODY print(8); }
cpu void main() { Array<int,2> p = grid(3,4); poke(&p,ARGS); }
""")
CREATE = launched(GRID + "cpu void main() { grid(ARGS); }")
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
EDITED = """
Array<int> w(1);
Array<int,2> p(4,2);
gpu void run() {
    parallel for (int y, int x : range(2,w[0])) {
        if (y == 0) if (x == 0) w[0] = 1;
        p[y,x] += 1+10*y+x;
    }
}
cpu void main() { w[0] = 2; run(); print(p[0,1]); print(p[1,1]); print(w[0]); }
"""
FORWARD = """
Array<int> w(1);
gpu void fill(Array<int,2>& a, int h, int n) {
    parallel for (int y, int x : range(h,n)) a[y,x] = x+1;
}
gpu void run(Array<int,2>& a) { fill(&a,ARGS); }
cpu void main() { Array<int,2> a(2,3); w[0] = 3; run(&a); print(a[1,2]); }
"""
LENGTH = """
Array<int> a(2);
Array<int,2> b(2,3);
gpu void fill(int h) { parallel for (int y, int x : range(h,3)) b[y,x] = x; }
gpu void run() { fill(a.length()); }
cpu void main() { run(); print(b[1,2]); }
"""
# The capacity of the filtered array exceeds the target, but its actual length fits.
SMALLER = """
Array<int> big(8);
Array<int> small(2);
Array<int> kept;
gpu bool keep(int v) { return v > 0; }
gpu void fill(Array<int>& d, int m) { parallel for (int i : range(m)) d[i] = i+m; }
gpu void run() { kept = filter(big,keep); fill(&small,kept.length()); }
cpu void main() { big[3] = 1; big[5] = 1; run(); print(small[0]); print(small[1]); }
"""
COUNTED = """
Array<int> w(3);
Array<int,2> g(2,3);
gpu void fill(Array<int>& d, int n) { parallel for (int i : range(n)) d[i] = i+1; }
gpu void run(Array<int>& d, int k) { BODY }
cpu void main() {
    Array<int> d(4);
    w[1] = 3; w[2] = -1; g[1,2] = 2;
    run(&d,K);
    for (int i=0; i<4; ++i) print(d[i]);
}
"""
SHRUNK = """
Array<int> kept;
Array<int> b(4);
gpu bool positive(int x) { return x > 0; }
gpu void trim(Array<int> src, Array<int>& dst, int n) {
    dst = filter(src,positive);
    parallel for (RANGE) b[i] = 5;
}
gpu void run(Array<int> src) { kept = src; trim(src,&kept,kept.length()); }
cpu void main() { Array<int> a(4); a[2] = 7; run(a); print(kept.length()); print(b[3]); }
"""
BOX = """
gpu void fill(Array<int,3>& a, int d, int h, int w) {
    parallel for (int z, int y, int x : range(d,h,w)) a[z,y,x] = x;
}
cpu void main() { Array<int,3> a(1,1,1); a[0,0,0] = 7; fill(&a,ARGS); print(a[0,0,0]); }
"""

CHOSEN = """
cpu Array<int> other() { print(1); Array<int> p(4); return p; }
cpu Array<int> id(Array<int> p) { return p; }
cpu void main() {
    Array<int> a(4);
    int k = 1;
    Array<int,2> b = reshape(k == 1 ? a : other(),2,2);
    b[0,0] = 9; print(a[0]);
    Array<int> c = flatten(k == 0 ? b : reshape(other(),2,2));
    a[1] = 5;
    Array<int> d = id(k == 0 ? other() : a);
    a[1] = 6; print(d[1]); print(c[0]);
    c = id(k == 0 ? a : other());
    c[0] = 9; print(a[0]);
    d = flatten(k == 1 ? b : reshape(a,2,2));
    d[0] = 2; b[0,0] = 3; print(d[0]);
}
"""
# Both structs share their names with types inside the compiler.
NAMES = """
struct index { int x; float y; };
struct depth { int x; };
Array<index> r(6);
Array<int,2> q(2,3);
gpu index twice(index v) { return index{v.x*2,v.y}; }
gpu void run() {
    parallel for (int y, int x : range(2,3)) {
        index v = {y*10+x,0.5};
        depth d = {r.length()};
        r[y*3+x] = twice(v);
        q[y,x] = d.x;
    }
}
cpu void main() {
    run();
    index p = r[5];
    depth d = {7};
    print(p.x); print(p.y); print(q[1,2]); print(d.x);
}
"""


def step(body, size="2,3", args="0,0", span="src.length(0),src.length(1)"):
    return STEP.replace("RANGE", span).replace("BODY", body).replace("SIZE", size).replace("ARGS", args)


def counted(span, k=1):
    body = span if ";" in span else f"parallel for ({span}) d[i] = i+1;"
    return COUNTED.replace("BODY", body).replace("K", str(k))


# The same statements run in a kernel and in a CPU function.
JUMPS = """
    int s = 0;
    for (int j=0; j<10; ++j) {
        if (j == k) continue;
        else if (j > k+4) break;
        else s += j;
        if (j%2 == 0) { s *= 2; } else {
            s -= 1;
            for (int m=0; m<9; ++m) { if (m > j) break; if (m != 2) continue; s += 10; }
        }
    }
    int n = 0;
    while (!(n > 20)) { ++n; if (n < k) continue; s += n; if (n > 2*k && s > 0) break; }
"""
BITS = """
    int x = 37*k-100; int y = k-3;
    int s = (x%7) + 100*(x%-7) + (y < 0 || y > 0 ? 10000*(x%(y == 0 ? 1 : y)) : 5);
    int n = (x & 60 | y ^ 5) + (~x << 3 >> 1) + (x >> k) + (1 << k+20) + (1+2<<3 & 28 ^ 5 | 64);
    if (!(x > 0) && (x & 1) == 1) n = -n;
"""
SAME = """
Array<int> a(6); Array<int> b(6);
gpu void run() { parallel for (int k : range(a.length())) { BODY a[k] = s; b[k] = n; } }
cpu void host(int k) { BODY print(s); print(n); }
cpu void main() { run(); for (int k=0; k<6; ++k) { print(a[k]); print(b[k]); host(k); } }
"""
# Neither side may read outside a, whether or not the compiler can prove it.
LAZY = """
Array<int> a(5); Array<int> b(5);
gpu void run(int d) {
    parallel for (int i : range(a.length())) {
        int s = 0;
        if (i > 0 && a[i-1] > 2) s += 1;
        if (i == 0 || a[i-1] > 2) s += 10;
        if (!(i+1 >= a.length() || a[i+1] == 9)) s += 100; else s += 200;
        if (i+d < a.length() && i+d >= 0 && a[i+d] != 1) { s += 1000*a[i+d]; }
        if (i < 2) s += a[i+3]*10000; else s += a[i-2]*20000;
        b[i] = s;
    }
}
cpu void main() {
    a[0] = 3; a[1] = 1; a[2] = 4; a[3] = 9; a[4] = 5;
    run(-2); for (int i=0; i<5; ++i) print(b[i]);
    for (int i=0; i<6; ++i) if (i < 5 && a[i] > 3) print(i); else if (i == 5 || a[i] == 3) print(-i); else print(100);
}
"""
# The step stores to an array, so it becomes a guarded statement.
STEPS = """
Array<int> key(3); Array<int> a(3); Array<int> b(3);
gpu void run(Array<int>& a) {
    parallel for (int i : range(b.length())) {
        for (int j=0; j<9; a[key[i]] += 10) {
            ++j;
            if (j%2 == i%2) continue;
            else if (j > 5) break;
            b[i] += j;
        }
        int j = 0;
        while (a[key[i]] > 3) { a[key[i]] /= 2; if (j == i) { ++j; continue; } if (j > 3) { break; } j += 2; }
        if (i == 1) b[i] += 1000*j; else { b[i] += 2000*j; a[key[i]] += 1; }
    }
}
cpu void main() {
    for (int i=0; i<3; ++i) { key[i] = 2-i; a[i] = i; }
    run(&a);
    for (int i=0; i<3; ++i) { print(a[i]); print(b[i]); }
}
"""
LEAVE = """
struct State { Array<int> data; int count; };
cpu State add(State s, int x) {
    Array<int> next(s.count+1);
    for (int i=0; i<s.count; ++i) next[i] = s.data[i];
    next[s.count] = x;
    return State{next,s.count+1};
}
cpu State first() { Array<int> data(1); return State{data,0}; }
cpu Array<int> two(int x) { Array<int> a(2); a[0] = x; a[1] = x+1; return a; }
cpu int sign(int x) { if (x > 0) return 1; else if (x < 0) { return -1; } else return 0; }
cpu int find(Array<int> a, int x) {
    for (int i=0; i<a.length(); ++i) { Array<int> b = a; b[i] -= x; if (b[i] != 0) continue; return i; }
    return -1;
}
cpu void main() {
    int total = 0;
    for (State s = first(); s.count < 6; s = add(s,s.count*s.count)) {
        Array<int> t = two(s.count);
        if (s.count == 2) continue;
        else { Array<int> u = two(s.count*10); if (u[1] > 40) break; total += u[1]; }
        total += t[1]*100+s.data[0];
    }
    print(total);
    Array<int> a = two(5); Array<int> b(2); int turns = 0;
    while (1 == 1) { b = a; if (turns == 2) break; ++turns; a = two(turns); }
    b[0] = 9; print(a[0]); print(b[0]); print(b[1]);
    if (turns == 2) a = two(7); else b = two(8);
    print(a[0]+10*b[0]);
    print(find(a,8)); print(find(a,1)); print(sign(-3)+10*sign(4)+100*sign(0));
}
"""
MATHS = """
    float x = 0.4*k+0.3; float y = 1.7-0.9*k;
    float s = sin(x)+2.0*cos(y)+3.0*tan(0.3*x)+4.0*atan(y)+5.0*atan(y,x)+6.0*atan(y,-x);
    float n = 10.0*log(x)+pow(x,1.5)+clamp(y,-1.0,0.5);
"""
COPY = "dst[y,x] = src[y+a,x+b];"


def chosen(axes, j, h):
    """A count that the host computes, although it needs a condition."""
    names = ", ".join(f"int {n}" for n, _ in zip("ik", axes.split(",")))
    return f"""Array<int> b(4);
gpu int total() {{ return sum(b); }}
gpu void go(int j) {{ int h = {h}; parallel for ({names} : range({axes})) b[{'i*2+k' if ',' in axes else 'i'}] = h; }}
cpu void main() {{ go({j}); print(b[0]); print(b[1]); }}"""


PROGRAMS = {
    "row": (step("dst[y,x] = src[y,x]+x;", "1,5"), [0, 2, 4, 6, 8]),
    "column": (step("dst[y,x] = src[y,x]+y;", "5,1"), [0, 11, 22, 33, 44]),
    "single": (step("dst[y,x] = src[y,x]+3;", "1,1"), [3]),
    "cube": (CUBE.replace("ARGS", "0,0,0"), [8, 6, 1, 24, 3]),
    "empty": (step("dst[y+9,x] = 1;", args="0,7", span="a,b"), [0, 1, 2, 10, 11, 12]),
    "empty inner": (step("dst[y+9,x] = 1;", args="7,0", span="a,b"), [0, 1, 2, 10, 11, 12]),
    "empty literal": (step("dst[y+9,x] = 1;", span="0,1"), [0, 1, 2, 10, 11, 12]),
    "relax": (RELAX, [2.75, 4.75, 5.25, 23.0, 17.75, 20.25]),
    "multiply": (MULTIPLY.replace("ARGS", "3,4,4,6,3,1"), [14.0, 40.0, 130.0, 0.0]),
    "multiply empty": (MULTIPLY.replace("ARGS", "2,4,3,5,0,1"), [0.0, 0.0, 0.0, 9.0]),
    "multiply unused": (MULTIPLY.replace("ARGS", "2,4,3,5,3,0"), [0.0, 0.0, 0.0, 0.0]),
    "guard": (step("if (x > 0) dst[y,x] = src[y,x-1];"), [0, 0, 1, 10, 10, 11]),
    "guard subscript": (step("dst[y,x] = src[y, x > 0 ? x-1 : 0]+1;"), [1, 1, 2, 11, 11, 12]),
    "guard local": (step("int left = x > 0 ? x-1 : 0; dst[y,x] = src[y,left]+2;"), [2, 2, 3, 12, 12, 13]),
    "gather": (GATHER.replace("LAST", "1"), [23, 1, 10]),
    "limits": (step("int row = clamp(y+a,0,src.length(0)-1); dst[y,x] = src[row,max(min(x+b,src.length(1)-1),0)]+1;",
                    args="1,0-1"), [11, 11, 12, 11, 11, 12]),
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
    "forward": (FORWARD.replace("ARGS", "a.length(0),a.length(1)"), [3]),
    "forward length": (LENGTH, [2]),
    "filter into smaller": (SMALLER, [2, 3]),
    "counted": (counted("int i : range(w[k])"), [1, 2, 3, 0]),
    "counted twice": (counted("int i : range(w[w[k]-2])"), [1, 2, 3, 0]),
    "counted empty": (counted("int i : range(w[k])", 0), [0, 0, 0, 0]),
    "counted grid": (counted("int i : range(g[k,k+1])"), [1, 2, 0, 0]),
    "counted forward": (counted("fill(&d,w[k]);"), [1, 2, 3, 0]),
    "shrunk": (SHRUNK.replace("RANGE", "int i : range(n)"), [1, 5]),
    "box": (BOX.replace("ARGS", "1,1,1"), [0]),
    "streams": (STREAMS.replace("BODY", """Array<int,2> a = grid(2,3);
    Array<int,2> b = scaled(a); show(b); print(b.length(1));
    Array<int,2> d(2,3); pair(b,a,&d); show(d);
    product(a,a); reduce(a); print(both); print(total); print(top);"""),
                [1, 3, 5, 21, 23, 25, 3, 1, 2, 3, 11, 12, 13, 370, 36, 12]),
    "chosen": (launched(CHOSEN), [0, 1, 5, 0, 1, 0, 2]),
    "type names": (NAMES, [24, 0.5, 6, 7]),
    "rebound copy": (rebound("Array<int,2> q(2,2);", "q = p;", "print(q[0,0]);"), [5]),
    "rebound map": (rebound("Array<int,2> q(2,2);", "q = map(p,inc);", "print(q[0,0]); print(q[1,1]);"), [6, 1]),
    "rebound line": (rebound("Array<int> b(4);", "b = map(a,inc);", "print(b[0]); print(b[3]);"), [6, 1]),
    "rebound shorter": (rebound("Array<int> w(4); Array<int> b(3);",
                                "parallel for (int i : range(w.length())) b[i] = i+1;",
                                "print(b[1]); print(b[2]);", "Array<int> two(2); w = two;"), [2, 0]),
    "rebound range": (rebound("Array<int,2> q(4,2);", """
    parallel for (int y, int x : range(p.length(),2)) q[y,x] = 10*y+x;""", "print(q[3,1]);"), [31]),
    "rebound sum": (rebound("Array<int> w(1);", "t = sum(w);", "print(t);",
                            "Array<int> many(1000); many[0] = 1; many[999] = 2; w = many;"), [3]),
    "rebound swap": (SWAP, [4, 3, 2, 1, 4]),
}
for zero in ("50000,50000,0", "50000,0,50000", "0,50000,50000"):
    PROGRAMS["box " + zero] = BOX.replace("ARGS", zero), [7]
for name, expected in {"shorter": [1, 7, 7, 1], "longer": [2, 3, 10, 1], "filtered": [2, 5, 7, 1],
                       "empty": [0, 0, 0], "saved": [1, 7, 7, 1]}.items():
    show = "print(b.length());" + " print(b[0]);" * (name != "empty")
    PROGRAMS["refilter " + name] = (rebound(
        REFILTER_DECL, "b = filter(a,positive); t = sum(filter(a,positive)); seen = filter(a,large);",
        show + " print(t); print(seen.length());", REFILTER[name]), expected)
PROGRAMS["refilter parameter"] = (rebound(
    REFILTER_DECL, "t = sum(a);", "pick(a,&b); print(b[0]); pick(kept,&b); print(b[0]);", REFILTER["shorter"]), [7, 5])
PROGRAMS |= {
    "jumps": (SAME.replace("BODY", JUMPS),
             [x for pair in ((41, 1), (60, 3), (118, 5), (113, 7), (231, 9), (306, 11))
              for x in pair*2]),
    "bits": (SAME.replace("BODY", BITS),
             [x for pair in ((-10202, 1048961), (-10000, -2097456), (-505, 4194488), (409, 8388667),
                              (606, 16777168), (10101, 33554206))
              for x in pair*2]),
    "lazy": (LAZY, [90110, 50111, 63200, 20111, 84211, 0, 100, 2, 3, 4, -5]),
    "steps": (STEPS, [4, 10009, 6, 4006, 4, 10009]),
    "leave": (launched(LEAVE), [743, 2, 9, 3, 97, 1, -1, 9]),
}
# Vulkan needs every axis before the launch.
for axes in ("h", "h,2"):
    for j, expected in ((0, [1, int("," in axes)]), (2, [2,2])):
        # The arm that is not taken may divide by zero.
        PROGRAMS[f"chosen {axes} for {j}"] = chosen(axes, j, "j > 0 ? 4/j : 1"), expected
PROGRAMS["chosen by a length"] = chosen("h,2", 0, "b.length() > 3 && j < 1 ? 2 : 1"), [2,2]
PROGRAMS["chosen by a device scalar"] = chosen("h,2", "total()", "j > 3 ? 2 : 1"), [1,1]
CPU_PROGRAMS = {
    "edited axis": (EDITED, [2, 12, 1]),
    "shrunk axis": (SHRUNK.replace("RANGE", "int i, int j : range(n,1)"), [1, 5]),
    "counted rows": (counted("int i, int j : range(w[k],1)"), [1, 2, 3, 0]),
    "counted columns": (counted("int j, int i : range(1,w[k])"), [1, 2, 3, 0]),
    "forward element": (FORWARD.replace("ARGS", "a.length(0),w[0]"), [3]),
}
PROGRAMS["return anywhere"] = """
Array<int> a(9); Array<int> b(9);
gpu int find(int k) {
    for (int j = 0; j < 9; ++j) {
        if (a[j] == k) return j;
        if (j == 6) break;
    }
    return -1;
}
gpu void run() { parallel for (int i : range(9)) b[i] = i%2 == 0 ? find(i) : 10*find(i); }
cpu void main() {
    for (int i = 0; i < 9; ++i) a[i] = 8-i;
    run();
    for (int i = 0; i < 9; ++i) print(b[i]);
}
""", [-1, -10, 6, 50, 4, 30, 2, 10, 0]

FAULTS = {
    "box": (BOX.replace("ARGS", "50000,50000,1"), "E0202"),
    "rebound dot": (rebound("Array<int,2> q(1,4);", "t = dot(p,q);"), "E0202"),
    "rebound dot second": (rebound("Array<int,2> q(1,4);", "t = dot(q,p);"), "E0202"),
    "rebound dot line": (rebound("Array<int> b(3);", "t = dot(a,b);"), "E0202"),
    "rebound dot filtered": (rebound("Array<int> b(4);", "t = dot(a,b);", then="a = kept;"), "E0202"),
    "negative": (step(COPY, args="0,-1", span="a,b"), "E0202"),
    "negative first": (step(COPY, args="-1,0", span="a,b"), "E0202"),
    "negative literal": (step(COPY, span="0,-1"), "E0202"),
    "multiply a rows": (MULTIPLY.replace("ARGS", "2,4,4,6,3,1"), "E0201"),
    "multiply b rows": (MULTIPLY.replace("ARGS", "3,4,3,6,3,1"), "E0201"),
    "multiply b columns": (MULTIPLY.replace("ARGS", "3,4,4,5,3,1"), "E0201"),
    "gather": (GATHER.replace("LAST", "4"), "E0201"),
    "rebound columns": (AXES.replace("DX", "5").replace("print(", "ignore(") + "cpu void ignore(int x) {}", "E0201"),
    "same column": (step("dst[y,0] = x;"), "E0203"),
    "overlap": (step("dst[y,x] = 1; dst[y,x+1] = 2;", "2,4", span="2,3"), "E0203"),
    "zero axis": (CREATE.replace("ARGS", "0,3"), "E0202"),
    "negative axis": (CREATE.replace("ARGS", "3,-1"), "E0202"),
    "negative axes": (CREATE.replace("ARGS", "-2,-3"), "E0202"),
    "borrowed reshape": (STREAMS.replace("BODY", """Array<int,2> a = grid(2,3);
    pair(a,a,&reshape(flatten(a),2,3));"""), "E0103"),
    "filtered capacity": (FILTERED.replace("LIVE", "5").replace("SIZE", "13,10"), "E0202"),
    "filtered empty": (FILTERED.replace("LIVE", "0").replace("SIZE", "1,1"), "E0202"),
    "reshape count": (POKE.replace("BODY", "p = reshape(flatten(p),y,x);").replace("ARGS", "5,2"), "E0202"),
    "reshape sign": (POKE.replace("BODY", "p = reshape(flatten(p),y,x);").replace("ARGS", "-3,-4"), "E0202"),
    "map shapes": (STREAMS.replace("BODY", "Array<int,2> d(2,6); pair(grid(2,6),grid(3,4),&d); show(d);"), "E0202"),
    "dot shapes": (STREAMS.replace("BODY", "product(grid(2,6),grid(3,4)); print(both);"), "E0202"),
}
for k in (-1, 3):
    FAULTS[f"counted {k}"] = counted("int i : range(w[k])", k), "E0201"
    FAULTS[f"counted forward {k}"] = counted("fill(&d,w[k]);", k), "E0201"
for name, body in {
        "else": "if (i > 0) s = 1; else s = a[i-1];",
        "else if": "if (i > 5) s = 1; else if (i < 4) s = 2; else s = a[i+1];",
        "or": "if (i > 0 || a[i-1] > 0) s = 1;", "and": "if (i >= 0 && a[i-1] > 0) s = 1;",
        "not": "if (!(i < 5)) s = 1; else s = a[i+1];",
        "late break": "for (int j=0; j<9; ++j) { if (a[j] == 7) break; }",
        "late continue": "for (int j=0; j<9; ++j) { if (j < 6) continue; s = a[j]; }"}.items():
    FAULTS["taken " + name] = LAZY.replace("int s = 0;", "int s = 0; " + body), "E0201"
FAULTS["conflict in else"] = LAZY.replace("b[i] = s;", "if (i < 3) b[i] = s; else b[4] = s;"), "E0203"
FAULTS["conflict before break"] = LAZY.replace("b[i] = s;",
    "while (1 == 1) { if (i > 2) b[i-i/4] = s; break; }"), "E0203"
FAULTS["chosen negative"] = chosen("h,2", 5, "j > 3 ? -2 : 1"), "E0202"
FAULTS["chosen negative, one axis"] = chosen("h", 5, "j > 3 ? -2 : 1"), "E0202"
FAULTS["chosen too many"] = chosen("h,100000", 5, "j > 3 ? 100000 : 1"), "E0202"
FAULTS["counted negative"] = counted("int i : range(w[k])", 2), "E0202"
FAULTS["counted grid row"] = counted("int i : range(g[k,k+1])", 2), "E0201"
CPU_FAULTS = {f"counted {span} {k}": (counted(span, k), code)
              for span in ("int i, int j : range(w[k],2)", "int j, int i : range(2,w[k])")
              for k, code in ((-1, "E0201"), (3, "E0201"), (2, "E0202"))}
for offset in ("-1,0", "1,0", "0,-1", "0,1"):
    FAULTS["write " + offset] = step("dst[y+a,x+b] = 1;", "3,4", offset), "E0201"
for body in ("min(x-1,2)", "max(x+1,0)", "clamp(x,a,b)"):
    FAULTS[body] = step(f"dst[y,x] = src[y,{body}];", args="0-1,0-1"), "E0201"
for body in ("clamp(x+j,0,2)", "clamp(x+j,a,1)"):
    FAULTS["counter " + body] = step(f"for (int j=0; j<2; ++j) dst[y,x] = src[y,{body}+j*(1-a)];",
                                     args="0-1,0"), "E0201"
FAULTS["changed limit"] = step("int k = x; int p = clamp(k,0,2); k += 9; dst[y,x] = src[y,min(k,p+k)];"), "E0201"
FAULTS["limits of nothing"] = """Array<int> all = {1,2};
Array<int> none(2);
Array<int> out(2);
gpu bool never(int x) { return x > 9; }
gpu void run() {
    none = filter(all,never);
    parallel for (int i : range(2)) out[i] = none[clamp(i,0,none.length()-1)];
}
cpu void main() { run(); print(out[0]); }
""", "E0201"
FAULTS["cpu read"] = POKE.replace("BODY", "print(p[y,x]);").replace("ARGS", "0,4"), "E0201"
for at in ("-1,0", "3,0", "1,-1", "1,4"):
    FAULTS["cpu write " + at] = POKE.replace("BODY", "p[y,x] += 1;").replace("ARGS", at), "E0201"
for offset in ("-1,0,0", "1,0,0", "0,-1,0", "0,1,0", "0,0,-1", "0,0,1"):
    FAULTS["cube " + offset] = CUBE.replace("ARGS", offset), "E0201"


# Each destination is too short for the current source. Its size is inferred before "more" has one.
TOO_SHORT = {
    "both": (rebound("Array<int> b(1);", "b = map(a,inc);", then="Array<int> three(3); b = three;"),),
    "capacity": (rebound("Array<int> b;", "b = map(kept,inc);",
                         then="int n = 8; Array<int> more(n); kept = more;"),),
    "filter": (rebound("Array<int> b(4);", "b = filter(a,positive);", then="Array<int> more(8); a = more;"),),
    "count": (rebound("Array<int> b(4);", "b = filter(a,positive);", "print(b.length());",
                      "Array<int> more(8); a = more;"),),
}


class ShapesTest(unittest.TestCase):
    def compare(self, name, source, *vulkan):
        # Only Vulkan has unchecked variants. Its reference mode always runs the checks.
        for target in APPLICATIONS:
            for options in ({}, *vulkan) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    check("shape " + name, source, target, options)

    @each(PROGRAMS)
    def test_values(self, name, source, expected):
        self.assertEqual(evaluate(source), (expected, None))
        self.compare(name, source, {"fuse": False}, {"reference": True})

    @each(FAULTS)
    def test_faults(self, name, source, code):
        self.assertEqual(evaluate(source), ([], code))
        self.compare(name, source, {"reference": True})

    def test_loop_variables(self):
        for loop, column, message in (("int i, int i : range(2)", 26, "Loop variable i is repeated"),
                                      ("int i, int j, int i : range(2,3)", 33, "Loop variable i is repeated"),
                                      ("int i, int j : range(2)", 37, "range expects one length for each"),
                                      ("int i : range(2.5)", 32, "range expects an integer value")):
            with self.subTest(loop), self.assertRaisesRegex(ValueError, f"E0101 .*:2:{column} in run.*{message}"):
                parse(f"gpu void run() {{\nparallel for ({loop}) int k = 0;\n}}\ncpu void main() {{ run(); }}")

    def test_reference_keeps_proven_checks(self):
        for body, *expected in (("dst[y,x] = 1;", 0, 1), ("if (x > 0) dst[y,x] = dst[y,x-1];", 0, 2),
                                ("if (x == 0) dst[y,x] = 1; else dst[y,x] = dst[y,x-1];", 0, 3),
                                ("if (x > 0 && dst[y,x-1] > 0) dst[y,x] = 1;", 0, 2),
                                ("if (x == 0 || y < 0 || dst[y,x-1] > 0) dst[y,x] = 1;", 0, 2),
                                ("if (!(x == 0 || y < 0)) dst[y,x] = dst[y,x-1];", 0, 2),
                                ("dst[y,x] = dst[clamp(y-1,0,dst.length(0)-1),min(x+1,dst.length(1)-1)];", 0, 2),
                                ("dst[y,x] = dst[y,max(y,x)];", 1, 0, 2),
                                ("for (int j=-1; j<2; ++j) dst[y,x] += dst[y,clamp(x+j,0,dst.length(1)-1)];", 0, 3),
                                ("for (int j=-1; j<2; ++j) dst[y,x] += dst[y,min(x+j,dst.length(1)-1)];", 1, 3),
                                ("vec2 v = vec2(1.0,1.0); if (int(v.r) == 1) { v.x = float(x*9); dst[y,int(v.r)] = 1; }", 2, 2),
                                ("for (int j=1; j<dst.length(1); ++j) dst[y,x] += dst[y,j-1];", 0, 3),
                                ("for (int j=2; j<x; ++j) dst[y,x] += dst[y,j-2] + dst[y,j+1];", 0, 4),
                                ("for (int j=1; j<x; ++j) dst[y,x] += dst[y,j-2];", 1, 3),
                                ("for (int j=0; j<x; ++j) { if (j == y) break; dst[y,x] += dst[y,j]; }", 0, 3)):
            with self.subTest(body):
                source = step(body, span="dst.length(0),dst.length(1)")
                checks = [calls(module).count("vgReport") for reference in (False, True)
                          for module in products(source, reference=reference).shaders.values()]
                self.assertEqual(checks, expected)
        host = products(step("dst[y,x] = src[y,min(x+1,2)];", span="2,3")).host
        self.assertEqual(re.findall(r"sge i64 .*, (\d)", host), ["2", "3", "2", "3"])
        source, expected = PROGRAMS["counted forward"]
        self.assertEqual(observe(source, "native", {"reference": True}), (expected, None))

    @each({name: (source, expected, None) for name, (source, expected) in CPU_PROGRAMS.items()} |
          {name: (source, [], code) for name, (source, code) in CPU_FAULTS.items()})
    def test_axes_from_elements(self, name, source, expected, code):
        self.assertEqual(evaluate(source), (expected, code))
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(source, target, {}), ([], "E0102") if target == "vulkan" else (expected, code))

    @each(TOO_SHORT)
    def test_rebound_results(self, name, source):
        for target in APPLICATIONS:
            for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    self.assertEqual(observe(source, target, options), ([], "E0202"))

    def test_device_length_axis(self):
        source = rebound("Array<int,2> q(4,2);", "parallel for (int y, int x : range(kept.length(),2)) q[y,x] = 1;")
        with self.assertRaisesRegex(ValueError, "E0102.*lengths known before the launch"):
            parse(source, target="vulkan")

    def test_maths(self):
        self.compare("maths", SAME.replace("BODY", MATHS).replace("Array<int>", "Array<float>"))

    @each({f"seed{seed}": (generate_shapes(seed),) for seed in range(8)})
    def test_generated_programs(self, name, source):
        self.compare(name, source, {"reference": True})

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

    def test_native_parameter_names(self):
        source = """
extern cpu int use(in Array<int,2> p, in Array<int> p_0);
cpu void main() {
    Array<int,2> a(2,3); Array<int> b(4);
    print(use(a,b));
}
"""
        native = """#include "vg_native.h"
int32_t vg_ext_use(vg_context* c, const int32_t* p, int32_t h, int32_t w, const int32_t* q, int32_t n, int32_t* r) {
    *r = 100*h+10*w+n;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, hooks = root/"names.vg", [root/"names.c", root/"other.cpp"]
            path.write_text(source)
            hooks[0].write_text(native)
            hooks[1].write_text('#include "vg_native.h"\n')
            result = run(build(root, path, "native", "--native", hooks[0], "--native", hooks[1]), "native")
            self.assertIn("234", result.stdout.splitlines(), result.stderr)
