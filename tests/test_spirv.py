"""Every operation a shader can use."""
from contextlib import redirect_stderr, redirect_stdout
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import demo
from compiler import codegen
from .cases import each
from .differential import mismatch, observe
from .reference import evaluate
from .shaders import calls, instructions, labels, names, opcodes, operand
from .test_shapes import PROGRAMS as SHAPES

INTEGERS = """
Array<int> a(6); Array<int> b(6);
Array<int,2> out(6,14);
gpu void run(int k) {
    parallel for (int i : range(a.length())) {
        int x = a[i]; int y = b[i];
        out[i,0] = x+y; out[i,1] = x-y; out[i,2] = x*y; out[i,3] = x/y; out[i,4] = -x/y;
        out[i,5] = -(x-k); out[i,6] = x-y-k*2/3; out[i,7] = x-(y-k)*(2+k)/3;
        out[i,8] = int(x<y)+2*int(x<=y)+4*int(x>y)+8*int(x>=y)+16*int(x==y)+32*int(x!=y);
        int z = x; z += y; z -= 3; z *= k; z /= y; ++z;
        out[i,9] = z;
        --z;
        out[i,10] = z*z;
        out[i,11] = (x < y ? x > 0 : y > 0) ? 1 : 2;
        out[i,12] = (-2147483647-1)/(k+i);
        out[i,13] = 2147483647-(k+i);
    }
}
cpu void main() {
    a[0] = -7; a[1] = 7; a[2] = -7; a[3] = 0; a[4] = 5; a[5] = -6;
    b[0] = 2; b[1] = -2; b[2] = -2; b[3] = 3; b[4] = 5; b[5] = 4;
    run(5);
    for (int i=0; i<6; ++i) for (int j=0; j<14; ++j) print(out[i,j]);
}
"""
FLOATS = """
Array<float> a(6); Array<float> b(6); Array<int> n(6);
Array<float,2> out(6,10); Array<int,2> whole(6,5);
float half = 0.5; int three = 3;
gpu void run(float s) {
    parallel for (int i : range(a.length())) {
        float x = a[i]; float y = b[i]; int k = n[i];
        out[i,0] = x+y; out[i,1] = x-y*s; out[i,2] = x/y; out[i,3] = -x*half; out[i,4] = k*x; out[i,5] = x-k;
        out[i,6] = 7/three+k/2.0; out[i,7] = k; out[i,8] = float(x<y);
        float z = x; z += y; z *= k; z -= 1; z /= s; ++z;
        out[i,9] = z;
        whole[i,0] = int(x); whole[i,1] = int(-x); whole[i,2] = int(x*y);
        whole[i,3] = int(x<y)+2*int(x<=y)+4*int(x>y)+8*int(x>=y)+16*int(x==y)+32*int(x!=y);
        whole[i,4] = int(k < x)+2*int(x < k)+4*int(float(k) == x);
    }
}
cpu void main() {
    a[0] = -2.75; a[1] = 2.75; a[2] = -0.5; a[3] = 0.0; a[4] = 3.0; a[5] = -1024.25;
    b[0] = 0.5; b[1] = -4.0; b[2] = -0.5; b[3] = 2.0; b[4] = 1.5; b[5] = -0.25;
    for (int i=0; i<6; ++i) n[i] = 2*i-5;
    run(4.0);
    for (int i=0; i<6; ++i) { for (int j=0; j<10; ++j) print(out[i,j]); for (int j=0; j<5; ++j) print(whole[i,j]); }
}
"""
# VG text and its meaning for one component of u and v, with s = 2.5, h = 0.25 and n = 3.
COMPONENTS = {
    "u+v": lambda a, b: a+b, "u-v": lambda a, b: a-b, "u*v": lambda a, b: a*b, "u/v": lambda a, b: a/b,
    "-u": lambda a, b: -a, "u*s": lambda a, b: a*2.5, "s*u": lambda a, b: 2.5*a, "u/s": lambda a, b: a/2.5,
    "s/u": lambda a, b: 2.5/a, "u+s": lambda a, b: a+2.5, "s-u": lambda a, b: 2.5-a, "u-s": lambda a, b: a-2.5,
    "n*u": lambda a, b: 3*a, "u/n": lambda a, b: a/3, "n-u": lambda a, b: 3-a, "u*2+1": lambda a, b: 2*a+1,
    "sin(u)": lambda a, b: math.sin(a), "cos(u)": lambda a, b: math.cos(a), "exp(u)": lambda a, b: math.exp(a),
    "fract(u)": lambda a, b: a-math.floor(a), "floor(u)": lambda a, b: math.floor(a), "abs(u)": lambda a, b: abs(a),
    "sqrt(abs(u))": lambda a, b: math.sqrt(abs(a)), "min(u,v)": min, "max(u,v)": max,
    "min(u,s)": lambda a, b: min(a, 2.5), "max(u,h)": lambda a, b: max(a, 0.25),
    "mix(u,v,h)": lambda a, b: 0.75*a+0.25*b, "mix(u,v,v)": lambda a, b: (1-b)*a+b*b,
    "smoothstep(u,u+abs(v),v)": lambda a, b: smooth(min(max((b-a)/abs(b), 0), 1)),
    "tan(u/s)": lambda a, b: math.tan(a/2.5), "atan(u)": lambda a, b: math.atan(a),
    "atan(v,u)": lambda a, b: math.atan2(b, a),
    "log(abs(v))": lambda a, b: math.log(abs(b)), "pow(abs(u),v)": lambda a, b: abs(a)**b,
    "clamp(u,v-1,v)": lambda a, b: min(max(a, b-1), b), "clamp(u,-h,s)": lambda a, b: min(max(a, -0.25), 2.5),
    "h > 1.0 ? u : v": lambda a, b: b, "same(u,v,n)": lambda a, b: 2*a-b,
}
U, V = (-1.25, 2.5, -4, 0.75), (0.5, -3, 2, 8)


def smooth(t):
    return t*t*(3-2*t)


def components():
    """One kernel for each of float, vec2, vec3 and vec4."""
    source, calls, expected = "Array<vec4> out(%d);\n" % len(COMPONENTS), "", []
    for width in range(1, 5):
        kind = f"vec{width}" if width > 1 else "float"
        name = "overload"[:width] + "_"
        same = "same" + str(width)
        body = "\n".join(f"        out[{i}] = vec4({', '.join([text.replace('same', same)] + ['7']*(4-width))});"
                         for i, text in enumerate(COMPONENTS))
        source += f"""
gpu {kind} {same}({kind} a, {kind} b, int n) {{
    {kind} c = a;
    if (n > 2) c += a;
    c -= b; c *= 2; c /= 2.0;
    return c;
}}
gpu void {name}(Array<{kind}> x, float s, float h, int n) {{
    parallel for (int i : range(1)) {{
        {kind} u = x[0]; {kind} v = x[1];
{body}
    }}
}}"""
        calls += f"    Array<{kind}> x{width}(2);\n" + "".join(
            f"    x{width}[{i}] = {kind}({', '.join(map(str, row[:width]))});\n" for i, row in enumerate((U, V)))
        calls += f"    {name}(x{width},2.5,0.25,3); show();\n"
        expected += [float(x) for fn in COMPONENTS.values()
                     for x in [fn(a, b) for a, b in zip(U[:width], V)] + [7]*(4-width)]
    source += """
cpu void show() {
    for (int i=0; i<out.length(); ++i) { print(out[i].x); print(out[i].y); print(out[i].z); print(out[i].w); }
}
"""
    return source + "cpu void main() {\n" + calls + "}\n", expected


# Every case yields a vec4 from the same inputs, which no compiler can fold.
INPUTS = """
Array<vec4> x(5); Array<float> y(3); Array<int> k(1); Array<vec4> out(COUNT);
HELPERS
gpu void run() {
    parallel for (int i : range(k.length())) {
        vec2 a = x[0].xy; vec2 b = x[1].xy; vec3 c = x[2].xyz; vec3 d = vec3(-3,b.x,4);
        vec4 p = x[3]; vec4 q = x[4]; float s = y[0]; float t = y[1]; float e = y[2]; int n = k[0];
        BODY
    }
}
cpu void main() {
    x[0] = vec4(3,-4,0,0); x[1] = vec4(0.5,2,0,0); x[2] = vec4(1,-2,2,0);
    x[3] = vec4(1,-2,4,-2); x[4] = vec4(0.5,3,-1,2);
    y[0] = 2.5; y[1] = -5.5; y[2] = 90; k[0] = 3;
    run();
    for (int i=0; i<out.length(); ++i) { print(out[i].x); print(out[i].y); print(out[i].z); print(out[i].w); }
}
"""


def vectors(cases, setup="", helpers=""):
    body = setup + "\n        ".join(f"out[{i}] = {text};" for i, text in enumerate(cases))
    source = INPUTS.replace("COUNT", str(len(cases))).replace("HELPERS", helpers).replace("BODY", body)
    return source, [float(x) for row in cases.values() for x in row]


GEOMETRY = vectors({
    "vec4(dot(a,b),dot(c,d),dot(p,q),dot(s,t))": (-6.5, 4, -13.5, -13.75),
    "vec4(length(a),length(c),length(p),dot(n,n-5))": (5, 3, 5, -6),
    "vec4(normalize(a),0,0)": (0.6, -0.8, 0, 0),
    "vec4(normalize(c),0)": (1/3, -2/3, 2/3, 0),
    "normalize(p)": (0.2, -0.4, 0.8, -0.4),
    "vec4(cross(c,d),length(cross(c,c)))": (-9, -10, -5.5, 0),
    "vec4(radians(e),radians(-2*e),mod(t,3.0),mod(-t,-3.0))": (math.pi/2, -math.pi, 0.5, -0.5),
    "vec4(step(s,t),step(t,s),step(s,s),mod(e,s*4))": (0, 1, 1, 0),
    "m*r": (2.5, 4, 0.25, 2),
    "transpose(m)*r": (-8, 8.5, -4.5, -4.5),
    "flip(m,n)*r": (-8, 8.5, -4.5, -4.5),
    "flip(m,-n)*r": (2.5, 4, 0.25, 2),
    "(n > 5 ? transpose(m) : m)*(r*2)": (5, 8, 0.5, 4),
    "g*r": (-8, 8.5, -4.5, -4.5),
    "m*(m*vec4(0,0,0,1))": (7.5, -27, 18, -9.5),
    "vec4(rotateY(c,e),rotateY(c,-3*e).x)": (2, -2, -1, 2),
    "ortho(vec3(0,0,2*s),c*0,vec2(2,n),1.0,11.0)*vec4(2,3,1,1)": (1, -1, 0.3, 1),
    "vec4(reflect(c,vec3(0,0.6,0.8)),reflect(a,b*0.5).x)": (1, -2.48, 1.36, 4.625),
    "vec4(pow(2.0,0.5),atan(-1.0),log(3.0),tan(0.5))": (2**0.5, -math.pi/4, math.log(3), math.tan(0.5)),
    "inverse(m)*(m*r)": (1, 2, -1, 0.5),
    # A square view of 90 degrees from z = 5 towards the origin.
    "view*vec4(2,3,3,1)": (1, -3, 11/10*(2-1), 2), "view*vec4(0,0,4,1)": (0, 0, 0, 1),
    "view*vec4(0,0,-6,1)": (0, 0, 11, 11),
}, """vec4 r = vec4(1,2,-1,0.5);
        mat4 view = perspective(vec3(0,0,2*s),c*0,radians(e),2.0,1.0,11.0);
        mat4 m = mat4(p,q,vec4(c,1),vec4(a,b));
        mat4 g = m;
        if (n > 2) g = transpose(g);
        """, "gpu mat4 flip(mat4 m, int n) { if (n > 0) return transpose(m); return m; }")
SWIZZLES = vectors({
    "vec4(a,s,n)": (3, -4, 2.5, 3), "vec4(n,c)": (3, 1, -2, 2), "vec4(s)": (2.5,)*4, "vec4(n)": (3,)*4,
    "vec4(vec3(n),vec2(s).y)": (3, 3, 3, 2.5), "vec4(vec3(a,n),1)": (3, -4, 3, 1), "vec4(a,b)": (3, -4, 0.5, 2),
    "vec4(vec4(vec2(a),vec2(b)))": (3, -4, 0.5, 2),
    "vec4(vec2(ivec2(n,-4)),vec2(ivec2(a*s)))": (3, -4, 7, -10),
    "vec4(ivec2(s,t),ivec2(n))": (2, -5, 3, 3), "vec4(s > t ? ivec2(1,n) : ivec2(n,1),0,0)": (1, 3, 0, 0),
    "vec4(c.zyx,p.w)": (2, -2, 1, -2), "vec4(c.bgr,c.t)": (2, -2, 1, -2), "p.stpq.qp.xxyy": (-2, -2, 4, 4),
    "vec4((a+b).yx,cross(c,d).zy)": (-2, 3.5, -5.5, -10), "q.wwzx*p.yxxy": (-4, 2, -1, -1),
    "vec4(vec3(p.xy,d.z).zy,(n > 0 ? c : d).xz)": (4, -2, 1, 2),
    "w": (-7.5, -6, 9, 0.5), "vec4(v,z.y)": (4, 3, 2, 7), "vec4(z,-z.yx)": (-4, 7, -7, 4),
}, """vec4 w = p; vec3 v = c; vec2 z = a;
        w.zx = a; w.y += s; w.wzy = w.yzw; w.zyx.x = 9; w.xy *= 2.0; w.rg -= b; ++w.x;
        for (int j=1; j<n; ++j) { v = v.zxy; v.y = v.y+2; }
        v = vec3(4,n,2);
        z = z.yx; z.g += n+1;
        """)
RECORDS = """
struct Item { int id; vec3 p; float w; vec2 uv; int tail; vec4 q; };
struct Small { vec2 uv; float w; };
struct Pair { vec3 p; vec3 q; int n; };
struct Lone { vec3 p; };
Small base = {vec2(1,2),3};
vec3 shift = vec3(0.5,1.5,2.5);
int last = 9;
Array<Item> items(4); Array<Item> copies(4); Array<Item> turned(4);
Array<Pair> pairs(4); Array<Lone> lone(4); Array<Small> small(4);
Array<vec3> points(4); Array<vec2> flat(4);
gpu Item bump(Item x, Small by) {
    Item y = x;
    y.id += 1;
    y.p.zx += by.uv;
    if (x.id > 2) { y.q.w = by.w; return y; }
    y.q = y.q.wzyx;
    return y;
}
gpu vec3 middle(Pair x) { return 0.5*(x.p+x.q); }
gpu Pair swapped(Pair x) { return Pair{x.q,x.p,-x.n}; }
gpu void fill(Item extra, vec3 d, int n, vec2 uv) {
    parallel for (int i : range(items.length())) {
        Item t = items[i];
        t.uv.y += 2;
        copies[i] = t;
        items[i] = bump(t,base);
        items[i].p.xz *= 2;
        items[i].uv = items[i].uv.yx;
        pairs[i] = Pair{t.p,d,t.tail};
        pairs[i].q.yz += t.uv;
        pairs[i].q.x = bump(extra,Small{uv,n}).p.z;
        lone[i] = Lone{points[i]+shift};
        small[i].w = items[i].w+last;
        flat[i].y = t.id;
    }
    parallel for (int i : range(items.length())) {
        turned[i] = i > 0 ? copies[i-1] : extra;
        pairs[i] = swapped(pairs[i]);
        lone[i].p.y = middle(pairs[i]).y;
        lone[i].p.zyx.x += 1;
        points[i].zy = flat[i]-small[i].uv;
        small[i] = i > 1 ? small[i] : Small{uv,i};
    }
    parallel for (int i : range(copies.length())) copies[i] = copies[copies.length()-1-i];
}
cpu void show(Item x) {
    print(x.id); print(x.p.x); print(x.p.y); print(x.p.z); print(x.w); print(x.uv.x); print(x.uv.y);
    print(x.tail); print(x.q.x); print(x.q.y); print(x.q.z); print(x.q.w);
}
cpu void main() {
    for (int i=0; i<4; ++i) {
        items[i] = Item{i+1,vec3(i,10,20),0.5*i,vec2(i,30),-i,vec4(1,2,3,4)};
        points[i] = vec3(i,i+1,i+2);
        small[i] = Small{vec2(5,6),7+i};
        flat[i] = vec2(40+i,0);
    }
    fill(Item{70,vec3(71,72,73),74,vec2(75,76),77,vec4(78,79,80,81)},vec3(100,200,300),11,vec2(12,13));
    show(items[0]); show(items[3]); show(copies[0]); show(copies[3]); show(turned[0]); show(turned[2]);
    for (int i=1; i<4; i += 2) {
        print(pairs[i].p.x); print(pairs[i].p.y); print(pairs[i].p.z);
        print(pairs[i].q.x); print(pairs[i].q.y); print(pairs[i].q.z); print(pairs[i].n);
        print(lone[i].p.x); print(lone[i].p.y); print(lone[i].p.z);
        print(points[i].x); print(points[i].y); print(points[i].z);
        print(small[i].uv.x); print(small[i].uv.y); print(small[i].w); print(flat[i].x); print(flat[i].y);
    }
}
"""
RECORDS_EXPECTED = [
    2, 4, 10, 42, 0, 32, 0, 0, 4, 3, 2, 1,
    5, 10, 10, 42, 1.5, 32, 3, -3, 1, 2, 3, 3,
    4, 3, 10, 20, 1.5, 3, 32, -3, 1, 2, 3, 4,
    1, 0, 10, 20, 0, 0, 32, 0, 1, 2, 3, 4,
    70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
    2, 1, 10, 20, 0.5, 1, 32, -1, 1, 2, 3, 4,
    85, 201, 332, 1, 10, 20, 1, 1.5, 105.5, 6.5, 1, -4, 36, 12, 13, 1, 41, 2,
    85, 203, 332, 3, 10, 20, 3, 3.5, 106.5, 8.5, 3, -2, 38, 5, 6, 10.5, 43, 4]
HELPERS = """
struct Pair { int a; float b; };
Array<int> table(8);
Array<int,2> out(8,6);
Array<float> real(8);
int limit = 5;
gpu int classify(int x, int y) {
    if (x > 2) {
        if (y > 3) { if (x == y) return 1; return 2; }
        if (y < 2) return 3;
        int z = x*y;
        if (z > 11) return z;
    }
    for (int i=0; i<x; ++i) if (i*i > y) return -i;
    return 9;
}
gpu bool below(int i, int n) { return i*2 < n; }
gpu int look(int i) { return i < table.length() ? table[i] : -1; }
gpu int twice(int x) { return look(x)+look(x+1); }
gpu int kind(int x) { if (x%3 == 0 && x > 0) return 3; else if (x < 0) { return -1; } else { int y = x*2; return y; } }
gpu Pair advance(Pair p, int k) {
    Pair q = p;
    q.a += k;
    if (q.a > limit) return Pair{q.a-limit,p.b};
    q.b *= 2;
    return q;
}
gpu float total(Pair p) { return p.a+p.b; }
gpu int chain(int x) { return classify(twice(x)-9,classify(x,x)); }
gpu void run(int n) {
    parallel for (int i : range(out.length(0))) {
        out[i,0] = classify(i,n-i);
        out[i,1] = twice(i);
        out[i,2] = chain(i);
        int count = 0;
        for (int j=0; below(j,look(i)); ++j) count += j+1;
        out[i,3] = count;
        int steps = 0;
        int x = i+1;
        while (classify(x,2) != 3*x-x) { x += 1; ++steps; }
        out[i,4] = steps*100+x;
        Pair p = Pair{i,i};
        Pair q = advance(p,2);
        out[i,5] = p.a*10+q.a+100*kind(i-2);
        real[i] = total(advance(q,1))-p.b;
    }
}
cpu void main() {
    for (int i=0; i<8; ++i) table[i] = 3*i-4;
    run(7);
    for (int i=0; i<8; ++i) { for (int j=0; j<6; ++j) print(out[i,j]); print(real[i]); }
}
"""
CONTROL = """
Array<int> a(9); Array<int> stop(9);
Array<int,2> out(9,7);
Array<int,2> board(3,4);
gpu void run(int n, int none) {
    parallel for (int i : range(a.length())) {
        int s = 0;
        for (int y=0; y<3; ++y) for (int x=y; x<n; x += 2) { if (x == i) s += 100; s += y*x; }
        out[i,0] = s;
        s = 1;
        for (int j=0; j<none; ++j) s = 1000;
        for (int j=5; j<i; ++j) s = s*3+j;
        out[i,1] = s;
        s = 0;
        for (int j=0; j<stop[i]; ++j) { int t = a[j]; if (t > 3) { if (t < 20) s += t; } s -= 1; }
        out[i,2] = s;
        int left = a[i]; int turns = 0;
        while (left > 0) { left = left/2; ++turns; for (int j=turns; j > 2; --j) turns += 0; }
        out[i,3] = turns;
        out[i,4] = i > 0 ? (i < 8 ? a[i-1]+a[i+1] : a[i-1]) : (n > 100 ? a[i-1] : -7);
        out[i,5] = i+2 < a.length() ? a[a[i+2] > 30 ? 0 : i+2] : i*i > 60 ? a[i-8] : 5;
        int last = i;
        for (int j=0; j<4; ++j) { if (last > 3) last -= 3; if (last < 2) last += j; }
        out[i,6] = last;
    }
    parallel for (int y, int x : range(board.length(0),board.length(1)))
        board[y,x] = (y > 0 ? board[y-1,x] : 0)+(x > 0 ? board[y,x-1] : 0)+(x+1 < 4 ? board[y,x+1] : 100);
    parallel for (int i : range(none)) a[i] = 99;
}
cpu void main() {
    for (int i=0; i<9; ++i) { a[i] = i*i-i; stop[i] = 9-i; }
    for (int y=0; y<3; ++y) for (int x=0; x<4; ++x) board[y,x] = 10*y+x;
    run(6,0);
    for (int i=0; i<9; ++i) { print(a[i]); for (int j=0; j<7; ++j) print(out[i,j]); }
    for (int y=0; y<3; ++y) for (int x=0; x<4; ++x) print(board[y,x]);
}
"""
# Conflict tables, a hashed writer table, reads of a lane's own writes and three axes.
WRITES = """
struct Cell { int a; float b; };
gpu void scatter(Array<int> key, Array<int>& dst) {
    parallel for (int i : range(key.length())) { dst[key[i]] += i+1; dst[key[i]] = dst[key[i]]*2; }
}
gpu void sparse(Array<int> key, Array<int>& dst) {
    parallel for (int i : range(key.length())) dst[key[i]] += i+1;
}
gpu void fields(Array<int> key, Array<Cell>& c) {
    parallel for (int i : range(key.length())) {
        if (i < 3) c[key[i]].b = i;
        int j = key[i];
        if (j > 1) c[j].a = c[j].a+int(c[j].b)+c[i].a;
    }
}
gpu void shift(Array<int,3>& p, int dz) {
    parallel for (int z, int y, int x : range(p.length(0),p.length(1),p.length(2))) {
        p[z,y,x] += 1;
        int before = z > 0 ? p[z-1,y,x] : 0;
        if (z+dz < p.length(0)) p[z,y,x] += p[z+dz,y,x]+before;
    }
}
gpu void rows(Array<int>& a, int w) {
    parallel for (int y : range(3)) for (int x=0; x<w; ++x) { a[y*w+x] += x; if (x > 0) a[y*w+x] += a[y*w+x-1]; }
}
cpu void main() {
    Array<int> key(5); Array<int> dst(6); Array<int> wide(40); Array<Cell> c(5);
    key[0] = 4; key[1] = 0; key[2] = 3; key[3] = 1; key[4] = 2;
    for (int i=0; i<6; ++i) dst[i] = 10*i;
    scatter(key,&dst);
    for (int i=0; i<6; ++i) print(dst[i]);
    for (int i=0; i<5; ++i) c[i] = Cell{i+1,0.5};
    fields(key,&c);
    for (int i=0; i<5; ++i) { print(c[i].a); print(c[i].b); }
    for (int i=0; i<5; ++i) key[i] = 39-10*(i-i/4*4)-i/4;
    sparse(key,&wide);
    for (int i=0; i<40; ++i) print(wide[i]);
    Array<int,3> p(2,3,4);
    for (int z=0; z<2; ++z) for (int y=0; y<3; ++y) for (int x=0; x<4; ++x) p[z,y,x] = 100*z+10*y+x;
    shift(&p,1);
    for (int z=0; z<2; ++z) for (int y=0; y<3; ++y) for (int x=0; x<4; ++x) print(p[z,y,x]);
    rows(&wide,5);
    for (int i=0; i<15; ++i) print(wide[i]);
}
"""
LENGTHS = (1, 127, 129, 16385)
FILL = """
cpu void fill(Array<int>& a, Array<float>& x, Array<float>& y) {
    for (int i=0; i<a.length(); ++i) { a[i] = i-300*(i/300)-400; x[i] = 0.5*a[i]; y[i] = i/4096-1; }
}
"""
# Global arrays fix the number of passes, parameters choose it for each call.
REDUCE = FILL + """
int isum = 0; int imax = 0; int idot = 0;
float fsum = 0.0; float fmax = 0.0; float fdot = 0.0;
cpu void show() { print(isum); print(imax); print(idot); print(fsum); print(fmax); print(fdot); }
gpu void reduce(Array<int> a, Array<float> x, Array<float> y) {
    isum = sum(a); imax = max(a); idot = dot(a,a); fsum = sum(x); fmax = max(x); fdot = dot(x,y);
}
""" + "".join(f"""
Array<int> a{n}({n}); Array<float> x{n}({n}); Array<float> y{n}({n});
gpu void reduce{n}() {{
    isum = sum(a{n}); imax = max(a{n}); idot = dot(a{n},a{n});
    fsum = sum(x{n}); fmax = max(x{n}); fdot = dot(x{n},y{n});
}}""" for n in LENGTHS) + "\ncpu void main() {\n" + "".join(f"""
    fill(&a{n},&x{n},&y{n});
    reduce{n}(); show(); reduce(a{n},x{n},y{n}); show();""" for n in LENGTHS) + "\n}\n"
SCAN = FILL + """
gpu void prefix(Array<int> a, Array<float> x, Array<int>& s, Array<float>& t) { s = scan(a); t = scan(x); }
cpu void show(Array<int> s, Array<float> t) {
    int i = 0;
    while (i < s.length()) { print(s[i]); print(t[i]); i += i == 0 ? 126 : i < 130 ? 1 : 1251; }
    print(s[s.length()-1]); print(t[t.length()-1]);
}
""" + "".join(f"""
Array<int> a{n}({n}); Array<float> x{n}({n}); Array<float> y{n}({n});
Array<int> s{n}({n}); Array<float> t{n}({n});
gpu void prefix{n}() {{ s{n} = scan(a{n}); t{n} = scan(x{n}); }}""" for n in LENGTHS) + """
cpu void main() {""" + "".join(f"""
    fill(&a{n},&x{n},&y{n});
    prefix{n}(); show(s{n},t{n});
    prefix(a{n},x{n},&s{n},&t{n}); show(s{n},t{n});""" for n in LENGTHS) + "\n}\n"
# Lengths known only to the device, including zero, and one passed on as a loop count.
FILTER = """
Array<int> data(300); Array<int> kept; Array<int> mapped; Array<int> prefix; Array<int> only;
Array<float> real(300); Array<float> some;
Array<int> marks(300);
int total = 0; int many = 0; float weight = 0.0; int both = 0;
gpu bool between(int x, int low, int high) { return x > low ? x < high : 1 > 2; }
gpu bool large(float x, float low) { return x >= low; }
gpu int twice(int x) { return x*2+1; }
gpu void run(int low, int high) {
    kept = filter(data,between,low,high);
    mapped = map(kept,twice);
    prefix = scan(mapped);
    total = sum(mapped);
    both = dot(kept,mapped);
    some = filter(real,large,float(low));
    weight = sum(some);
}
gpu void count(int low) { only = filter(data,between,low,1000); }
gpu void ones(Array<int>& dst, int n) { parallel for (int i : range(n)) dst[i] = 1; }
gpu void visit(Array<int> src, Array<int>& dst) { parallel for (int i : range(src.length())) dst[i] = src[i]+1; }
gpu void add() { many = sum(marks); }
cpu void trial(int low, int high) {
    run(low,high);
    print(total); print(both); print(weight); print(kept.length()); print(prefix.length()); print(some.length());
    for (int i=0; i<prefix.length(); i += 25) { print(kept[i]); print(prefix[i]); }
    count(low); print(only.length());
    ones(&marks,only.length()); add(); print(many);
    visit(kept,&marks); add(); print(many);
}
cpu void main() {
    for (int i=0; i<300; ++i) { data[i] = 299-i; real[i] = 0.5*i; }
    trial(10,280); trial(299,300); trial(42,44); trial(-1,300);
}
"""
FOLD = """
struct Pair { int x; float y; };
Array<int> folded(3); Array<float> real(3);
gpu void fold(Array<Pair> pairs) {
    parallel for (int i : range(folded.length())) {
        int acc = i; float sum = 0.0;
        for (int j=0; j<pairs.length(); ++j) {
            int x = pairs[j].x;
            acc = acc*2-x+j;
            sum = sum*0.5+pairs[j].y;
        }
        folded[i] = acc; real[i] = sum;
    }
}
cpu void show() { for (int i=0; i<3; ++i) { print(folded[i]); print(real[i]); } }
cpu void sized(int n) {
    Array<Pair> p(n);
    for (int i=0; i<n; ++i) p[i] = Pair{i*i-5,0.25*i};
    fold(p); show();
}
cpu void main() {
    CALLS
}
"""
PREFETCH = FOLD.replace("CALLS", "sized(1); sized(7); sized(8); sized(9); sized(17);")
# Only a filter yields an empty array. Its length lives on the device, which rules out the prefetch.
EMPTY = """
struct Pair { int x; float y; };
Array<Pair> all(17); Array<Pair> kept;
gpu bool before(Pair p, int n) { return p.x < n; }
gpu void pick(int n) { kept = filter(all,before,n); }
""" + FOLD.replace("struct Pair { int x; float y; };", "").replace("CALLS", """
    for (int i=0; i<17; ++i) all[i] = Pair{i,1+i};
    pick(0); print(kept.length()); fold(kept); show();
    pick(8); print(kept.length()); fold(kept); show();""")
EMPTY_EXPECTED = [0, 0, 0, 1, 0, 2, 0, 8, 0, 14.0078125, 256, 14.0078125, 512, 14.0078125]
MESH = """
struct V { vec2 p; int id; vec3 n; float w; };
Mesh<V> shape = {
    {vec2(-1,-2),0,vec3(1,2,3),0.5}, {vec2(3,-4),1,vec3(4,5,6),1.5}, {vec2(5,6),2,vec3(7,8,9),2.5},
    {vec2(0,1),3,vec3(-1,-2,-3),3.5}, {vec2(2,3),4,vec3(-4,-5,-6),4.5}, {vec2(4,5),5,vec3(-7,-8,-9),5.5}
};
Array<vec4> seen(6); Array<vec4> rest(6); Array<float> offset(6);
gpu V moved(V v, float dx) { V u = v; u.p.x += dx; return u; }
gpu void move(vec2 by, float limit) {
    parallel for (auto v : shape.vertices) {
        v.p += by;
        v.n.zx = v.n.xy*2;
        if (v.p.y > limit) { v.w = -v.w; v.n.y = length(v.p); }
        v = moved(v,offset[v.id]);
    }
}
gpu void look() {
    parallel for (auto v : shape.vertices) { seen[v.id] = vec4(v.p,v.w,v.id); rest[v.id] = vec4(v.n,1); }
}
cpu void show() {
    for (int i=0; i<6; ++i) {
        print(seen[i].x); print(seen[i].y); print(seen[i].z); print(seen[i].w);
        print(rest[i].x); print(rest[i].y); print(rest[i].z);
    }
}
cpu void main() {
    offset[1] = 10; offset[5] = 20;
    move(vec2(0,-1),2.5);
    look(); show();
}
"""
MESH_EXPECTED = [
    -1, -3, 0.5, 0, 4, 2, 2, 13, -5, 1.5, 1, 10, 5, 8, 5, 5, -2.5, 2, 16, 50**0.5, 14,
    0, 0, 3.5, 3, -4, -2, -2, 2, 2, 4.5, 4, -10, -5, -8, 24, 4, -5.5, 5, -16, 32**0.5, -14]

# A subscript runs once, and user names never meet the writer's own.
NAMES = """
struct u32 { float a; float b; };
Array<u32> pairs(2); Array<vec2> v(8); Array<vec4> w(2); Array<int> k(2);
gpu int vgReport(int x) { return x+1; }
gpu float four() { return 2*v[0].x; }
gpu void run() {
    parallel for (int i : range(1)) v[int(v[0].x)].xy = vec2(5.0,6.0);
    parallel for (int i : range(2)) {
        pairs[i].b = pairs[i].a + float(vgReport(k[k[i]]));
        w[i] = vec4(vec2(ivec2(i,3)),ivec2(v[0].y,3));
        v[6+i].x = four()+i;
    }
}
cpu void main() {
    pairs[0].a = 1; pairs[1].a = 2; k[0] = 1;
    run();
    print(v[0].x); print(v[0].y); print(v[5].y); print(pairs[0].b); print(pairs[1].b);
    print(w[1].x); print(w[1].y); print(w[1].z); print(w[1].w); print(v[7].x);
}
"""

# None takes the values of the reference interpreter, which has no vectors.
PROGRAMS = {
    "integers": (INTEGERS, None), "floats": (FLOATS, None), "components": components(), "geometry": GEOMETRY,
    "swizzles": SWIZZLES, "records": (RECORDS, RECORDS_EXPECTED), "helpers": (HELPERS, None),
    "control": (CONTROL, None), "writes": (WRITES, None), "reduce": (REDUCE, None), "scan": (SCAN, None),
    "filter": (FILTER, None), "prefetch": (PREFETCH, None),
    "empty": (EMPTY, EMPTY_EXPECTED), "mesh": (MESH, MESH_EXPECTED),
    "names": (NAMES, [5, 6, 0, 2, 4, 1, 3, 6, 3, 11]),
}

# Exactly one lane fails, so the report does not depend on the schedule.
FAULT = """
Array<int> a(5); Array<int> key(5); Array<int,2> board(3,4); Array<vec3> points(5);
int total = 0;
gpu int fetch(int i) { return a[i]; }
gpu void step(int n, Array<int>& dst) {
    parallel for (int i : range(dst.length())) { BODY }
}
gpu void grid(int dy, int dx) {
    parallel for (int y, int x : range(board.length(0),board.length(1))) { GRID }
}
gpu void add() { total = sum(key); }
gpu void again(int n) { parallel for (int i : range(n)) if (i < a.length()) a[i] += 1; }
cpu void main() {
    Array<int> dst(5);
    for (int i=0; i<5; ++i) { a[i] = i; key[i] = 4-i; }
    CALLS
    print(dst[1]); print(board[1,1]);
}
"""


def fault(body="", grid="", calls="step(3,&dst);"):
    source = FAULT.replace("BODY", body or "dst[i] = i;").replace("GRID", grid or "board[y,x] = x;")
    return source.replace("CALLS", calls)


FAULTS = {
    "taken read": (fault("if (i == n) dst[i] = a[i+n];"), "E0201", "(index 6, length 5)"),
    "taken write": (fault("if (i > n) dst[i+1] = 1;"), "E0201", "(index 5, length 5)"),
    "negative": (fault("dst[i] = i == 2 ? a[key[i]-n] : a[i];"), "E0201", "(index -1, length 5)"),
    "target first": (fault("if (i == 4) dst[key[i+n] > 0 ? 0 : 1] = a[i+2*n];"), "E0201", "(index 7, length 5)"),
    "helper": (fault("int s = i; if (key[i] == n) s += fetch(s-2*n); dst[i] = s;"), "E0201", "(index -5, length 5)"),
    "inner loop": (fault("for (int j=0; j<=i+n-2; ++j) dst[i] += a[j];"), "E0201", "(index 5, length 5)"),
    "else": (fault("if (i < n || key[i] < 0) dst[i] = 1; else if (!(i == n)) dst[i] = a[i+1];"), "E0201",
             "(index 5, length 5)"),
    "after continue": (fault("for (int j=0; j<=i+1; ++j) { if (j < 5) continue; dst[i] += a[j]; }"), "E0201",
                       "(index 5, length 5)"),
    "vector field": (fault("if (i == 1) points[key[i]+n].y = 2;"), "E0201", "(index 6, length 5)"),
    "row": (fault(grid="if (x == 2) board[y+dy,x] = 1;", calls="grid(1,0);"), "E0201",
            "(index [3, 2], shape [3, 4], axis 0)"),
    "column": (fault(grid="if (y == 1) if (x == 0) board[y,x] = board[y,x+dx];", calls="grid(0,-1);"), "E0201",
               "(index [1, -1], shape [3, 4], axis 1)"),
    "conflict": (fault("dst[key[i]/(i == 1 ? 3 : 1)] = i;"), "E0203", "at index 1 with iteration"),
    "grid conflict": (fault(grid="if (y*4+x < 2) board[1,x*dx] = y;", calls="grid(0,0);"), "E0203",
                      "at index [1, 0] with iteration"),
    "device count": (fault(calls="key[0] = -7; add(); again(total);"), "E0202", "GPU range out of bounds (count -1"),
}
# One lane or the first vertex fails. What it leaves behind must not reach the limit, which only protects the device.
WALK = "for (int k=0; k<9 && n[i]<100000; k += step[i]) n[i] += 1;"
ROUNDS = "{ int rounds = min(int(1.0/float(step[i])),100000); for (int k=0; k<rounds; ++k) n[i] += 1; }"
TWO = """
gpu void one(int far) { parallel for (int i : range(4)) step[i] = a[i+far]; }
gpu void two() { parallel for (int i : range(4)) WALK }
cpu void main() { one(1); two(); print(n[3]); }"""
LATER = {
    "two entries": TWO.replace("WALK", WALK),
    "a bound from a zero": TWO.replace("WALK", ROUNDS),
    "one entry": """
gpu void run(int far) {
    parallel for (int i : range(4)) step[i] = a[i+far];
    parallel for (int i : range(4)) WALK
}
cpu void main() { run(1); print(n[3]); }""".replace("WALK", WALK),
    "vertex to fragment": """struct V { vec2 p; int k; }; struct Pay { vec2 p; int step; };
Mesh<V> screen = { {vec2(-1,-1),4}, {vec2(3,-1),0}, {vec2(-1,3),0} }; Image<vec4> c(2,2);
gpu vec4 place(V v) { return vec4(v.p,0.5,1); }
gpu Pay pay(V v) { return Pay{v.p,a[v.k]}; }
gpu void paint() {
    parallel for (auto f : coverage(map(screen.vertices,place), map(screen.vertices,pay), target(c))) {
        int rounds = 0; for (int k=0; k<9 && rounds<100000; k += f.step) ++rounds;
        f.emit(vec4(rounds));
    }
}
cpu void main() { paint(); present(c); }"""}
LATER = {name: ("Array<int> a = {3,3,3,3}; Array<int> step(4); Array<int> n(4);" + source,)
         for name, source in LATER.items()}
FAULTS |= {name: (source, "E0201", "(index 4, length 4)") for name, (source,) in LATER.items()}
PROGRAMS.update((name, SHAPES[name]) for name in ("jumps", "bits", "lazy", "steps"))
PROGRAMS["untaken"] = fault(
    "if (i > 100) dst[i] = a[i+n]; if (i < 0) dst[0] = fetch(-1); dst[i] += i > 9 ? a[i*n] : 2;",
    "if (y > 5) board[y+dy,x] = 1; board[y,x] += x+dx < 4 ? 1 : 0;", "step(3,&dst); grid(1,1);"), [2, 1]


class SpirvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo.build()

    @each(PROGRAMS)
    def test_values(self, name, source, expected):
        values, code = (expected, None) if expected else evaluate(source)
        self.assertTrue(values)
        self.assertEqual(mismatch((values, code), observe(source, "vulkan", {})), "")

    def test_prefetch(self):
        self.assertTrue(any("vgChunk" in names(s) for s in demo.lower(PREFETCH)[1].values()))

    def report(self, source, options):
        """The complete diagnostic, or nothing. The file name must not depend on the folder."""
        device = os.environ.get("VG_TEST_VULKAN", "RTX")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)/"case.vg"
            path.write_text(source, encoding="utf8")
            with redirect_stderr(io.StringIO()) as log:
                try:
                    demo.render(source, Path(tmp), device, source_path=path, **options)
                except subprocess.CalledProcessError:
                    self.assertIn("VG E0", log.getvalue())
        return log.getvalue().replace(tmp, "")

    @each(FAULTS)
    def test_faults(self, name, source, code, text):
        default, reference = (self.report(source, options) for options in ({}, {"reference": True}))
        self.assertIn(text, default)
        self.assertEqual(default[:8], f"VG {code}")
        # Either lane of a conflict may report the other. The words stay the same.
        self.assertEqual(sorted(default.split()), sorted(reference.split()))

    @each(LATER)
    def test_later_loops_read_the_record(self, name, source):
        """The loop has no check, so its launch neither writes the record nor needs a ticket."""
        ir = demo.parse(source)
        module = list(codegen.lower(ir)[1].values())[-1]
        self.assertEqual(opcodes(module).count("AtomicLoad"), 1)
        self.assertNotIn("vgReport", names(module))
        self.assertEqual(operand(module, "Load", 2).count("vgIntact"), 1)
        if name != "vertex to fragment":
            self.assertEqual([at is None for at in ir.layout.tickets], [False, True])

    def test_loops_test_for_a_failure(self):
        """Not at all if they count between values from the host, before the loop if they count, else in every round."""
        never = ("int k=0; k<n; ++k", "int k=n; k>=0; k-=2", "int k=0; s<9 && k<=4; k+=3", "int k=0; t>k; ++k",
                 "int k=0; k<a.length(); ++k", "int k=g; k<t*g; ++k", "int k=0; k<m && k<n; ++k")
        before = ("int k=0; k<m; ++k", "int k=m; k>=0; k-=2", "int k=a[i]; k<4; ++k", "int k=at(i+n); k<4; ++k",
                  "int k=0; k<=m; k+=2", "int k=p.k; k<p.k+n; ++k")
        within = ("int k=0; k<m; k-=1", "int k=0; k<m; k+=0", "int k=0; k<m; k+=n", "int k=1; k<m; k+=k",
                  "int k=0; k!=m; ++k", "int k=0; k<m || s<9; ++k", "int k=0; k<a[0]; ++k", "int k=0; k<s; ++k",
                  "int k=0; k<q.k; ++k", "int k=0; k<at(1); ++k", "float k=0; k<m; k+=1")
        flag, loop = "vgIntact", "LoopMerge"
        for headers, expected in ((never, [loop]), (before, [flag, flag, loop]), (within, [flag, loop, flag])):
            for header in headers:
                with self.subTest(header):
                    module, = codegen.lower(demo.parse("""struct P { int k; int j; };
Array<int> a(4); Array<int> b(4); int g = 3;
gpu int at(int i) { return a[i]; }
gpu void run(int n) {
    parallel for (int i : range(4)) {
        int t = 2*n+1; int m = n+i; int s = 0; P p = P{i,n}; P q = p;
        for (HEADER) { s += at(s); q.k += 1; }
        b[i] = s+q.k;
    }
}
cpu void main() { g = 2; run(4); }""".replace("HEADER", header)))[1].values()
                    self.assertIn("vgReport", names(module))
                    known = labels(module)
                    found = [loop if op == loop else known.get(args[2]) for op, args in instructions(module)
                             if op in ("Load", loop)]
                    # Every report reads the flag first.
                    self.assertEqual([x for x in found if x in (flag, loop)], expected)

    def test_helpers_do_not_know_their_arguments(self):
        module, = codegen.lower(demo.parse("""Array<int> a(4); Array<int> b(4);
gpu int walk(int n) { int s = 0; for (int k=0; k<n; ++k) s += a[k]; for (int k=0; k<4; ++k) s += a[k]; return s; }
gpu void run() { parallel for (int i : range(4)) b[i] = walk(a[i]); }
cpu void main() { run(); }"""))[1].values()
        self.assertEqual(operand(module, "Load", 2).count("vgIntact"), 2)  # The first loop and the report.

    def test_lanes_leave_loops_with_barriers_together(self):
        source = """Array<int> a(4); Array<int> at(400); int total = 0;
gpu int search(int i) { int k = i; while (a[k] < 99) ++k; return k; }
gpu void run() { total = sum(map(at,search)); }
cpu void main() { run(); }"""
        modules = [m for m in codegen.lower(demo.parse(source))[1].values() if "vgIntact" in names(m)]
        self.assertTrue(modules)
        for module in modules:
            self.assertIn("ControlBarrier", opcodes(module))
            self.assertEqual(operand(module, "Load", 2).count("vgIntact"), 2)  # The search and the report.

    def test_repeated_component(self):
        for target in ("v.xx", "v.xyz.zz", "v.yx.xx", "a[i].yxy"):
            with self.subTest(target), self.assertRaisesRegex(ValueError, "E0101.*Repeated component"):
                demo.parse(f"""Array<vec3> a(2);
gpu void run() {{ parallel for (int i : range(2)) {{ vec4 v = vec4(0.0); {target} = {target}; }} }}
cpu void main() {{ run(); }}""")

    def test_constant_expressions(self):
        """Every step is rounded once. A driver may not reach the nearest float."""
        for text, value in (("4.0/3.0", 4/3), ("-1/3.0", -1/3), ("float(2+5)/7.1-1.0", -0.014084518), ("1e40", math.inf),
                            ("300.0*9.81", 2943.00024), ("0.1+sqrt(2.0)*3.0", 4.3426404)):
            with self.subTest(text):
                ir = demo.parse(f"""Array<float> a(2);
gpu void run() {{ parallel for (int i : range(2)) a[i] = {text}; }}
cpu void main() {{ run(); }}""")
                module, = codegen.lower(ir)[1].values()
                self.assertIn(struct.pack("<f", value), module)

    def test_constant_divisors(self):
        """They become factors, except where a device could flush the factor to zero."""
        for text, slow in (("x/3.0", 0), ("(vec2(x)/vec2(3,7)).y", 0), ("(vec2(x)/3.0).y", 0), ("x/3e38", 1), ("x/0.0", 1),
                           ("(vec2(x)/vec2(3,3e38)).y", 1), ("x/a[i]", 1), ("float(i/3)", 0)):
            with self.subTest(text):
                ir = demo.parse(f"""Array<float> a(2);
gpu void run() {{ parallel for (int i : range(2)) {{ float x = a[i]; a[i] = {text}; }} }}
cpu void main() {{ run(); }}""")
                module, = codegen.lower(ir)[1].values()
                self.assertEqual(opcodes(module).count("FDiv"), slow)

    def test_conditional_division_stays_in_its_arm(self):
        ir = demo.parse("""Array<int> a(2);
gpu void run() { parallel for (int i : range(2)) a[i] = i == 0 ? 0 : 1/i; }
cpu void main() { run(); }""")
        module, = codegen.lower(ir)[1].values()
        self.assertNotIn("Select", opcodes(module))

    def test_hidden_pixels(self):
        """Without discard the depth test comes first. An image is never empty, so limits need no check."""
        for body, early, checks in (("f.emit(vec4(a[f.k]));", True, 1), ("if (f.k > 1) discard; f.emit(vec4(1));", False, 0),
                                    ("int x = clamp(f.k,0,z.length(1)-1); f.emit(vec4(z[0,x]));", True, 0),
                                    ("vec3 p = vec3(f.k); mat4 v = mat4(vec4(1),vec4(1),vec4(1),vec4(1)); "
                                     "f.emit(vec4(shadowTest(z,v,p,p) + shadowTest(m,f.k,v,p,p) + volume(m,p)));", True, 0)):
            with self.subTest(body):
                ir = demo.parse("""struct V { vec4 at; int k; };
Mesh<V> points = { {vec4(0),0}, {vec4(0),1}, {vec4(0),2} };
Array<float> a(4);
gpu vec4 place(V v) { return v.at; }
gpu void draw(Depth z, Images<float> m, Image<vec4>& c, Depth& own) {
    parallel for (auto f : rasterize(points, place, target(c,own))) { BODY }
}
cpu void main() { while (nextFrame()) { Depth z(4,4); Images<float> m(2,4,4); Image<vec4> c(4,4); Depth own(4,4);
    draw(z,m,&c,&own); present(c); } }
""".replace("BODY", body))
                module = codegen.lower(ir)[1]["0.frag"]
                modes = [args[1] for op, args in instructions(module) if op == "ExecutionMode"]
                self.assertEqual((9 in modes, calls(module).count("vgReport")), (early, checks))

    def test_modules_are_stable_and_name_the_source(self):
        code = """import sys, demo
from compiler import codegen
path = demo.EXAMPLES / "MAIN"
ir = demo.parse(path.read_text(encoding="utf8"), source_path=path)
sys.stdout.buffer.write(b"".join(codegen.lower(ir)[1].values()))"""
        for main, name in (("fluid/main.vg", b"solver.vg\0"), ("split.vg", b"split.vg\0")):
            first, second = (subprocess.check_output([sys.executable, "-B", "-c", code.replace("MAIN", main)],
                                                     cwd=demo.HERE, env=dict(os.environ, PYTHONHASHSEED=seed))
                             for seed in "12")
            self.assertEqual(first, second)
            self.assertIn(name, first)


if __name__ == "__main__":
    unittest.main()
