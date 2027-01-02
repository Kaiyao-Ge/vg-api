"""Small conveniences of the language: integer limits, literals, bools, continue, matrices, lists and text."""
from contextlib import redirect_stdout
from functools import cache
import io
from itertools import product
from pathlib import Path
import re
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import check, launched, mismatch, observe
from .programs import parse, products
from .reference import evaluate
from .test_app import APPLICATIONS, DEVICE


def loop(body, cpu="", helpers="", kind="int", size=6):
    """Fill b from a = {-3, 5, 0, 7, -2, 4} and print it."""
    return f"""Array<int> a = {{-3,5,0,7,-2,4}};
Array<{kind}> b({size});
{helpers}
gpu void run(int n) {{ parallel for (int i : range(b.length())) {{ {body} }} }}
cpu void main() {{ run(3); for (int i=0; i<{size}; ++i) print(b[i]); {cpu} }}"""


MATRIX = """struct View { float near; mat4 camera; vec3 eye; };
Array<View> views(2);
Array<mat4> plain(3);
Array<vec4> out(4);
gpu vec4 through(View v, vec4 p) { return v.camera*p+vec4(v.eye,v.near); }
gpu void fill(mat4 m) { parallel for (int i : range(plain.length())) { plain[i] = m; if (i == 0) views[0].near = 9.0; } }
gpu void run(View v) {
    parallel for (int i : range(1)) {
        vec4 p = vec4(1,2,3,4);
        out[0] = v.camera*p; out[1] = v.camera*p; out[2] = through(v,p); out[3] = plain[2]*p+through(views[1],p);
        mat4 local = v.camera; local = plain[1]; out[0] += local*p+plain[2]*p;
    }
}
cpu void show(vec4 v) { print(v.x); print(v.y); print(v.z); print(v.w); }
cpu void main() {
    mat4 m = mat4(vec4(1,0,0,1),vec4(0,2,0,0),vec4(0,0,3,0),vec4(5,0,0,4));
    show(plain[0]*vec4(1)); print(views[1].near);
    View view = views[0]; view.camera = m; view = View{1,view.camera,vec3(7,8,9)};
    views[1] = view; views[1].camera = m;
    fill(m); run(view);
    for (int i=0; i<4; ++i) show(out[i]);
    show(views[1].camera*vec4(0,0,0,1));
}"""
SHARED = """mat4 turn = mat4(vec4(0,1,0,0),vec4(-1,0,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
mat4 shared;
Array<vec4> out(2);
gpu vec4 twice(vec4 v) { return turn*(turn*v); }
gpu void run() { parallel for (int i : range(2)) out[i] = shared*twice(vec4(i,2,3,4)); }
cpu void main() { shared = mat4(vec4(2),vec4(0),vec4(0,1,0,0),turn*vec4(1,0,0,0)); run(); print(out[1].x); print(out[1].y); }"""
COLOR = """gpu vec3 shade(float x) { vec3 v = normalize(vec3(3,0,4))*x; return x > 0.25 ? v : cross(v,v); }
gpu float level(float x) { return mix(1,3,fract(x))+step(0.5,x)+mod(7,4)+smoothstep(0,1,x)+max(x,0); }
Array<float> seen(1);
gpu void run() { parallel for (int i : range(1)) seen[i] = level(1.25)+dot(shade(0.5),vec3(1)); }
cpu void main() {
    vec3 c = shade(0.5); print(c.x); print(c.z);
    run(); print(seen[0]); print(level(1.25)+dot(c,vec3(1)));
"""
PERSPECTIVE = COLOR + """
    mat4 m = perspective(vec3(1,2,3),vec3(0,0.5,0),1,1.5,0.1,20);
    vec4 p = inverse(m)*(m*vec4(3,-2,1,1)); print(p.x); print(p.y); print(p.z); print(p.w);
    vec4 q = inverse(mat4(vec4(1,0,0,1),vec4(0,2,0,0),vec4(0,0,3,0),vec4(5,0,0,4)))*vec4(6,2,3,5);
    print(q.x); print(q.y); print(q.z); print(q.w);
    vec3 l = linear(vec3(0.5,0.02,1)); print(l.x); print(l.y); print(l.z);
}"""
# The camera moves a triangle that is off screen onto all of it. The third corner is skipped by the vertex loop.
DRAWN = """struct Corner { vec2 p; mat4 tint; };
struct Look { mat4 camera; };
Mesh<Corner> screen = {
    {vec2(9,-1),mat4(vec4(0),vec4(0),vec4(0),vec4(1))}, {vec2(13,-1),mat4(vec4(0),vec4(0),vec4(0),vec4(1))},
    {vec2(9,3),mat4(vec4(0),vec4(0),vec4(0),vec4(1))} };
Look look;
gpu vec4 project(Corner v) { return look.camera*vec4(v.p,0.5,1); }
gpu void lift() { parallel for (auto v : screen.vertices) { v.p.x += 1; if (v.p.y > 0) continue; v.p.x += 0; } }
gpu void draw(Image<vec4>& color, Depth& z, mat4 paint) {
    parallel for (auto f : rasterize(screen, project, target(color,z))) f.emit((paint*(f.tint*vec4(0,0,0,1))).xyz);
}
cpu void main() {
    Image<vec4> color(vec4(0)); Depth z(1);
    lift();
    look.camera = mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4(-11,0,0,1));
    draw(&color,&z,mat4(vec4(1,0,0,0),vec4(0,0,0,0),vec4(0,0,1,0),vec4(0,0,0,1))); present(color);
}"""
# Every launch of a loop in one frame has its own values, also after more launches than the queue has slots.
WIDE = """struct Look { mat4 camera; vec4 light; int kind; };
mat4 turn = mat4(vec4(0,1,0,0),vec4(-1,0,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
Look look;
vec3 eye = vec3(1,2,3);
int calls = 0;
Array<vec4> out(200);
gpu void run(mat4 m, int k, vec2 shift, float s) {
    parallel for (int i : range(1)) {
        vec4 p = look.camera*(turn*(m*vec4(1,2,3,1)));
        out[k] = p*s+look.light+vec4(eye,look.kind)+vec4(shift,calls,0);
    }
}
cpu void main() {
    mat4 one = mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
    look = Look{one,vec4(0,0,0,5),7};
    for (int k=0; k<200; ++k) {
        calls = k; look.kind = 2*k; eye = vec3(3*k,2,3); look.camera = mat4(vec4(k,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
        run(k%2 == 0 ? one : turn,k,vec2(k,-k),0.5);
    }
    for (int k=0; k<200; k += 33) { print(out[k].x); print(out[k].y); print(out[k].z); print(out[k].w); }
}"""
# Two draws in one frame, each with its own camera, paint and light. Every one covers half of the image.
HALVES = """struct Look { mat4 camera; mat4 back; vec4 light; };
struct Place { vec2 p; };
Mesh<Place> half = { {vec2(-1,-1)}, {vec2(0,-1)}, {vec2(0,1)}, {vec2(-1,-1)}, {vec2(0,1)}, {vec2(-1,1)} };
mat4 shared = mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
Look look;
int on = 0;
gpu vec4 project(Place v) { return shared*(look.camera*(look.back*vec4(v.p,0.5,1))); }
gpu void draw(Image<vec4>& color, Depth& z, mat4 paint, float scale) {
    parallel for (auto f : rasterize(half, project, target(color,z))) f.emit((paint*look.light*scale).xyz*on);
}
cpu void main() {
    Image<vec4> color(vec4(0)); Depth z(1); on = 1;
    look = Look{shared,shared,vec4(1,0,0,0)}; draw(&color,&z,shared,1);
    look.camera = mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4(1,0,0,1)); look.light = vec4(0,2,0,0);
    draw(&color,&z,mat4(vec4(0),vec4(0,0,1,0),vec4(0),vec4(0)),0.5); present(color);
}"""
FILL = """mat4 turn = mat4(vec4(0,1,0,0),vec4(-1,0,0,0),vec4(0,0,1,0),vec4(0,0,0,1));
Array<vec4> out(3);
gpu void run(mat4 m, PARAM) { parallel for (int i : range(out.length())) out[i] = m*(turn*vec4(i,2,3,4))VALUE; }
cpu void main() { for (int k=1; k<4; ++k) { run(mat4(vec4(k),vec4(0,1,0,0),vec4(0),vec4(0)), ARG);
    print(out[2].x); print(out[2].y); print(out[2].z); } }"""
PROGRAMS = {
    "limits": (loop("b[i] = max(a[i],0)*100 + min(a[i],n)*10 + abs(a[i]) + clamp(a[i],-1,2)*1000;",
                    "print(max(a[0],a[1])); print(min(2,-4)); print(abs(a[0])); print(clamp(9,0,a[3]));"),
               [-1027, 2535, 0, 2737, -1018, 2434, 5, -4, 3, 7]),
    "smallest": (loop("b[i] = abs(-2147483647-1+min(a[i],0)*0);", "print(abs(-2147483647-1+0*a[0]) < 0);"),
                 [-2147483648]*6 + [1]),
    "constant": (launched("float scale = max(1,2); int n = clamp(9,0,abs(-5)); cpu void main() { print(scale); print(n); }"),
                 [2.0, 5]),
    "literals": (loop("float x = float(a[i])/2; b[i] = max(x,0)+clamp(x,-1,1)+(x > 1 ? 1 : 0.5)+half(3)+min(-1,x);",
                      "print(max(0.5,1)); print(sqrt(4)); print(half(1));",
                      "gpu float half(float x) { return x/2; }", "float"),
                 [-0.5, 5.0, 1.0, 6.0, 0.0, 4.5, 1.0, 2.0, 0.5]),
    "bools": (loop("""bool low = a[i] < 0; bool seen = false; for (int j=0; j<i; ++j) seen = seen || a[j] == 5;
        bool both = low && odd(a[i]); if (both) low = !low; b[i] = int(low)+int(seen)*10+int(both)*100;""",
                   "bool yes = odd(3); print(yes); yes = !yes || any(0); print(yes); print(any(7) ? 1 : 2);",
                   "gpu bool odd(int x) { return (x & 1) == 1; } cpu bool any(int x) { if (x > 3) return true; return false; }"),
              [100, 0, 10, 10, 11, 10, 1, 0, 1]),
    "guard": (loop("bool inner = i > 0 && i < 5; b[i] = inner ? a[i-1]+a[i+1] : 0;"), [0, -3, 12, -2, 11, 0]),
    "continue": (loop("b[i] = 1; if (a[i] < 0) continue; b[i] = 2; if (a[i] == 0) { b[i] = 3; continue; } b[i] += a[i];"),
                 [1, 7, 3, 9, 1, 6]),
    "continue proof": (loop("if (i == 0) continue; b[i] = a[i-1];"), [0, -3, 5, 0, 7, -2]),
    "continue nested": (loop("""b[i] = -1;
        if (a[i] > 3) { b[i] = 4; if (a[i] == 5) continue; b[i] = 6; } else { if (a[i] == 0) continue; b[i] = 8; }
        for (int j=0; j<4; ++j) { if (j == 1) continue; b[i] += j*10; }
        if (i == 5) { continue; } int k = b[i]; b[i] = k+1;"""), [59, 4, -1, 57, 59, 56]),
    "continue last": (loop("if (i > 3) { b[i] = 1; continue; }"), [0, 0, 0, 0, 1, 1]),
    "continue old values": ("""Array<int> a = {1,2,3,4};
gpu void run() { parallel for (int i : range(a.length())) { if (i == 2) continue; a[i] = a[(i+1)%4]; } }
cpu void main() { run(); for (int i=0; i<4; ++i) print(a[i]); }""", [2, 3, 3, 1]),
    "lists": ("""struct P { int x; float y; };
Array<P> ps = { {1,2}, P{3,0.5}, };
Array<float> fs = {1,-2.5,abs(-3)};
Array<int> spare = {4,5};
cpu Array<int> make(int n) { return {n,n+1,n*2}; }
gpu void twice(Array<P>& p) { parallel for (int i : range(p.length())) p[i].x *= 2; }
cpu void main() {
    twice(&ps); print(ps.length()); print(ps[0].x); print(ps[1].x); print(ps[1].y); print(fs[1]+fs[2]);
    for (int k=0; k<2; ++k) { Array<P> local = { {k,1}, {k+1,2}, {7,k} }; twice(&local);
        print(local.length()+local[1].x); print(local[2].y); }
    Array<int> made = make(5); print(made[2]); made[0] = 9; Array<int> again = make(5); print(again[0]);
}""", [2, 2, 6, 0.5, 0.5, 5, 0.0, 7, 1.0, 10, 5]),
    "list arguments": ("""struct P { int x; float y; };
struct S { Array<int> a; int n; };
Array<int> seen(3);
gpu void copy(Array<int> a) { parallel for (int i : range(a.length())) seen[i] = 10*a[i]; }
gpu float total(Array<float> x) { return sum(x); }
cpu float last(Array<P> ps, P p) { return ps[ps.length()-1].y+p.y; }
cpu int first(S s) { return s.a[0]*100+s.a.length()*10+s.n; }
int n = 0; cpu int next() { ++n; return n; }
cpu void main() {
    copy({n,next(),next()}); print(seen[0]); print(seen[2]);
    for (int k=0; k<2; ++k) print(total({1,k,3.5}));
    print(last({{1,2},P{3,4}},{5,6})); print(first({{7,8},9}));
}""", [0, 20, 4.5, 5.5, 10.0, 729]),
    "return without a value": (launched("""int seen = 0; Array<int> a = {3,0,4};
cpu void note(int n) { if (n < 0) return; while (true) { if (n == 0) return; seen += n; n -= 1; } }
cpu void clearFrom(Array<int>& x, int at) { Array<int> old = x; for (int i=at; i<x.length(); ++i) { if (old[i] == 0) return; x[i] = 0; } }
cpu void main() {
    note(-5); print(seen); note(a[0]); print(seen); clearFrom(&a,0); print(a[0]); print(a[2]);
    if (seen == 6) return; print(9); return;
}"""), [0, 6, 0, 4]),
    "text": (launched("""cpu int sum(string s) { int n = 0; for (int i=0; i<s.length(); ++i) n += s[i]; return n; }
cpu void main() { string s = "Az é"; print(s.length()); print(s[0]); print(s[s.length()-1]); print(sum("ab"));
    print("".length()); print("xyz"[1]); s = s + "!"; print(s[5]); }"""), [5, 65, 169, 195, 0, 121, 33]),
    "host helper": ("""gpu int square(int x) { return x*x; }
gpu int sum(int x) { int s = 0; for (int i=1; i<=x; ++i) { if (i == 2) continue; s += square(i); } return s; }
Array<int> b(1);
gpu void run() { parallel for (int i : range(1)) b[i] = sum(4); }
cpu void main() { run(); print(b[0]+sum(3)); print(square(b[0]) > 9 ? square(2) : 0); }""", [36, 4]),
    "zero globals": (launched("struct S { int a; float b; }; S s; int n; cpu void main() { print(s.a+n); print(s.b); n = 4; print(n); }"),
                     [0, 0.0, 4]),
    "named constants": ("""const int tile = 4; const int side = 2*tile; const float turn = radians(180);
struct P { float x; int k; }; const P one = {turn,tile-1};
gpu float scaled(float x) { return x*tile; } const float big = scaled(one.k+4); float now = big;
Array<int> a(side); Array<int,2> g(tile,side/2+1); Array<int> b;
gpu P moved(P p) { return P{p.x+one.x,p.k*tile}; }
gpu void run() {
    Array<int> t(side*2);
    parallel for (int i : range(2*side)) t[i] = i*tile;
    b = t;
    parallel for (int i : range(side)) a[i] = b[i+side] + tile + moved(one).k;
    parallel for (int y, int x : range(tile,side/2+1)) g[y,x] = y*tile + x;
}
cpu int next(int tile) { return tile+1; }
const int low = -2147483647-1; const int down = -3; const float half = -0.5;
gpu auto pick(auto c) { return c ? 1 : 2; } const int first = pick(1 < 2);
cpu void main() {
    run();
    print(a[0]); print(a[side-1]); print(b.length()); print(g[tile-1,tile]); print(g.length(1)); print(next(9));
    print(turn); print(one.x+one.k); print(now); now = tile; print(now); print(moved(one).x);
    print(-down); print(-half); int k = 1; print((low << k) == 0 ? 1 : 0); print(first);
}""", [48, 76, 16, 16, 5, 10,
          3.1415927410125732, 6.141592979431152, 28.0, 4.0, 6.2831854820251465, 3, 0.5, 1, 1]),
}
# The value of a constant expression is the same wherever it is computed.
CONSTANTS = {
    "int(float(16777217)-float(16777216))": 0, "float(abs(-2147483647-1))": -2147483648.0,
    "int(true)*2+int(false)": 2, "float(true)/4.0": 0.25, "int(!false)": 1,
    "int(min(0.99999999,1.0))": 1, "int(max(16777217.0,1.0))": 16777216, "int(clamp(0.99999999,0.0,2.0))": 1,
    "int(16777216.0+1.0+1.0)": 16777216, "0.1+0.2 == 0.3 ? 1 : 2": 1, "int(float(2147483647)/2.0)": 1073741824,
    "-7/2": -3, "-7%3": -1, "7%(-3)": 1, "int(-2.9)": -2, "int(floor(-2.5))": -3, "sqrt(2.0)*3.0-0.5": 3.7426407,
    "1<<31": -2147483648, "-17>>2": -5, "(6&3)|(8^1)": 11, "~5": -6,
    "abs(-2147483647-1)": -2147483648, "min(3,-4)": -4, "max(3,-4)": 3, "clamp(9,0,abs(-5))": 5,
    "3 > 2 && 1 != 1 ? 7 : 8": 8, "1 > 0 ? 7/2 : 1/0": 3, "false ? 2147483647+1 : 5": 5,
    "true || 1/0 > 0 ? 3 : 2": 3, "false && 1/0 > 0 ? 3 : 2": 2,
    "true ? 1.0 : pow(-2.0,2.0)": 1.0, "atan(0.0)": 0.0, "pow(0.0,1.0)": 0.0,
}
FOLDED = launched("""struct S { float x; int k; };
float half = radians(180); S s = {-radians(90),7}; S z; int least = -2147483647-1; float tiny = 1e-7*0.5; float huge = 1e30*2;
cpu void main() { print(half); print(s.x); print(s.k); print(z.x); print(least); print(tiny*1e7); print(huge/1e30); }"""), [
    3.1415927, -1.5707964, 7, 0.0, -2147483648, 0.5, 2.0]
LEAST = "(-2147483647-1)"
# Not constant: a step has no defined value, or an arm that is not chosen contains a call.
NOT_CONSTANT = {
    "int": ["2147483647+1", "65536*65537", f"-{LEAST}", f"{LEAST}-1", f"{LEAST}/-1", f"{LEAST}%-1", "1<<32", "1<<-1", "1/0",
            "int(3e9)", "true?7:f()", "false?f():7", "true||f()>0?3:4", "true?7:1+(true?f():0)"],
    "float": ["float(2147483647+1)", "(2147483647+1)/2.0", "pow(-2.0,2.0)", "pow(0.0,0.0)", "pow(0.0,-1.0)", "atan(0.0,0.0)",
              "exp(100.0)", "sqrt(-1.0)", "log(0.0)", "true?1.0:smoothstep(0.0,1.0,0.5)"],
    "vec4": ["pow(vec4(1,1,-1,1),vec4(2))",
             "mat4(vec4(3e38),vec4(0),vec4(0),vec4(0))*vec4(2)"],
}


def constants(table):
    """Each expression as a global, a CPU local, in a shader, and in a shader on values from arrays."""
    known, ints, reals = [], [], []

    def read(match):
        text = {"true": "1", "false": "0"}.get(match[0], match[0])
        name, values = ("x", reals) if "." in text else ("n", ints)
        values.append(text)
        item = f"{name}[{len(values)-1}]"
        return item if text == match[0] else f"({item} == 1)"

    globals_, shader, main = [], [], []
    for k, (text, value) in enumerate(table.items()):
        kind = type(value).__name__
        globals_.append(f"const {kind} c{k} = {text}; {kind} g{k} = {text}; Array<{kind}> a{k}(2);")
        shader.append(f"a{k}[0] = {text}; a{k}[1] = {re.sub(r'true|false|[0-9.]+', read, text)};")
        main.append(f"{kind} l{k} = {text}; print(c{k}); print(g{k}); print(l{k}); print(a{k}[0]); print(a{k}[1]);")
        known += [value]*5
    return "\n".join([*globals_, f"Array<int> n = {{{','.join(ints)}}}; Array<float> x = {{{','.join(reals)}}};",
                      "gpu void run() { parallel for (int i : range(1)) {", *shader, "} }",
                      "cpu void main() { run();", *main, "}"]), known


FAULTS = {
    "text end": (launched('cpu void main() { string s = "abc"; print(s[s.length()]); }'), "E0201"),
    "text before": (launched('cpu void main() { string s = "abc"; print(s[-1]); }'), "E0201"),
    "after continue": (loop("if (i < 3) continue; b[i] = a[i+1];"), "E0201"),
}
VECTORS = {
    "shared matrix": (SHARED, [-2.0, 5.0]),
    "matrix": (MATRIX, [0.0]*4 + [0.0] + [21.0*3, 4.0*3, 9.0*3, 17.0*3] + [21.0, 4.0, 9.0, 17.0] + [28.0, 12.0, 18.0, 18.0]
               + [49.0, 16.0, 27.0, 35.0] + [5.0, 0.0, 0.0, 4.0]),
}
VECTORS["vectors of an element function"] = """Array<vec2,2> u(2,2); Array<vec4> out(4);
gpu vec2 taken(Array<vec2,2> field, vec2 out) { int y = int(out.y); return field[y,0]*(1-out.x)+field[y,1]*out.x; }
gpu void run(Array<vec2,2> u) { parallel for (int i : range(4)) out[i] = vec4(taken(u,vec2(0.5,i/2)),taken(u,vec2(i%2,0))); }
cpu void main() {
    u[0,1] = vec2(2,4); u[1,0] = vec2(6,8); run(u);
    for (int i=1; i<4; i += 2) { print(out[i].x); print(out[i].y); print(out[i].z); print(out[i].w); }
    print(taken(u,vec2(0.25,1)).x);
}""", [1.0, 2.0, 2.0, 4.0, 3.0, 4.0, 2.0, 4.0, 4.5]
VECTORS["constant vector record"] = """const vec3 up = vec3(0,1,0)*2; struct Ray { vec3 at; vec3 to; }; const Ray down = {up,-up};
Array<vec4> out(2);
gpu void run() { parallel for (int i : range(2)) out[i] = vec4(down.to*(i+2)+up.yxz, up.yx.x+down.at.y); }
cpu void main() { run(); print(out[1].x); print(out[1].y); print(out[1].w); print(down.to.y); vec3 v = up; v.x = 5; print(v.x+up.x); }
""", [2.0, -6.0, 4.0, -2.0, 5.0]
VECTORS |= {
    "full block": (FILL.replace(", PARAM", "").replace(", ARG", "").replace("VALUE", ""),
                   [-2.0, 0.0, -2.0, -4.0, -2.0, -4.0, -6.0, -4.0, -6.0]),
    "one word more": (FILL.replace("PARAM", "int n").replace("ARG", "k").replace("VALUE", "+vec4(n)"),
                      [-1.0, 1.0, -1.0, -2.0, 0.0, -2.0, -3.0, -1.0, -3.0]),
    "wide block": (WIDE, [x for k in range(0, 200, 33) for x in (
        (-k if k % 2 == 0 else -0.5*k)+4*k, (0.5 if k % 2 == 0 else -1)+2-k, 1.5+3+k, 0.5+5+2*k)]),
}
PROGRAMS["early return"] = loop("b[i] = pick(i);", "print(a[1]);", """Array<int> few(2);
gpu int pick(int i) { if (i < 100) return a[i]; return few[5]; }"""), [-3, 5, 0, 7, -2, 4, 5]
# An auto function is an ordinary function for each set of argument types.
AUTO = """struct P { int n; float w; };
Array<P> ps = { {1,0.5}, {2,1.5} }; Array<int> kept(6); int total = 0; float weighed = 0;
gpu auto sq(auto x) { return x*x; }
gpu auto add(auto x, auto y) { return x+y; }
gpu auto twice(auto f, auto x) { return f(f(x)); }
gpu auto pick(auto x, auto i) { if (i < 0) return x[0]; int last = x.length()-1; if (i > last) return x[last]; return x[i]; }
gpu auto weight(auto p) { float s = 0; for (int k=0; k<p.n; ++k) s += p.w; return s; }
gpu auto more(auto p, auto n) { P q = p; q.n += n; return q; }
gpu auto above(auto x, auto k) { return x > k; }
gpu auto flag(auto b) { return b ? 10 : 20; }
gpu auto norm(auto x) { return sum(map(x,sq)); }
gpu auto chosen(auto x, auto k) { return filter(x,above,k); }
gpu int plain(int x) { return sq(x)+1; }
gpu void several(int k) { kept = chosen(a,k); total = norm(kept); weighed = sum(map(ps,weight)); a = map(a,add,k); }"""
PROGRAMS["auto functions"] = loop(
    "b[i] = twice(sq,a[i])+pick(a,i+n)*100+flag(a[i] > 0)+int(weight(more(ps[i%2],n)));", """
    several(3); print(kept.length()); print(kept[1]); print(total); print(weighed); print(a[1]);
    Array<int> own = {7,8}; print(pick(own,1)); print(pick(own,-1)); print(pick(own,9)); print(twice(sq,0.5));
    print(weight(more(ps[0],2))); print(plain(3)); print(above(total,2)); print(flag(n() > 1)); print(add(n(),0.5));""",
    AUTO + " int calls = 0; cpu int n() { ++calls; return calls; }"), [
    803, 442, 422, 2818, 438, 673, 3, 7, 90, 3.5, 8, 8, 7, 8, 0.0625, 1.5, 10, 1, 20, 2.5]
DEEP = "sq("*20 + "X" + ")"*20
PROGRAMS["nested auto functions"] = loop(f"b[i] = {DEEP.replace('X', 'i%2')};", f"print({DEEP.replace('X', '1')});",
                                         "gpu auto sq(auto x) { return x*x; }"), [0, 1]*3 + [1]
PROGRAMS["functions named like streams"] = """Array<int> a = {3,-1,4}; Array<int> b(3); Array<int> c(3); int total = 0;
gpu bool pos(int x) { return x > 0; }
gpu int twice(int x) { return 2*x; }
gpu Array<int> scan(Array<int> x) { return map(x,twice); }
gpu int max(Array<int> x) { parallel for (int i : range(1)) c[i] = x[i]; return 5; }
gpu void run() { b = filter(a,pos); total = dot(a,a); }
cpu void main() { run(); print(b.length()); print(total); Array<int> d = scan(a); print(d[2]); print(max(a)); print(c[0]); }
""", [2, 26, 8, 5, 3]
PROGRAMS["calls that launch"] = """Array<int> a = {4,5}; Array<int> out(2);
gpu int f(Array<int> u) { parallel for (int i : range(2)) out[i] = u[i]; return u[0]; }
gpu int outer(Array<int> v) { return f(v); }
gpu int total() { return sum(a); }
gpu int through(int k) { return total(); }
gpu auto all() { return sum(a); }
gpu int again() { return all(); }
gpu int item(Array<int> x, int i) { return x[i]; }
gpu auto applied(auto reader, auto x, auto i) { return reader(x,i); }
gpu int single(Array<int> x, int i) { return applied(item,x,i); }
gpu void copy() { parallel for (int i : range(2)) out[i] = single(a,1-i); }
cpu void main() { print(outer(a)); print(out[1]); print(through(1)); print(again()); copy(); print(out[0]); }""", [
    4, 5, 9, 9, 5]
PROGRAMS["after a return"] = loop("b[i] = f(i)*10+h(i);", "print(f(0)); print(h(5));", """
gpu int f(int x) { if (x > 1) return 1; else return 2; return 3; }
gpu int h(int x) { for (int k=0; k<3; ++k) { if (k == x) return k; else { continue; } } return 7; return 8; }"""), [
    20, 21, 12, 17, 17, 17, 2, 7]
VECTORS["auto functions on vectors"] = """struct P { vec2 at; int n; };
Array<P> p = { {vec2(1,2),1}, {vec2(3,4),2} }; Array<vec3> v(2); Array<vec4> out(2);
gpu auto sq(auto x) { return x*x; }
gpu auto size(auto x) { return dot(x,x); }
gpu auto moved(auto p, auto d) { P q = p; q.at += d; return q; }
gpu auto fold(auto f, auto x, auto s) { return vec4(f(x),s); }
gpu void run() { parallel for (int i : range(2)) out[i] = fold(sq,vec3(i+1),size(moved(p[i],1.0).at)); }
cpu void main() {
    run(); print(out[1].x); print(out[0].w); print(out[1].w); print(size(moved(p[1],vec2(1,0)).at)); print(sq(vec3(1,2,3)).z);
}""", [4.0, 13.0, 41.0, 32.0, 9.0]
FAULTS["unused argument"] = loop("b[i] = first(a[i],a[i+n]);", "", "gpu auto first(auto x, auto y) { return x; }"), "E0201"
FAULTS["argument of an arm"] = loop("b[i] = arm(i,a[i+n]);", "", "gpu auto arm(auto x, auto y) { return x > 9 ? y : x; }"), "E0201"
FAULTS["array of an element function"] = loop("b[i] = at(a,i+n);", "", "gpu int at(Array<int> x, int i) { return x[i]; }"), "E0201"
FAULTS["late return"] = loop("b[i] = pick(i+98);", "", """Array<int> few(2);
gpu int pick(int i) { if (i < 100) return 1; return few[5]; }"""), "E0201"
# Every loop must end after a failed check. Each of these loops would otherwise run forever and lose the device.
SEARCH = "gpu int search(int i) { int k = i; while (a[k] < 99) ++k; return k; }"
FAULTS |= {name: (loop(body, "", helpers), code) for name, (body, helpers, code) in {
    "endless search": ("int k = i; while (a[k] < 99) ++k; b[i] = k;", "", "E0201"),
    "endless search in a function": ("int k = 0; while (search(i) > 0) ++k; b[i] = k;", SEARCH, "E0201"),
    "endless search in a loop": ("while (b[i] < 9) for (int j = i; a[j] < 99; ++j) b[i] = 1;", "", "E0201"),
    "endless start": ("for (int k = a[i+6]; k < 9; k += k) b[i] = k;", "", "E0201"),
    "endless step": ("int step = a[i+6]; for (int k=0; k<9; k += step) b[i] = k;", "", "E0201"),
    "endless conflict": ("int k = 0; while (k < 3) { slots[keys[i]] = i; if (slots[keys[i]] == i) ++k; }",
                         "Array<int> slots(6); Array<int> keys(6);", "E0203")}.items()}
for call in ("total = sum(map(at,search));", "found = scan(map(at,search));"):
    FAULTS["endless search in " + call[8:12]] = f"""Array<int> a(4); Array<int> at(400); Array<int> found(400);
int total = 0;
{SEARCH}
gpu void run() {{ {call} }}
cpu void main() {{ for (int i=0; i<400; ++i) at[i] = i; run(); print(total); print(found[0]); }}""", "E0201"
VECTORS["CPU components"] = """struct P { vec4 a; vec2 b; };
Array<vec4> a(2); Array<P> p(3); vec3 g = vec3(1,2,3);
cpu int at() { print(70); return 1; }
gpu float swapped(vec4 v) { vec4 q = v; q.zx = q.xy; return q.x*10+q.z; }
cpu void show(vec4 v) { print(v.x); print(v.y); print(v.z); print(v.w); }
cpu void main() {
    a[at()].zx = vec2(5,6); a[1].yw += a[1].xz; vec4 q = a[1]; show(q);
    q.wzyx = q; q.xy = q.wx; show(q);
    P one = p[0]; one.a.yz = vec2(8,9); one.b.yx = vec2(1,2); p[2] = one;
    for (int i=0; i<3; ++i) p[i].a.xw += vec2(i,1);
    show(p[2].a); print(p[2].b.x); g.zy = vec2(7,8); print(g.y); print(g.z);
    float sum = 0; for (vec2 s = vec2(0); s.x < 3; s.xy += vec2(1,2)) sum += s.y;
    print(sum); print(swapped(vec4(1,2,3,4)));
}""", [70, 6.0, 6.0, 5.0, 5.0, 6.0, 5.0, 6.0, 6.0, 2.0, 8.0, 9.0, 1.0, 2.0, 8.0, 7.0, 6.0, 21.0]
SELECT = """struct Kept { Array<int> b; int n; };
gpu bool large(int x) { return x > 1; }
gpu void select(Array<int> x, Array<int>& y) { y = filter(x,large); }
cpu void through(Array<int> x, Array<int>& y) { select(x,&y); }
cpu Array<int> make() { return {0,0,0}; }
cpu void main() { Array<int> a = {1,2,3}; BODY }"""
PROGRAMS["filtered local array"] = SELECT.replace("cpu Array<int> make() { return {0,0,0}; }\n", "").replace("BODY", """
    Array<int> b(3); select(a,&b); print(b.length()); print(b[0]);
    Array<int> c = {0,0,0}; c = b; print(c.length()); print(c[1]);"""), [2, 2, 2, 3]
PROGRAMS["filtered lists"] = """Array<int> a = {1,2}; Array<int> k; gpu bool odd(int x) { return x%2 == 1; }
gpu int same(int x) { return x; } gpu void run() { k = filter(a,odd); a = map(k,same); }
cpu void main() { print(a.length()); run(); print(a.length()); print(a[0]); }""", [2, 1, 1]
# The filter calls a function of the library that the program calls too.
PROGRAMS["filter with a call of its helper"] = """Array<int> a = {1,5,9,4}; Array<int> k; gpu bool large(int x) { return x > 3; }
gpu int flag(int x) { return vgFlag(x > 3); } gpu void other() { k = map(a,flag); } gpu void run() { k = filter(a,large); }
cpu void main() { run(); print(k.length()); print(k[0]); }""", [3, 5]
for name, body in {
        "argument": "Array<int> b = {0,0,0}; select(a,&b);", "copy": "Array<int> c = {0,0,0}; Array<int> b = c; select(a,&b);",
        "result": "Array<int> b = make(); select(a,&b);", "field": "Kept s = {{0,0,0},1}; select(a,&s.b); Array<int> b = s.b;",
        "callee": "Array<int> b = {0,0,0}; through(a,&b);", "assignment": "Array<int> b(3); b = {7,8,9}; select(a,&b);",
        "assigned array": "Array<int> b(3); Array<int> c = {0,0,0}; b = c; select(a,&b);"}.items():
    PROGRAMS["filtered local list " + name] = SELECT.replace("BODY", body + " print(b.length()); print(b[1]);"), [2, 3]
PROGRAMS["parameters hide globals"] = """int g = 5; int n = 100; Array<int> a = {10,20}; Array<int> b(2);
gpu int more(int x) { return x + g; }
gpu int first(int x) { return x + a[0]; }
gpu bool big(int x) { return x > a[1] - 118 + n; }
gpu int own(int g) { return g + 1; }
gpu void run(int g) { parallel for (int i : range(2)) b[i] = more(g) + own(i) + i; }
gpu void take(Array<int> a) { parallel for (int i : range(2)) b[i] = first(a[i]); }
gpu void keep(Array<int> a, Array<int>& n) { n = filter(a,big); }
gpu void fill(Array<int>& a, int n) { parallel for (int i : range(a.length())) a[i] = n*i + (i < 2 ? first(i) : 0); }
gpu int total(Array<int> a) { return sum(map(a,first)); }
cpu int host(int g) { return more(g); }
cpu void set(Array<int>& a, int n) { a[0] = n; print(a.length()); }
cpu void main() {
    run(7); print(b[0]); print(b[1]); print(host(7));
    Array<int> c = {1,2,3,4,5}; take(c); print(b[1]);
    Array<int> d(5); keep(c,&d); print(d.length()); print(d[0]); print(total(c));
    fill(&c,10); print(c[1]); print(c[4]); set(&c,8); print(c[0]); print(a[0]);
}""", [13, 15, 12, 12, 3, 3, 65, 21, 40, 5, 8, 10]
# A function that reads elements of its arrays runs once per element, one that sums a whole array is a launch.
PROGRAMS["arrays of an element function"] = """struct Flow { float x; float y; };
Array<Flow,2> u(3,4); Array<float> out(12); Array<int> kept(12); Array<int> all(12); Array<int> few = {7,9};
gpu Flow mixed(Flow a, Flow b, float t) { return Flow{a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t}; }
gpu Flow at(Array<Flow,2> field, float v, float u) {
    int y = clamp(int(floor(v)),0,field.length(0)-1); int x = clamp(int(floor(u)),0,field.length(1)-1);
    int r = min(x+1,field.length(1)-1);
    return mixed(field[y,x],field[y,r],u-x);
}
gpu float slope(Array<Flow,2> w, int y, int x) { return at(w,y,x+0.5).x-at(w,y,x).x+at(u,y,x).y*0; }
gpu bool inside(Array<int> a, int i) { return i < a.length(); }
gpu int item(Array<int> a, int i) { if (inside(a,i)) return a[i]; return -1; }
gpu int span(Array<int> a, Array<int> b, int i) { int s = 0; for (int j=0; j<=i; ++j) s += item(a,j)*item(b,j); return s; }
gpu bool even(int x) { return x%2 == 0; }
gpu void fill(Array<Flow,2>& u) { parallel for (int y, int x : range(u.length(0),u.length(1))) u[y,x] = Flow{y*x,x}; }
gpu void slopes(Array<Flow,2> u, Array<float>& to) { parallel for (int i : range(to.length())) to[i] = slope(u,i/4,i%4); }
gpu void choose(Array<int> from, Array<int>& to) { to = filter(from,even); }
gpu void look(Array<int> a, Array<int>& to) { parallel for (int i : range(to.length())) to[i] = item(a,i)+10*span(few,a,i%2); }
gpu void shift(Array<int>& a) { parallel for (int i : range(a.length())) a[i] = item(a,i+1); }
gpu void twice(Array<int>& a) { parallel for (int i : range(a.length())) { a[i] = a[i]+1; a[i] = same(a,i)*2; } }
gpu int same(Array<int> a, int i) { return a[i]; }
gpu float energy(Array<Flow,2> u) { return sum(map(u,size)); }
gpu float size(Flow f) { return f.x+f.y; }
cpu void main() {
    fill(&u); slopes(u,&out); print(out[5]); print(out[10]); print(out[11]); print(energy(u));
    Array<Flow,2> v(3,4); slopes(v,&out); print(out[10]);
    for (int i=0; i<12; ++i) all[i] = i*i;
    choose(all,&kept); print(kept.length()); Array<int> seen(8); look(kept,&seen);
    for (int i=0; i<8; ++i) print(seen[i]);
    shift(&seen); print(seen[0]); print(seen[7]); twice(&seen); print(seen[7]); print(seen[0]);
    print(item(all,3)); print(item(kept,6)); print(span(few,all,1)); print(at(u,2,1.5).x); print(inside(kept,5));
}""", [0.5, 1.0, 0.0, 36.0, 0.0, 6, 0, 364, 16, 396, 64, 460, -1, 359, 364, -1, 0, 730, 9, -1, 9, 3.0, 1]
PROGRAMS["single values of an entry"] = """Array<int> a = {3,0,4}; Array<int> few(3); int n = 5; int m = 0; float x = 0.5;
gpu int item(Array<int> a, int i) { if (i < a.length()) return a[i]; return -1; }
gpu bool some(int v) { return v > 0; }
struct P { int a; int k; };
gpu int larger(P p) { return max(p.a,p.k); }
gpu int copied(Array<int> x, Array<int>& to) { to = x; return x[0]; }
gpu void one() { m = item(a,2)+larger(P{1,0}); }
gpu void mixed(int k) { few = filter(a,some); n = item(few,k)+n; x = n*0.5+x; m = few.length(); }
gpu void after() { a = map(a,plus); n = a[0]; a = map(a,plus); m = n+a[0]; }
gpu int plus(int v) { return v+n; }
cpu void main() {
    one(); print(m); mixed(1); print(n); print(x); print(m); mixed(2); print(n); print(x);
    after(); print(n); print(m); print(a[1]); print(copied(a,&few)); print(few[1]); print(larger(P{2,7}));
}""", [5, 9, 5.0, 2, 8, 9.0, 11, 33, 19, 22, 19, 7]
PROGRAMS["expressions as values of scatterAdd"] = """Array<int> k = {1,1,3}; Array<int> b(4); int g = 2;
gpu void add(int n) { scatterAdd(k,n+1,&b); }
gpu void more(int n) { scatterAdd(k,n*g+b[1],&b); }
cpu void main() { add(1); print(b[1]); more(3); print(b[1]); print(b[3]); }
""", [4, 24, 12]
PROGRAMS["arguments that the callee changes"] = """Array<int> data = {5,1,2,3};
gpu void twice(auto& dst, auto x) {
    parallel for (int i : range(4)) { dst[i] = dst[i] + x; }
    parallel for (int i : range(4)) { dst[i] = dst[i] * x; }
}
gpu void run() { twice(&data,data[0]); }
cpu void main() { run(); for (int i=0; i<4; ++i) print(data[i]); }
""", [50, 30, 35, 40]
# An expanded call uses the values that its arguments had at the call, and evaluates each of them.
CALLED = """Array<int> a = {3,1,4,1,5}; Array<int> b(5); int n = 2;
gpu int at(Array<int> u, int i) { return u[i]; } gpu int half(int x) { return x/2; } gpu int dbl(int x) { return 2*x; }
gpu int plus(int x, int k) { return x+k; } gpu bool big(int x) { return x > 1; }
gpu int ofArray(int x) { return x+a[0]; } gpu int ofGlobal(int x) { return x+n; }
gpu void scale(Array<int>& x, int k) { FILLx[i] = x[i]*k; FILLx[i] = x[i]+k; }
gpu void fill(auto& y, int k) { parallel for (int i : range(k)) y[i] = k; }
gpu void set(auto& y, auto k) { n = 50; FILLy[i] = k+n; }
gpu void swap(auto s, auto& x, auto& y) { FILLx[i] = x[i]*10; n = 50; FILLy[i] = s[i]; }
gpu void after(auto s, auto& x, auto& y) { y = s; x = map(x,dbl); n = 9; }
gpu void hidden(auto s, auto& y) { a = map(a,dbl); y = s; }
gpu void lane(auto s, auto& x, auto& y) { FILL{ x[i] = 7; y[i] = s[i]; } }
gpu void own(auto s, auto& x) { FILLx[i] = s[4-i]; }
gpu void both(auto s, auto& x) { x = map(s,x,plus); }
gpu void twice(auto s, auto& x, auto& y) { swap(map(s,plus,n),&x,&y); swap(s,&y,&x); }
gpu void nothing(auto s, auto k) { FILLb[i] = s[i]; }
gpu void run(Array<int> c, int j) { BODY }
cpu void main() { Array<int> c = {1,1,1,1,1}; run(c,6); for (int i=0; i<5; ++i) { print(a[i]); print(b[i]); } print(n); }
""".replace("FILL", "parallel for (int i : range(5)) ")
for _name, (_body, _a, _b, _n) in {
        "helper": ("scale(&a,at(a,0));", [12, 6, 15, 6, 18], [0]*5, 2),
        "helper as length": ("fill(&b,at(a,2)); fill(&a,half(j));", [3, 3, 3, 1, 5], [4, 4, 4, 4, 0], 2),
        "global": ("set(&b,n+1);", [3, 1, 4, 1, 5], [53]*5, 50),
        "global written by the caller": ("fill(&b,n+1); n = 7; fill(&a,n-5);", [2, 2, 4, 1, 5], [3, 3, 3, 0, 0], 7),
        "bool": ("nothing(a,true); set(&b,a[0] > 2 ? n : 0);", [3, 1, 4, 1, 5], [52]*5, 50),
        "stream": ("swap(map(a,dbl),&a,&b);", [30, 10, 40, 10, 50], [6, 2, 8, 2, 10], 50),
        "element in a stream": ("swap(map(c,plus,a[0]),&a,&b);", [30, 10, 40, 10, 50], [4]*5, 50),
        "global in a stream": ("swap(map(c,plus,n),&a,&b);", [30, 10, 40, 10, 50], [3]*5, 50),
        "reader before the write": ("after(map(c,ofArray),&a,&b);", [6, 2, 8, 2, 10], [4]*5, 9),
        "array that the callee names": ("hidden(a,&b);", [6, 2, 8, 2, 10], [3, 1, 4, 1, 5], 2),
        "stream that the callee names": ("hidden(map(a,dbl),&b);", [6, 2, 8, 2, 10], [6, 2, 8, 2, 10], 2),
        "write in the same iteration": ("lane(map(a,dbl),&a,&b);", [7]*5, [6, 2, 8, 2, 10], 2),
        "write in the same loop": ("own(map(a,dbl),&a);", [10, 2, 8, 2, 6], [0]*5, 2),
        "input under two names": ("both(a,&a); both(map(a,dbl),&a);", [18, 6, 24, 6, 30], [0]*5, 2),
        "nested": ("twice(map(a,dbl),&a,&b);", [6, 2, 8, 2, 10], [80, 40, 100, 40, 120], 50)}.items():
    PROGRAMS["argument: " + _name] = CALLED.replace("BODY", _body), [*(v for pair in zip(_a, _b) for v in pair), _n]
FAULTS["unused argument of an expanded call"] = CALLED.replace("BODY", "nothing(a,at(a,j));"), "E0201"
LATE = {"array": "swap(map(c,ofArray),&a,&b);", "global": "swap(map(c,ofGlobal),&a,&b);", "nested": "twice(map(c,ofArray),&a,&b);"}
PROGRAMS["arguments as lengths of two axes"] = """Array<int,2> m(3,4); Array<int,2> w(3,4);
gpu int one(int x) { return x+1; }
gpu void fill(Array<int,2>& m, int h, int w) { parallel for (int y, int x : range(h,w)) m[y,x] = 1; }
gpu void early(auto s, auto& x, auto& y) { y = map(s,one); x = map(x,one); parallel for (int i : range(s.length(1))) y[0,i] = 5; }
gpu void run() { fill(&m,m.length(0)-1,m.length(1)-1); early(m,&m,&w); }
cpu void main() { run(); print(m[1,2]); print(m[2,2]); print(m[1,3]); print(w[0,3]); print(w[1,1]); }""", [2, 1, 1, 5, 2]
SHRUNK = """Array<int> a = {3,1,4,1,5}; Array<int> b(5); gpu bool pos(int x) { return x > 1; }
gpu int f(int x) { return x*10+b[AT]; } gpu void run() { b = USE; }
cpu void main() { b[AT] = 7; run(); print(b.length()); print(b[2]); b = a; print(b[4]); }"""
PROGRAMS["map reads its shorter result"] = SHRUNK.replace("AT", "0").replace("USE", "map(filter(a,pos),f)"), [3, 57, 5]
PROGRAMS["map reads past its shorter result"] = SHRUNK.replace("AT", "4").replace("USE", "map(filter(a,pos),f)"), [3, 57, 5]
PROGRAMS["scan reads its shorter result"] = SHRUNK.replace("AT", "0").replace("USE", "scan(map(filter(a,pos),f))"), [3, 141, 5]
VECTORS["private matrix parameter"] = """Array<float> out(2);
gpu mat4 change(mat4 m) { m.x = m.y; m.z.w = 9; return m; }
gpu void run() {
    parallel for (int i : range(2)) {
        mat4 a = mat4(vec4(1),vec4(2),vec4(3),vec4(4));
        mat4 b = change(a);
        out[i] = b.x.x + b.z.w + a.x.x + a.z.w;
    }
}
cpu void main() { run(); print(out[0]); print(out[1]); }""", [15,15]

VECTORS["vector storage"] = """struct Cell { float a; vec3 p; float b; };
Array<vec3> v(3); Array<Cell> cells(3);
gpu vec3 swap(vec3 p) { p.zy = p.yz; return p; }
gpu void run() {
    parallel for (int i : range(3)) {
        cells[i] = Cell{float(i),swap(v[i]),i+10.0};
        cells[i].p.yx += vec2(5,6);
    }
    parallel for (int i : range(3)) v[i].zy = cells[i].p.xy;
}
cpu void main() {
    for (int i=0;i<3;++i) v[i]=vec3(i,i+1,i+2);
    run();
    for (int i=0;i<3;++i) {
        Cell r = cells[i]; print(r.a); print(r.p.z); print(r.b);
        print(v[i].x); print(v[i].y); print(v[i].z);
    }
}""", [0,1,10,0,7,6, 1,2,11,1,8,7, 2,3,12,2,9,8]

VECTORS["vector math"] = """Array<vec4> out(2);
gpu void run() {
    parallel for (int i : range(2)) {
        vec2 v = vec2(3,4); vec3 p = vec3(1,2,3);
        out[i] = vec4(length(v),distance(v,vec2(0)),dot(p,p),mix(p,vec3(3,4,5),0.5).y);
        out[i] = min(clamp(out[i],0.0,12.0),vec4(6,4,13,4));
    }
}
cpu void main() { run(); print(out[1].x); print(out[1].y); print(out[1].z); print(out[1].w); }""", [5,4,12,3]

VECTORS["private vector parameter"] = """Array<vec2> out(1);
gpu vec2 bump(vec2 v) { v.x += v.y; return v; }
gpu void run() {
    parallel for (int i : range(1)) {
        vec2 v = vec2(2,3);
        out[i] = bump(v) + v;
    }
}
cpu void main() { run(); print(out[0].x); print(out[0].y); }""", [7.0, 6.0]

VECTORS["vector argument"] = """vec4 v = vec4(1,2,3,4); Array<vec4> out(2);
gpu void fill(auto& y, auto c, auto m) { parallel for (int i : range(2)) y[i] = m*c; parallel for (int i : range(2)) y[i] += c; }
gpu void run() { fill(&out,-v,mat4(v,v,v,v)); fill(&out,out[1]*0+v,mat4(v,v,v,v)); }
cpu void main() { run(); print(out[1].x); print(out[1].w); }""", [11.0, 44.0]
PROGRAMS["expressions as lengths"] = """Array<int> a(5); Array<int> b(5); Array<int,2> g(2,3); int m = 3;
gpu int twice(int x) { return 2*x; }
gpu void run(int n, Array<int>& a) {
    parallel for (int i : range(n+1)) a[i] += 1;
    parallel for (int i : range(a.length()-1)) b[i] = a[i+1]+10;
    parallel for (int i : range(2*n-3)) b[i] += 100;
    parallel for (int i : range(a[0]+a[1])) b[i] += 1000;
    parallel for (int i : range(twice(m)-1)) b[i] += 10000;
    parallel for (int y, int x : range(n-1,m)) if ((x > 0) == (y > 0)) g[y,x] = x != y ? 1 : 7;
}
cpu void main() {
    run(3,&a);
    for (int i=0; i<5; ++i) { print(a[i]); print(b[i]); }
    print(g[0,0]); print(g[0,1]); print(g[1,0]); print(g[1,1]); print(g[1,2]);
}""", [1, 11111, 1, 11111, 1, 10111, 1, 10010, 0, 10000, 7, 0, 0, 7, 1]
PROGRAMS["bools and remainders"] = loop(
    """b[i] = a[i]; b[i] %= n+1; bool low = a[i] < 0; bool odd = a[i]%2 != 0;
        if (low != odd) b[i] += 100; if (low == false) b[i] += 1000;""",
    "int k = 17; k %= 5; print(k); bool p = k == 2; print(p == true); print(p != (k > 1));"), [
    -3, 1101, 1000, 1103, 98, 1000, 2, 1, 0]
PROGRAMS["whole write before an indexed write"] = """Array<int> p = {3,2,1,0}; Array<int> b(4); Array<int> g(4); int n = 4;
gpu void put() { parallel for (int i : range(4)) { g[i] = i; b[p[i]] = i; } }
gpu void add(Array<int>& y) { parallel for (int i : range(n)) { int t = (i*3)%4; g[i] = 6; y[t] = y[t]+i; } }
cpu void main() { put(); print(b[3]); print(g[3]); add(&b); print(b[3]); print(b[2]); print(g[3]); }""", [0, 3, 1, 3, 6]
PROGRAMS["reads of the own write"] = """Array<int> b(6);
gpu int own(int i) { return b[i]; }
gpu void grow() { parallel for (int i : range(b.length())) { b[i] = 3; b[i] += own(i); b[i] += own(i); } }
gpu void add() { parallel for (int i : range(b.length())) { int k = b[(i+1)%6]; b[i] = 3+k; b[i] += b[i]; } }
cpu void main() { grow(); print(b[0]); print(b[5]); add(); print(b[0]); print(b[5]); }""", [12, 12, 30, 30]
VECTORS["nested components"] = """struct P { vec4 a; vec2 b; };
Array<P> p(2); Array<vec4> v(2); Array<vec4> out(2);
gpu void run() { parallel for (int i : range(2)) {
    vec3 q = vec3(1,2,3); q.yx.x = 9; q.zy.xy = vec2(5,6); out[i].wzyx.yx = q.zyx.yx; out[i].bgr.zyx.x += 1; } }
cpu void show(vec4 v) { print(v.x); print(v.y); print(v.z); print(v.w); }
cpu void main() {
    vec4 q = vec4(1,2,3,4); q.yx.x = 9; show(q); q.yx.xy = vec2(8,7); q.wzy.zyx.y *= 2; show(q);
    v[0].yx.x = 5; v[0].yx.x += 1; v[0].wzyx.xw = vec2(3,4); show(v[0]);
    p[1].a.zyx.xz += vec2(5,6); p[1].b.gr.r = 7; show(p[1].a); print(p[1].b.yx.x); print(p[1].a.wzyx.zw.y);
    run(); show(out[1]);
}""", [1.0, 9.0, 3.0, 4.0, 7.0, 8.0, 6.0, 4.0, 4.0, 6.0, 0.0, 3.0, 6.0, 0.0, 5.0, 0.0, 7.0, 6.0, 1.0, 0.0, 6.0, 5.0]
ROW = "{0.1,-vec3(1,2,3)*0.1,mat4(vec4(vec3(1,2,3),4),vec4(vec2(5),vec2(6,true ? 7 : 8)),vec4(1),vec4(0)),7/2}"
VECTORS["constant vectors"] = f"""struct R {{ float w; vec3 v; mat4 m; int k; }};
R one = {ROW}; vec3 fill = vec3(1); vec4 nested = vec4(vec3(1,2,3),4); vec2 low = vec2(2,1)/2;
R other = 1 > 2 ? R{ROW.replace('0.1', '9')} : R{ROW};
Array<R> rows = {{ {ROW}, {ROW} }}; Array<vec4> out(2);
gpu void run() {{ parallel for (int i : range(2)) {{
    R r = {ROW}; if (i == 0) r = one; out[i] = r.m*vec4(1,1,0,0)+vec4(r.v,r.w)+vec4(r.k)+vec4(fill,0)+nested+vec4(low,-low);
}} }}
cpu void show(R r) {{ vec4 p = r.m*vec4(1,1,0,0); print(r.w); print(r.v.z); print(p.x); print(p.w); print(r.k); }}
cpu void main() {{
    R here = {ROW}; show(one); show(other); show(here); show(rows[1]); run();
    for (int i=0; i<2; ++i) {{ print(out[i].x); print(out[i].y); print(out[i].z); print(out[i].w); }}
}}""", [0.1, -0.3, 6.0, 11.0, 3]*4 + [11.9, 13.3, 14.7, 17.6]*2
VECTORS["columns of matrices"] = """struct Look { float near; mat4 camera; };
Array<float> out(24);
Array<mat4> many(2);
Array<Look> looks(2);
const mat4 fixed = mat4(vec4(1,2,3,4),vec4(5,6,7,8),vec4(9,10,11,12),vec4(13,14,15,16));
mat4 square = mat4(vec4(1,2,0,0),vec4(0,1,0,0),vec4(0,0,1,3),vec4(0,0,0,1))*
    mat4(vec4(1,2,0,0),vec4(0,1,0,0),vec4(0,0,1,3),vec4(0,0,0,1));
float corner = mat4(vec4(1),vec4(2),vec4(3),vec4(4)).z.y;
gpu vec4 swap(mat4 m, vec4 v) { mat4 n = m; n.x = n.y; n.z.w = 100; return n*v; }
gpu void run(mat4 a, mat4 b) {
    parallel for (int i : range(1)) {
        mat4 c = a*b; vec4 v = vec4(1,2,3,4);
        out[0] = (c*v).x; out[1] = (a*(b*v)).x; out[2] = c.w.z; out[3] = a.y.xw.y; out[4] = swap(a,v).x;
        out[5] = swap(a,v).w;
        out[6] = many[1].y.z; out[7] = looks[1].camera.z.x; many[0].x = vec4(7); many[0].y.w = 8;
        looks[0].camera.w = vec4(9);
        out[8] = (a*b*v).w; out[9] = square.x.y; out[10] = dot(a.x,b.y);
        mat4 d = a; for (int k = 0; k < 2; ++k) d = d*b; out[11] = d.x.x;
    }
}
cpu void main() {
    many[0] = fixed; many[1] = fixed; many[1].y.z = 70; looks[1].camera = fixed; looks[1].camera.z = vec4(-1,-2,-3,-4);
    run(fixed, transpose(fixed));
    for (int i = 0; i < 12; ++i) print(out[i]);
    mat4 c = fixed*transpose(fixed); vec4 v = vec4(1,2,3,4);
    print((c*v).x); print(c.w.z); print(many[0].x.y); print(many[0].y.w); print(many[0].y.x);
    print(looks[0].camera.w.z); print(swap(fixed,v).w);
    c.y.zw = vec2(5,6); c.x.x += 1; print(c.y.w); print(c.x.x); print(corner); print(square.x.y); print((square*v).w);
}""", [
    3320.0, 3320.0, 440.0, 8.0, 94.0, 388.0, 70.0, -1.0, 4400.0, 4.0, 100.0, 9464.0,
    3320.0, 440.0, 7.0, 8.0, 5.0, 9.0, 388.0, 6.0, 277.0, 3.0, 4.0, 22.0]
PRODUCTS = {"mat4(vec4(1,2,3,4),vec4(5,6,7,8),vec4(9,10,11,12),vec4(13,14,15,16))*vec4(1,2,3,4)": [90.0, 100.0, 110.0, 120.0],
            "mat4(vec4(16777216),vec4(1),vec4(-16777216),vec4(1))*vec4(1)": [1.0]*4}
for _text, _lanes in PRODUCTS.items():
    VECTORS["constant product " + _text] = f"""vec4 g = {_text}; Array<vec4> out(1);
gpu void run() {{ parallel for (int i : range(1)) out[i] = {_text}; }}
cpu void show(vec4 v) {{ print(v.x); print(v.y); print(v.z); print(v.w); }}
cpu void main() {{ vec4 here = {_text}; run(); show(g); show(here); show(out[0]); }}""", _lanes*3
REJECTED = {
    **{f"auto function that {name}": (f"int n = 0; cpu int count() {{ n = n+1; return n; }} gpu auto f(auto x) {{ {body} }} "
                                      "cpu void main() { print(f(1)); }", message)
       for name, body, message in (("calls the CPU", "return x+count();", "count requires the CPU"),
                                   ("writes a global", "n = x; return x;", "Cannot assign to n"))},
    "recursion through an auto function": (loop("b[i] = f(i);", helpers="gpu int f(int x) { return x > 0 ? g(x-1) : 0; } "
                                                "gpu auto g(auto x) { return f(x); }"), "Recursive GPU helper"),
    "recursion": (loop("b[i] = f(i);", helpers="gpu int f(int x) { return x > 0 ? f(x-1) : 0; }"), "Recursive GPU helper"),
    **{f"loops beside {entry}": (f"Array<int> a(4); {entry} parallel for (int i : range(4)) a[i] = i;",
                                 "Cannot mix top-level loops with function entries")
       for entry in ("cpu int f() { return 1; }", "gpu void f() { parallel for (int i : range(4)) a[i] = 1; }")},
    "lone dot": ("cpu void main() { float a = . ; }", ""),
    "list with a call": ("cpu int one() { return 1; } Array<int> a = {one(),2}; cpu void main() { }", "only call GPU functions that"),
    "list with a function of two statements": (
        "gpu float f(float x) { float y = x; return y; } Array<float> a = {f(1)}; cpu void main() { }",
        "elements of a can only call GPU functions that consist of one return"),
    "sum in an expression": ("gpu float f(Array<float> d) { return sum(d)/d.length(); } cpu void main() { }",
                             "Save the result over the whole array in a variable first"),
    "global in a constant": ("float q = 1; gpu float f(float x) { return x+q; } float a = f(1); cpu void main() { }",
                             "in f.*A constant expression cannot read q"),
    **{f"constant: {text}": (text + " cpu void main() { }", message) for text, message in (
        ("const int n;", "Expected =, got ;"), ("const int n = 1; int n = 2;", "Duplicate declaration n"),
        ("int q = 1; const int n = q;", "A constant expression cannot read q"),
        ("const int n = m; const int m = 1;", "A constant expression cannot read m"),
        ("const Array<int> a = {1,2};", "constant expression"),
        ("const int n = 1; cpu void f() { n = 2; }", "Invalid assignment target"),
        ("const int n = 1; cpu void f() { ++n; }", "Invalid assignment target"),
        ("const vec2 v = vec2(1); cpu void f() { v.x = 2; }", "Invalid assignment target"),
        ("const int n = 1; gpu void f(Array<int>& a) { n = sum(a); }", "scalar for reduction"),
        ("const int n = 1; cpu void f() { int n = 2; }", "Duplicate variable n, see <source>:1"),
        ("int q = 3; Array<int> a(q);", "A constant expression cannot read q"),
        ("Array<int> a(1/0);", "Invalid array length for a: division by zero"),
        ("const int n = 0; cpu void f() { Array<int> t(12/n); }", "Invalid array length for t: division by zero"),
        ("gpu int f(Array<int> a) { Array<int> t(1 << 40); t = a; return sum(t); }", "Invalid array length for t: shift"),
        ("cpu void f() { Array<int,2> t(65536,65536); }", "Invalid array length for t"),
        ("cpu vec4 f() { return vec4(1); } Image<vec4> a(f());", "constant expression"),
        ("const int n = 0; Array<int> a(n);", "Invalid array length for a"),
        ("const int n = 2; Array<int> a(1-n);", "Invalid array length for a"),
        ("Array<int> a(2.5);", "Invalid array length for a"), ("Array<int,3> a(2048,1024,1024);", "Invalid array length for a"))},
    "hidden counter": ("Array<int> k(2); gpu int f(int x) { int s = 0; for (int k=0; k<x; ++k) s += abs(k); return s; } "
                       "cpu void main() { print(f(1)); }", "Duplicate variable k"),
    "region as a value": ("int r = 0; gpu int f(Array<int> x) { return sum(x); } "
                          "gpu void f(auto x, auto& y) { parallel for (int i : range(1)) y[i] = x[i]; } "
                          "gpu void go(Array<int> a, Array<int>& b) { r = f(a,&b); } cpu void main() { }", "f has no return value"),
    "region in a map": ("gpu void f(auto x) { parallel for (int i : range(1)) { } } "
                        "gpu void go(Array<int> a, Array<int>& b) { b = map(a,f); } cpu void main() { }", "f has no return value"),
    "list with a later call": ("Array<int> a = {-one(1),2}; gpu int one(int x) { return x; } cpu void main() { }", ""),
    "arms": (loop("float x = i > 1 ? n : 0.5;"), "Invalid conditional"),
    "break": (loop("break;"), "break requires a sequential loop"),
    "fragment": (DRAWN.replace("f.emit(", "{ if (f.p.x > 0) continue; f.emit(").replace("xyz);", "xyz); }"), "Use discard"),
    "position in a helper": (DRAWN.replace("gpu void draw", "gpu auto shade(auto f) { return vec3(f.pixel,0); } gpu void draw")
                             .replace("f.emit((paint*(f.tint*vec4(0,0,0,1))).xyz)", "f.emit(shade(f))"),
                             "Unknown field pixel on Corner.*Pass f.pixel as an argument"),
    "grid list": ("cpu void main() { Array<int,2> a = {1,2}; }", "one-dimensional"),
    "empty list": ("cpu void main() { Array<int> a = {}; }", "at least one"),
    "text target": ('cpu void main() { string s = "a"; s[0] = 1; }', "Invalid assignment"),
    "helper continue": ("gpu int f(int x) { continue; return x; } cpu void main() { }", "continue requires a sequential loop"),
    "computed global": ("mat4 m = transpose(mat4(vec4(1),vec4(1),vec4(1),vec4(1))); cpu void main() { print(m*vec4(1) == m*vec4(1)); }",
                        "Invalid"),
    **{f"constant {text}": (f"cpu int f() {{ return 1; }} {kind} a = {text}; cpu void main() {{ }}", message)
       for kind, text, message in (
           ("int", "1/0", "division by zero"), ("int", "1%0", "division by zero"), ("int", "int(3e9)", "range of int"),
           ("int", "(-2147483647-1)/-1", "range of int"), ("int", "1<<32", "shift count"), ("float", "1e39", "range of float"),
           ("float", "exp(99.0)", "range of float"), ("float", "sqrt(-1.0)", "Invalid initializer"),
           ("int", "f()", "constant expression"), ("float", "seconds()", "constant expression"))},
    "constant row": ("struct V { vec2 p; }; Mesh<V> m = { {vec2(1)}, {vec2(1)}, {vec2(1/0)} }; cpu void main() { }",
                     "vertex 2 of m: division by zero"),
    "bool field": ("struct S { bool b; }; cpu void main() { }", "Unsupported field"),
    "record of a whole array": ("struct P { int n; }; gpu P f(Array<int> a) { return P{sum(a)}; } cpu void main() { }",
                                "Expected an array or scalar GPU result"),
    "write in an element function": (loop("b[i] = at(a,i);", helpers="gpu int at(Array<int> x, int i) { x[i] = 1; return 1; }"),
                                     "Cannot assign to x"),
    "whole array in a loop": (loop("b[i] = all(a);", helpers="gpu int all(Array<int> x) { return sum(x); }"),
                              "Calls returning storage require a whole GPU entry"),
    "choice of arrays": (loop("b[i] = at(n > 1 ? a : b,i);", helpers="gpu int at(Array<int> x, int i) { return x[i]; }"),
                         "Expected the name of an array"),
    "counter named like an array": (loop("b[i] = f(i);", "", "gpu int f(int n) { for (int a=0; a<n; ++a) n; return 0; }"),
                                    "Duplicate variable a"),
    "list in a shader": (loop("b[i] = at({1,2},i);", helpers="gpu int at(Array<int> x, int i) { return x[i]; }"),
                         "Expected an expression, got {"),
    "return in a loop": (loop("if (i == 2) return; b[i] = i;"), "Use continue"),
    "return with a value": ("cpu void f() { return 1; } cpu void main() { f(); }", "Expected void, got i32"),
    "return without the value": ("cpu int f() { return; } cpu void main() { print(f()); }", "Expected an expression, got ;"),
    "list for a number": ("cpu int f(int a) { return a; } cpu void main() { print(f({1,2})); }", "Expected an expression, got {"),
    "later return of another type": (loop("b[i] = f(i);", helpers="gpu auto f(auto x) { if (x > 1) return 1; return 0.5; }"),
                                     "Expected i32, got f32"),
    "recursive auto function": (loop("b[i] = f(i);", helpers="gpu auto f(auto x) { return x > 3 ? x : f(x+1); }"), "Recursive"),
    "auto function and its call": (loop("b[i] = f(i);", helpers="gpu auto f(auto x) { return x.w; }"),
                                   "Unknown field w on i32(?s:.*)expanded from <source>:4.* in run"),
    "stream on the CPU": ("gpu auto f(auto x) { return map(x,g); } gpu int g(int x) { return x; } Array<int> a(2); "
                          "cpu void main() { Array<int> b = f(a); }", "Cannot call a shader helper"),
    "sampler": ("""cpu void main() { Depth z(1); print(shadowTest(z,mat4(vec4(1),vec4(1),vec4(1),vec4(1)),vec3(1),vec3(1))); }""",
                "shader helper from the CPU"),
}

# Every name in the compiler. ZERO stands for a sum over all of them that is zero.
SOURCES, LIBRARY = ("".join(p.read_text(encoding="utf8") for p in sorted((tools.HERE / folder).glob(files)))
                    for folder, files in (("compiler", "*.[ch]pp"), ("lib", "*.vg")))
NAMES = sorted(set(re.findall(r"\b(?:vg|gl_)\w*", SOURCES)) - set(re.findall(r"(\w+)\(", LIBRARY))
               | {"vgHost_twice", "vgStep0", "vgPartial0", "vgOutput1", "vgOut_run", "i", "lane", "Args"})
TYPES = ["Aggregate", "Cube", "Fragments", "Function", "Index", "Stream", "Target", "color", "i64", "ivec3", "sampled"]
NAMED = """Array<int> a(5); Array<int> b(5); Array<int> few; Array<int> ranks; Array<int,2> grid(2,3); int total = 0;
Array<int> keys = {0,1,0,1,1}; Array<int> bins = {4,5};
GLOBALS
gpu int twice(int q PARAMS) { LOCALS return 2*q + ZERO; }
gpu int next(int q PARAMS) { return q + 1 + SEEN; }
gpu bool large(int q PARAMS) { return q + SEEN > 2; }
gpu void run(int one PARAMS) {
    parallel for (int y, int x : range(2,3)) { LOCALS grid[y,x] = 10*y + twice(x ARGS) + ZERO; }
    b = map(a,next ARGS); ranks = scan(map(a,next ARGS)); few = filter(a,large ARGS); total = sum(map(a,next ARGS));
    SCATTER
}
cpu void fill(Array<int>& a PARAMS) { LOCALS for (int j=0; j<5; ++j) a[j] = j + ZERO; }
cpu void main() {
    fill(&a VALUES); run(1 VALUES);
    print(twice(3 VALUES)); print(total); print(few.length()); print(few[1]); print(b[4]); print(ranks[3]);
    print(grid[1,2]); print(bins[0]); print(bins[1]);
}"""


def named(kind):
    """The same program with the names of the compiler for its variables, functions or types."""
    parts = dict.fromkeys(("GLOBALS", "LOCALS", "PARAMS", "ARGS", "VALUES"), "")
    names = NAMES + TYPES*(kind == "record")

    def each(text):
        return "".join(text.format(name, k) for k, name in enumerate(names))

    use, declared = {
        "local": ("{}", {"LOCALS": "int {} = {}; "}),
        "parameter": ("{}", {"PARAMS": ", int {}", "ARGS": ",{}", "VALUES": ",{1}"}),
        "global": ("{}", {"GLOBALS": "int {} = {}; "}),
        "array": ("{}[0]", {"GLOBALS": "Array<int> {}(1); "}),
        "function": ("{}(0)", {"GLOBALS": "gpu int {}(int x) {{ return x+{}; }} "}),
        "field": ("s.{}", {"GLOBALS": "int {}; ", "LOCALS": "{1},"}),
        "record": ("s{1}.w", {"GLOBALS": "struct {} {{ int w; }}; ", "LOCALS": "{0} s{1} = {{{1}}}; "}),
    }[kind]
    parts |= {part: each(text) for part, text in declared.items()}
    if kind == "field":
        parts |= {"GLOBALS": f"struct S {{ {parts['GLOBALS']} }};", "LOCALS": f"S s = {{ {parts['LOCALS'][:-1]} }};"}
    zero = " + ".join(use.format(name, k) for k, name in enumerate(names))
    parts["ZERO"] = f"({zero} - {0 if kind == 'array' else sum(range(len(names)))})"
    parts["SEEN"] = "0" if parts["LOCALS"] else parts["ZERO"]
    parts["SCATTER"] = "scatterAdd(keys,one,&bins);" if kind != "parameter" else "".join(
        f"scatterAdd(keys,{name},&bins); " for name in ("vgIndex", "vgIteration", "vgItem"))
    return re.sub("|".join(parts), lambda m: parts[m[0]], NAMED)


class BasicsTest(unittest.TestCase):
    def test_element_parameters_are_private(self):
        source = """struct Point { int x; int y; };
gpu float fold(float x) { if (x >= 0.5) x -= 1; return x; }
gpu auto plus(auto x) { x = x+3; return x; }
gpu int pair(int x, int y) { x = plus(x); return x*10+y; }
gpu Point change(Point p) { p.x += p.y; return p; }
gpu int check(int i) {
    Point p = Point{i, 5};
    Point q = change(p);
    return pair(i, i) + p.x + q.x;
}
Array<float> out(2);
Array<int> ids(2);
gpu void run() {
    parallel for (int i : range(2)) {
        float x = 0.25 + 0.5*i;
        out[i] = fold(x) + plus(x) + x;
        ids[i] = check(i);
    }
}
cpu void main() {
    float x = 0.75;
    print(fold(x)); print(x); print(fold(0.25)); print(check(2));
    run(); print(out[0]); print(out[1]); print(ids[0]); print(ids[1]);
}"""
        expected = ([-0.25, 0.75, 0.25, 61, 3.75, 4.25, 35, 48], None)
        self.assertEqual(evaluate(source), expected)
        for target in APPLICATIONS:
            for fuse in (True, False):
                with self.subTest(target, fuse=fuse):
                    self.assertEqual(observe(source, target, {"fuse": fuse}), expected)

    def test_entry_parameters_are_read_only(self):
        for body in ("n = n+1; parallel for (int i : range(2)) a[i] = n;",
                     "parallel for (int i : range(2)) { n += 1; a[i] = n; }"):
            with self.subTest(body), self.assertRaisesRegex(ValueError, "E0101.*n.*local variable"):
                parse(f"Array<int> a(2); gpu void run(int n) {{ {body} }} cpu void main() {{ run(1); }}")
        with self.assertRaisesRegex(ValueError, "E0101.*n.*local variable"):
            parse("gpu int top(Array<int> a, int n) { n += 1; return sum(a); } "
                  "cpu void main() { Array<int> a(2); print(top(a, 1)); }")

    @each(("local", "parameter", "global", "array", "function", "field", "record"))
    def test_names(self, kind):
        n = sum(map(NAMES.index, ("vgIndex", "vgIteration", "vgItem"))) if kind == "parameter" else 1
        expected = [6, 15, 2, 4, 5, 10, 14, 4+2*n, 5+3*n], None
        source = named(kind)
        self.assertEqual(evaluate(source), expected)
        for target in APPLICATIONS:
            for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    self.assertEqual(observe(source, target, options), expected)

    def test_reserved_functions(self):
        """A program cannot declare functions with these names."""
        for name in ("print", "clear", "present", "target", "depthOnly", "seconds", "nextFrame", "vec2"):
            for stage in ("cpu", "gpu"):
                with self.subTest(name, stage=stage), self.assertRaisesRegex(ValueError, f"E0101.*{name}"):
                    parse(f"{stage} int {name}(int x) {{ return x; }} cpu void main() {{ print(1); }}")

    def test_library_calls_its_own(self):
        """A function or record of the program never changes what a library function does."""
        source = """Array<int> a = {3,-1,4}; Array<int> b(3); Array<int> c(3); Array<int> d(5); int n = 0; int m = 0;
gpu bool pos(int x) { return x > 0; } gpu int inc(int x) { return x+1; } OWN
gpu void run() { USES } cpu void main() { run(); }"""
        uses = {"filter": "b = filter(a,pos);", "scan": "c = scan(a);", "dot": "n = dot(a,a);", "max": "m = max(a);",
                "exclusive": "exclusive(a,&c);", "scatterAdd": "scatterAdd(b,1,&d);"}
        kinds = ("gpu int NAME(int x) { return x; }", "gpu auto NAME(auto x) { return x; }", "struct NAME { int x; };",
                 "gpu int NAME(Array<int> x) { parallel for (int i : range(1)) b[i] = x[i]; return 5; }",
                 "gpu Array<int> NAME(Array<int> x) { return filter(x,pos); }")
        compiled = cache(products)  # Names that are not in uses have the same program to compare with.
        for name in ("sum", "scan", "map", "dot", "max", "publish", "merge", "range", "length", "filter", "dst", "key",
                     "lane", "exclusive", "scatterAdd", "vgSum", "vgCompact"):
            text = source.replace("USES", " ".join(use for k, use in uses.items() if k != name))
            for kind in kinds if name != "filter" else kinds[:4]:
                with self.subTest(name, kind=kind):
                    own, other = (compiled(text.replace("OWN", kind.replace("NAME", new)))
                                  for new in (name, "other"))
                    self.assertEqual(own, other)

    @each(PROGRAMS)
    def test_values(self, name, source, expected):
        self.assertEqual(evaluate(source), (expected, None))
        for target in APPLICATIONS:
            for options in ({}, {"reference": True}) if target == "vulkan" else ({},):
                with self.subTest(target=target, options=options):
                    check("basics " + name, source, target, options)

    def test_constants(self):
        source, expected = constants(CONSTANTS)
        for source, expected in ((source, expected), FOLDED):
            self.assertEqual(mismatch(evaluate(source), (expected, None)), "")
            for target in APPLICATIONS:
                with self.subTest(target=target):
                    self.assertEqual(mismatch((expected, None), observe(source, target, {})), "")

    def test_not_constant(self):
        for kind, texts in NOT_CONSTANT.items():
            for text in texts:
                with self.subTest(text), self.assertRaisesRegex(ValueError, "E0101.*Invalid initializer for g"):
                    parse(f"cpu int f() {{ return 77; }} {kind} g = {text}; cpu void main() {{ }}")

    def test_mesh_rows_are_packed_like_globals(self):
        source = f"""struct R {{ float w; vec3 v; mat4 m; int k; }};
R one = {ROW}; Mesh<R> rows = {{ {ROW}, {ROW}, {ROW} }};
gpu void lift() {{ parallel for (auto r : rows.vertices) r.w += one.w; }}
cpu void main() {{ lift(); }}"""
        files = products(source).files
        self.assertEqual(files["meshes.bin"], files["globals.bin"]*3)

    @each(FAULTS)
    def test_faults(self, name, source, code):
        self.assertEqual(evaluate(source)[1], code)
        for target in APPLICATIONS:
            with self.subTest(target=target):
                check("basics " + name, source, target, {})

    def test_late_readers(self):
        """A function in a stream must not read a changed variable, because it cannot get the old value from a copy."""
        for name, body in LATE.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "E0103(?s:.*)before its last call of of"):
                parse(CALLED.replace("BODY", body))

    def test_library_constants_stay_inside(self):
        with tools.library((tools.LIB / "prelude.vg").read_text(encoding="utf8") + """
const int four = 4;
const int eight = 2*four;
gpu int octuple(int x) { return x*eight; }
"""):
            program = parse("const int four = 5; int k = octuple(four); cpu void main() { int eight = k; print(k); }")
            self.assertEqual(program.values["k"].name, "40")
            with self.assertRaisesRegex(ValueError, "Unknown variable eight"):
                parse("cpu void main() { print(eight); }")

    def test_rejected(self):
        for name, (source, message) in REJECTED.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "E0101.*(?s:.*)" + message):
                parse(source)

    @each(VECTORS | {"camera": (PERSPECTIVE, [0.3, 0.4, 8.45, 8.45, 3.0, -2.0, 1.0, 1.0,
                                              1.0, 1.0, 1.0, 1.0, 0.2140411, 0.0015480, 1.0])})
    def test_vectors(self, name, source, expected):
        if name != "camera":  # The interpreter does not have perspective().
            self.assertEqual(mismatch(evaluate(source), (expected, None)), "")
        if "mat4" in source and name != "camera":  # camera uses matrices only on the CPU.
            with self.assertRaisesRegex(ValueError, "E0102.*in a GPU function"):
                parse(source, target="native")
        else:
            self.assertEqual(mismatch((expected, None), observe(source, "native", {})), "")
            if "gpu void" not in source:
                source = launched(source)
        if DEVICE:
            for options in ({}, {"reference": True}):
                with self.subTest(options=options):
                    self.assertEqual(mismatch((expected, None), observe(source, "vulkan", options)), "")

    def test_block(self):
        """Up to 128 bytes are push constants (storage class 9) on every device, more are a storage buffer (12)."""
        for name, size, storage in (("full block", 128, 9), ("one word more", 132, 12), ("wide block", 264, 12)):
            with self.subTest(name):
                files = products(VECTORS[name][0]).files
                words = memoryview(files["0.comp.spv"]).cast("I")
                args = next(words[i+1] for i in range(len(words)) if bytes(words[i+2:i+4]) == b"Args\0\0\0\0")
                variable = next(i for i, word in enumerate(words) if word == 4 << 16 | 59 and words[i+2] == args)
                self.assertEqual((len(files["globals.bin"]), words[variable+3]), (size, storage))

    @unittest.skipUnless(DEVICE, "Set VG_TEST_VULKAN to test drawing")
    def test_draw(self):
        path = tools.example("views.vg")
        cases = {"tint": (DRAWN, *[bytes((255, 0, 255, 255))]*2),
                 "halves": (HALVES, bytes((255, 0, 0, 255)), bytes((0, 0, 255, 255)))}
        for (name, (text, left, right)), options in product(cases.items(), ({}, {"reference": True})):
            source = 'import "../../lib/graphics.vg";\n' + text
            with (self.subTest(name, options=options), tempfile.TemporaryDirectory() as tmp,
                    redirect_stdout(io.StringIO())):
                image = tools.render(source, Path(tmp), DEVICE, source_path=path, **options)
                self.assertEqual((image[:4], image[-4:]), (left, right))


if __name__ == "__main__":
    unittest.main()
