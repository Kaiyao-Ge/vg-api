"""Images as two-dimensional arrays: values, versions, stored formats and required errors."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

from . import tools
from .cases import each
from .differential import observe
from .gpu import GpuTest
from .programs import parse, products
from .reference import evaluate
from .shaders import instructions

# Loops read an image back into an array, because CPU code has no pixels to index.
SHOW = """
Array<float> out(64);
gpu void read(Image<vec4> a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) {
        out[(y*a.length(1)+x)*4] = a[y,x].x;
        out[(y*a.length(1)+x)*4+1] = a[y,x].y;
        out[(y*a.length(1)+x)*4+2] = a[y,x].z;
        out[(y*a.length(1)+x)*4+3] = a[y,x].w;
    }
}
gpu void lane(Image<float> a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) out[y*a.length(1)+x] = a[y,x];
}
cpu void show(int n) { for (int i=0; i<n; ++i) print(out[i]); }
gpu void fill(Image<vec4>& a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] = vec4(x,y,10*y+x,1.0);
}
gpu void ramp(Image<float>& a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] = float(10*y+x);
}
"""


def step(body, *, size="2,3", ramp=True, call="step(&a);", span="a.length(0),a.length(1)"):
    """Run BODY over one float image and show it."""
    return SHOW + f"""
gpu void step(Image<float>& a) {{ parallel for (int y, int x : range({span})) {{ {body} }} }}
cpu void main() {{
    Image<float> a({size});
    {"ramp(&a);" if ramp else ""}
    {call}
    lane(a);
    show(a.length());
}}
"""


def rounded(kind, *values):
    """Store values in one image and read them back."""
    pixels = " ".join(f"if (x == {i}) a[y,x] = {v};" for i, v in enumerate(values))
    return SHOW + f"""
gpu void store(Image<float>& a) {{ parallel for (int y, int x : range(1,{len(values)})) {{ {pixels} }} }}
cpu void main() {{ Image<{kind}> a(1,{len(values)}); store(&a); lane(a); show({len(values)}); }}
"""


def halves(x):
    """Returns the half floats just below and above a value, the nearest first. A device may store either one."""
    bits, = struct.unpack("H", struct.pack("e", x))
    near, up, down = (struct.unpack("e", struct.pack("H", bits + i))[0] for i in (0, 1, -1))
    return near, (up if abs(near) < abs(x) else down)


def at(expression, *values, image="a"):
    """Evaluate EXPRESSION with U set to each value, for an image with rows 0 1 2 3 and 10 11 12 13."""
    lines = " ".join(f"if (i == {i}) out[i] = {expression.replace('U', v)};" for i, v in enumerate(values))
    return SHOW + f"""
gpu void see(Image<float> a) {{ parallel for (int i : range({len(values)})) {{ {lines} }} }}
cpu void main() {{ Image<float> a(2,4); ramp(&a); see({image}); show({len(values)}); }}
"""


PROGRAMS = {
    "clear": (SHOW + """
Depth z(1,2);
gpu void deep(Depth d) { parallel for (int x : range(2)) out[2+x] = d[0,x]; }
cpu void wipe(Image<float>& a, float v) { clear(a, v); }
cpu void main() {
    Image<float> a(1,2);
    clear(a, 3);
    Image<float> b = a;
    wipe(&a, 4.0);
    lane(b); show(2);
    lane(a); show(2);
    Depth old = z;
    clear(z, 0.25);
    deep(z); show(4);
    deep(old); show(4);
}
""", [3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.25, 0.25, 4.0, 4.0, 1.0, 1.0]),
    "zero at first": (SHOW + "cpu void main() { Image<vec4> a(1,2); read(a); show(8); }", [0.0]*8),
    "global": (SHOW + """
Image<vec4> a(1,2);
gpu void run() { parallel for (int y, int x : range(1,2)) a[y,x] = vec4(x,2.0,3.0,4.0); }
cpu void main() { run(); read(a); show(8); print(a.length()); print(a.length(1)); }
""", [0.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 2, 2]),
    "two components": (SHOW + """
gpu void swap(Image<vec2> a, Image<vec2>& b) {
    parallel for (int y, int x : range(1,2)) b[y,x] = a[y,x].yx + vec2(x,0.5);
}
gpu void first(Image<vec2> a) { parallel for (int x : range(2)) { out[2*x] = a[0,x].x; out[2*x+1] = a[0,x].y; } }
cpu void main() { Image<vec2> a(1,2); Image<vec2> b(1,2); swap(a,&b); swap(b,&a); first(a); show(4); }
""", [0.5, 0.5, 1.5, 1.5]),
    "in place": (step("a[y,x] = a[y,x]*2.0 + 1.0;"), [1.0, 3.0, 5.0, 21.0, 23.0, 25.0]),
    "neighbours": (step("if (x > 0) a[y,x] += a[y,x-1]; if (y > 0) a[y,x] -= a[y-1,x];"),
                   [0.0, 1.0, 3.0, 10.0, 20.0, 21.0]),
    "partial": (step("if (x == 1) a[y,x] = 7.0;"), [0.0, 7.0, 2.0, 10.0, 7.0, 12.0]),
    "smaller range": (step("a[y,x+1] = 7.0;", span="1,2"), [0.0, 7.0, 7.0, 10.0, 11.0, 12.0]),
    "components": (SHOW + """
gpu void step(Image<vec4>& a) {
    parallel for (int y, int x : range(1,2)) { a[y,x].y = 5.0; a[y,x].zw = a[y,x].yx; a[y,x].x += 0.5; }
}
cpu void main() { Image<vec4> a(1,2); fill(&a); step(&a); read(a); show(8); }
""", [0.5, 5.0, 5.0, 0.0, 1.5, 5.0, 5.0, 1.0]),
    "layers in a helper": (SHOW + """
gpu float pick(Images<float> m, int k, vec2 uv) { return sample(m[k],uv) + m[k][1,0] + m.length(0); }
gpu void see(Images<float> m) { parallel for (int i : range(2)) out[i] = pick(m,i,vec2(0.25)); }
cpu void main() { Images<float> m(2,2,2); Image<float> a(2,2); ramp(&a); m[1] = a; see(m); show(2); }
""", [2.0, 12.0]),
    "ping pong": (SHOW + """
gpu void shift(Image<float> a, Image<float>& b) {
    parallel for (int y, int x : range(1,4)) b[y,x] = x > 0 ? a[y,x-1] : 9.0;
}
cpu void main() {
    Image<float> a(1,4); Image<float> b(1,4);
    ramp(&a);
    for (int i=0; i<3; ++i) { shift(a,&b); a = b; }
    lane(a); show(4);
}
""", [9.0, 9.0, 9.0, 0.0]),
    "same argument": (SHOW + """
gpu void shift(Image<float> a, Image<float>& b) {
    parallel for (int y, int x : range(1,4)) b[y,x] = x > 0 ? a[y,x-1] : 9.0;
}
cpu void main() { Image<float> a(1,4); ramp(&a); shift(a,&a); lane(a); show(4); }
""", [9.0, 0.0, 1.0, 2.0]),
    "value parameters": (SHOW + """
cpu Image<float> grown(Image<float> a) { Image<float> b = a; ramp(&b); return b; }
cpu void main() {
    Image<float> a(1,3);
    Image<float> b = grown(a);
    lane(a); show(3); lane(b); show(3);
}
""", [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]),
    "sizes at run time": (SHOW + """
cpu void main() {
    for (int n=1; n<4; ++n) {
        Image<float> a(n,n+1);
        ramp(&a); lane(a);
        print(a.length(0)); print(a.length(1)); print(a.length()); print(out[a.length()-1]);
    }
}
""", [1, 2, 2, 1.0, 2, 3, 6, 12.0, 3, 4, 12, 23.0]),
    "assignment takes the shape": (SHOW + """
cpu void main() {
    Image<float> a(1,2); Image<float> b(2,3);
    ramp(&b); a = b; print(a.length(0)); print(a.length(1)); lane(a); show(6);
}
""", [2, 3, 0.0, 1.0, 2.0, 10.0, 11.0, 12.0]),
    "helper takes pixels": (SHOW + """
gpu float twice(float v) { return v*2.0; }
gpu void step(Image<float>& a) { parallel for (int y, int x : range(1,3)) a[y,x] = twice(a[y,x]); }
cpu void main() { Image<float> a(1,3); ramp(&a); step(&a); lane(a); show(3); }
""", [0.0, 2.0, 4.0]),
    "half": (rounded("float", "0.1", "2049.0", "1.0/3.0", "0.3", "0.0-0.3", "0.5"),
             [halves(0.1), (2048.0, 2050.0), halves(1/3), halves(0.3), halves(-0.3), 0.5]),
    "f32": (rounded("float,f32", "0.1", "2049.0", "16777215.0"), [0.1, 2049.0, 16777215.0]),
    "unorm8": (rounded("float,unorm8", "0.2", "0.33", "7.0", "0.0-1.0"), [0.2, 84/255, 1.0, 0.0]),
    "four unorm8": (SHOW + """
gpu void step(Image<vec4>& a) { parallel for (int y, int x : range(1,1)) a[y,x] = vec4(0.33,2.0,0.4,0.6); }
cpu void main() { Image<vec4,unorm8> a(1,1); step(&a); read(a); show(4); }
""", [84/255, 1.0, 0.4, 0.6]),
    "format follows the value": (SHOW + """
gpu void store(Image<float>& a) { parallel for (int y, int x : range(1,1)) a[y,x] = 0.33; }
cpu void main() {
    Image<float,unorm8> a(1,1); Image<float,f32> b(1,1);
    store(&b); lane(b); show(1);
    b = a; store(&b); lane(b); show(1);
}
""", [0.33, 84/255]),
    "read srgb8": (SHOW + "cpu void main() { Image<vec4,srgb8> a(1,1); read(a); show(4); }", [0.0]*4),
    "linear": (at("sample(a,vec2(U,0.25))", "0.0", "0.125", "0.25", "0.5", "1.0", "0.0-3.0"),
               [0.0, 0.0, 0.5, 1.5, 3.0, 0.0]),
    "between rows": (at("sample(a,vec2(0.375,U))", "0.25", "0.5", "0.75"), [1.0, 6.0, 11.0]),
    "repeat": (at("tile(a,vec2(U,0.25))", "0.0", "0.125", "1.125", "0.0-0.125", "2.625"),
               [1.5, 0.0, 0.0, 3.0, 2.0]),
    "levels": (at("sample(a,vec2(0.25,0.5),U)", "0.0", "1", "2.0", "0.5", "9.0", image="mipmaps(a)"),
               [5.5, 5.5, 6.5, 5.5, 6.5]),
    "no levels": (at("sample(a,vec2(0.125,0.25),U)", "0.0", "3.0"), [0.0, 0.0]),
    "a write drops the levels": (SHOW + """
gpu void see(Image<float> a) { parallel for (int i : range(2)) out[i] = sample(a,vec2(0.25),float(i)); }
gpu void one(Image<float>& a) { parallel for (int i : range(1)) a[0,0] = 8.0; }
cpu void main() {
    Image<float> a(2,2);
    ramp(&a); a = mipmaps(a); see(a); show(2);
    Image<float> b = a;
    one(&a); see(a); show(2); see(b); show(2);
}
""", [0.0, 5.5, 8.0, 8.0, 0.0, 5.5]),
    "sample the old value": (step("a[y,x] = sample(a, vec2(0.5)) + a[0,0];", size="2,2"), [5.5]*4),
    "sample two and four": (SHOW + """
Image<vec2> v(1,2);
gpu void set(Image<vec2>& a) { parallel for (int x : range(2)) a[0,x] = vec2(x,4.0); }
gpu void see(Image<vec4> a) { parallel for (int i : range(1)) {
    out[0] = sample(v,vec2(0.5)).x; out[1] = sample(v,vec2(0.5)).y; out[2] = sample(a,vec2(0.5)).z; out[3] = sample(a,vec2(0.5)).w; } }
cpu void main() { Image<vec4> a(2,2); fill(&a); set(&v); see(a); show(4); }
""", [0.5, 4.0, 5.5, 1.0]),
    "image in a helper": (SHOW + """
gpu float last(Image<float> b) { return b[b.length(0)-1,b.length(1)-1] + float(b.length()) + sample(b,vec2(0.0)); }
gpu void step(Image<float>& a) { parallel for (int y, int x : range(2,3)) a[y,x] += last(a); }
cpu void main() { Image<float> a(2,3); ramp(&a); step(&a); lane(a); show(6); }
""", [18.0, 19.0, 20.0, 28.0, 29.0, 30.0]),
    "layers": (SHOW + """
gpu void see(Images<float> m, int k) {
    parallel for (int i : range(3)) {
        out[2*i] = m[i][1,1]; out[2*i+1] = sample(m[(i+k)%3],vec2(0.5));
    }
    parallel for (int i : range(1)) { out[6] = m[1].length(1); out[7] = m.length(0)*100+m[0].length(); }
}
cpu void main() {
    Images<float> m(3,2,2); Image<float> a(2,2);
    ramp(&a); m[2] = a;
    Images<float> old = m;
    m[0] = a; see(m,1); show(8); see(old,0); show(8);
    print(m.length()); print(m.length(2));
}
""", [11.0, 0.0, 0.0, 5.5, 11.0, 5.5, 2.0, 304.0, 0.0, 0.0, 0.0, 0.0, 11.0, 5.5, 2.0, 304.0, 12, 2]),
    "one layer": (SHOW + """
Images<float> m(1,1,1);
gpu void see() { parallel for (int i : range(1)) out[0] = m[0][0,0] + sample(m[i],vec2(0.5)); }
cpu void main() { Image<float> a(1,1); a = plus(a); m[0] = a; see(); show(1); }
cpu Image<float> plus(Image<float> a) { set(&a); return a; }
gpu void set(Image<float>& a) { parallel for (int i : range(1)) a[0,0] = 2.0; }
""".replace("Image<float> a) { set(&a); return a;", "Image<float> a) { Image<float> b = a; set(&b); return b;"), [4.0]),
    "layer formats": (SHOW + """
gpu void see(Images<vec4> m) { parallel for (int i : range(8)) {
    vec4 c = m[i/4][0,0]; out[i] = i%4 == 0 ? c.x : i%4 == 1 ? c.y : i%4 == 2 ? c.z : c.w; } }
gpu void set(Image<vec4>& a) { parallel for (int y, int x : range(1,1)) a[y,x] = vec4(1.0,0.0,7.0,0.33); }
cpu void main() {
    Image<vec4> a(1,1); set(&a);
    Images<vec4,srgb8> m(2,1,1); m[1] = a; see(m); show(8);
}
""", [0.0]*4 + [1.0, 0.0, 1.0, 84/255]),
    "levels of layers": (SHOW + """
gpu void see(Images<float> m) { parallel for (int i : range(4)) out[i] = sample(m[i/2],vec2(0.25),float(i%2)); }
cpu void main() {
    Images<float,f32> m(2,2,2); Image<float> a(2,2); ramp(&a);
    m[1] = a; m = mipmaps(m); see(m); show(4);
    m[0] = a; see(m); show(4);
}
""", [0.0, 0.0, 0.0, 5.5, 0.0, 0.0, 0.0, 0.0]),
}
SIDES = SHOW + """
Images<vec4> m(2,3,4); Array<int> w(1); Array<int,2> g(3,4);
gpu int side(Images<vec4> a, int k) { return k >= 0 && k < a.length(0) ? a[k].length(1) : 0-1; }
gpu void see(Images<vec4> a, int k) { BODY }
cpu void main() { Images<vec4> a(2,3,4); for (int k=FROM; k<=LAYER; ++k) { w[0] = k; see(a,k); show(1); print(g[2,3]); } }
"""


def sides(body, last, first=None):
    return SIDES.replace("BODY", body).replace("LAYER", str(last)).replace("FROM", str(last if first is None else first))


ONE = "parallel for (int i : range(1)) out[i] = "
# Loops that use the length of one axis of a layer, with the results in out[0] and g[2,3].
USES = {
    "height": (ONE + "a[k].length(0);", 3.0, 0), "width": (ONE + "m[k].length(1);", 4.0, 0),
    "pixels": (ONE + "a[k].length();", 12.0, 0), "element": (ONE + "m[w[i]].length(1);", 4.0, 0),
    "scalar": ("int n = a[k].length(0); " + ONE + "n+1;", 4.0, 0),
    "unused scalar": ("int n = a[k].length(0); " + ONE + "1;", 1.0, 0),
    "range": ("parallel for (int i : range(m[k].length(1))) out[i] = 2;", 2.0, 0),
    "element in a range": ("parallel for (int i : range(m[w[0]].length(0))) out[i] = 2;", 2.0, 0),
    "ranges": ("parallel for (int y, int x : range(a[k].length(0),a[k].length(1))) g[y,x] = 5;", 0.0, 5),
    "scalar ranges": ("int h = a[k].length(0); parallel for (int y, int x : range(h,4)) g[y,x] = h;", 0.0, 3),
}
for name, (body, *expected) in USES.items():
    PROGRAMS["side: " + name] = sides(body, 1, 0), expected*2
PROGRAMS["side of no layer"] = sides(ONE + "side(a,k)+m[1].length(0)*m[0].length(1);", 2, 1), [16.0, 0, 11.0, 0]
FACES = SHOW + """
gpu void set(Image<vec4>& a, vec4 left, vec4 right, vec4 down) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] = (x < a.length(1)/2 ? left : right) + y*down;
}
gpu void see(Images<vec4> sky, vec3 d, float level) {
    parallel for (int i : range(1)) {
        vec4 c = cube(sky,d,level);
        out[0] = c.x; out[1] = c.y; out[2] = c.z; out[3] = c.w;
    }
}
cpu void look(Images<vec4> sky, vec3 d, float level) { see(sky,d,level); show(4); }
"""


def looks(images, *directions, level="0.0"):
    """Sample one cube in several directions."""
    calls = " ".join(f"look(sky,vec3({d}),{level});" for d in directions)
    return FACES + f"cpu void main() {{ {images} {calls} }}"


# Face i holds i+1 in its left half and i+10 in its right half, and 100 more for each row.
SKY = """Images<vec4> sky(6,2,2); Image<vec4> a(2,2);
    for (int i=0; i<6; ++i) { set(&a, vec4(i+1,i,1,2), vec4(i+10,i,1,2), vec4(100,0,0,0)); sky[i] = a; }"""
FLAT = """Images<vec4> sky(6,4,4); Image<vec4> a(4,4);
    for (int i=0; i<6; ++i) { set(&a, vec4(i+1), vec4(i+1), vec4(0)); sky[i] = a; }"""
PROGRAMS |= {
    "cube axes": (looks(FLAT, "3,0,0", "0-3,0,0", "0,0.5,0", "0,0-1,0", "0,0,1", "0,0,0-9"),
                  [float(i) for i in range(1, 7) for _ in range(4)]),
    # The center of the upper right pixel of each face, by the table in the specification.
    "cube orientation": (looks(SKY, "2,1,0-1", "0-2,1,1", "1,2,0-1", "1,0-2,1", "1,1,2", "0-1,1,0-2"),
                         [x for i in range(6) for x in (i+10.0, float(i), 1.0, 2.0)]),
    "cube between pixels": (looks(SKY, "0,0,1", "4,0-1,0", "0-1,0-1,0-2"),
                            [59.5, 4.0, 1.0, 2.0, 80.5, 0.0, 1.0, 2.0, 115.0, 5.0, 1.0, 2.0]),
    "cube in helpers": (SHOW + """
Images<float> b(6,1,1);
gpu float look(Images<float> sky, vec3 d) { return cube(sky,d) + sky[2][0,0]; }
gpu float both(Images<float> a, vec3 d) { return look(a,d)*10.0 + look(b,d); }
gpu void see(Images<float> a) { parallel for (int i : range(2)) out[i] = both(a,vec3(0,1,0)); }
cpu void main() { Images<float> a(6,1,1); clear(a,3); clear(b,2); see(a); show(2); }
""", [64.0, 64.0]),
    "cube levels": (looks(SKY.replace("2,2)", "4,4)") + "sky = mipmaps(sky);", "0-1,1,4", level="1.0"),
                    [107.25, 4.0, 1.0, 2.0]),  # Level 0 holds 105 there.
    "cube without a level": (SHOW + """
Images<float> b(6,2,2);
gpu float up(vec3 d) { return cube(b,d) + b[2][0,0]; }
gpu void set(Image<float>& a, float v) { parallel for (int y, int x : range(2,2)) a[y,x] = v; }
gpu void see(Images<float> a) {
    parallel for (int i : range(2)) out[i] = up(vec3(0,1,0))*100.0 + cube(a,vec3(0,1,0))*10.0 + sample(a[i],vec2(0.5));
}
cpu void main() {
    Images<float> a(6,2,2); Image<float> one(2,2);
    for (int i=0; i<6; ++i) { set(&one,i); a[i] = one; set(&one,i+3); b[i] = one; }
    see(a); show(2);
}
""", [1020.0, 1021.0]),
    "grid of layers": (SHOW + """
Images<vec4> p(4,2,1); Images<vec4> q(4,1,2); Array<int> k(2);
gpu void see() { parallel for (int y, int x : range(p[k[0]].length(0), q[k[1]].length(1))) out[2*y+x] = 2*y+x; }
cpu void main() { k[1] = 1; see(); show(4); }
""", [0.0, 1.0, 2.0, 3.0]),
}
LAYERS = """
gpu void see(Images<float> m, int k) {{ parallel for (int i : range(2)) out[i] = {}; }}
cpu void main() {{ Images<float> m(3,2,2); Image<float> a({}); m[0] = a; see(m,3); show(2); }}
"""
# The parameter of the helper has the name of the image that the loop writes.
PROGRAMS["same name"] = SHOW + """
Image<float> s(1,4); Image<float> d(1,4);
gpu float get(Image<float> a, int x) { return a[0,x]*10.0; }
gpu void copy(Image<float> src, Image<float>& a) { parallel for (int y, int x : range(1,4)) { a[y,x] = get(src,x); a[y,x] += 1.0; } }
gpu void see(Image<float> a) { parallel for (int x : range(4)) out[x] = a[0,x]; }
cpu void main() { clear(s, 3); copy(s, &d); see(d); show(4); }
""", [31.0]*4
FAULTS = {
    "read row": (step("a[y,x] = a[y+1,x];"), "E0201"),
    "read column": (step("a[y,x] = a[y,x-1];"), "E0201"),
    "write row": (step("a[y-1,x] = 1.0;"), "E0201"),
    "write column": (step("a[y,x+1] = 1.0;"), "E0201"),
    "same pixel": (step("a[y,x/2] = 1.0;"), "E0203"),
    "no length": (SHOW + "cpu void main() { int n = 0; Image<float> a(2,n); lane(a); }", "E0202"),
    "clear a parameter": (SHOW + "cpu void wipe(Image<float> a) { clear(a, 1); }"
                          "cpu void main() { Image<float> a(1,1); wipe(a); lane(a); }", "E0103"),
    "layer index": (SHOW + LAYERS.format("sample(m[k],vec2(0.5))", "2,2"), "E0201"),
    "layer pixel": (SHOW + LAYERS.format("m[1][2,0]", "2,2"), "E0201"),
    "layer size": (SHOW + LAYERS.format("m[1][0,0]", "2,3"), "E0202"),
    "store layer index": ("cpu void main() { Images<float> m(2,1,1); Image<float> a(1,1); int k = 2; m[k] = a; }", "E0201"),
    "cube of five": (looks("Images<vec4> sky(5,2,2);", "1,0,0"), "E0202"),
    "cube of rectangles": (looks("Images<vec4> sky(6,2,3);", "1,0,0"), "E0202"),
    "read-only layers": ("cpu void f(Images<float> m, Image<float> a) { m[0] = a; } "
                         "cpu void main() { Images<float> m(1,1,1); Image<float> a(1,1); f(m,a); }", "E0103"),
    "write srgb8": (SHOW + "cpu void main() { Image<vec4,srgb8> a(1,1); fill(&a); read(a); show(4); }", "E0102"),
}
for name, (body, *_) in USES.items():
    FAULTS["side past the last layer: " + name] = sides(body, 2), "E0201"
for name in ("height", "width", "ranges"):
    FAULTS["side before the first layer: " + name] = sides(USES[name][0], "0-1"), "E0201"
# The layer index is always valid, but an array access inside it may not be. All layers are 4 wide.
WIDTHS = """Images<vec4> m(2,3,4); Array<int> w(1); Array<int> out(4);
gpu int pick(int p) {{ return w[p]; }}
gpu void see(int k) {{ parallel for (int i : range({})) out[i] = {}; }}
cpu void main() {{ see(5); print(out[0]); }}"""
for name, layer in {
        "constant": "clamp(k,0,m.length(0)-1)", "branch": "k > 1 ? clamp(k*3+2,0,1) : 0",
        "call not made": "k == 5 ? 1 : clamp(pick(k),0,1)", "load not made": "k == 5 || w[k] > 0 ? 0 : 1",
        "load inside": "i == 1 || w[i] > 0 ? 0 : 1"}.items():
    PROGRAMS["clamped layer: " + name] = WIDTHS.format(2, f"m[{layer}].length(1)"), [4]
for name, layer in {
        "load": "clamp(w[k],0,m.length(0)-1)", "layer": "m[k].length(1) > 0 ? 0 : 1", "call": "clamp(pick(k),0,1)",
        "call made": "k != 5 ? 1 : clamp(pick(k),0,1)", "load made": "k != 5 || w[k] > 0 ? 0 : 1"}.items():
    FAULTS["clamped layer: " + name] = WIDTHS.format(2, f"m[{layer}].length(1)"), "E0201"
PROGRAMS["sides named size"] = """cpu void show(int size, int shadowSize) {
    Depth a(size,1); Depth b(shadowSize,size); Image<vec4> c(size*2,size);
    print(a.length(0)); print(a.length(1)); print(b.length(0)); print(b.length(1)); print(c.length(0)); print(c.length(1));
}
cpu void main() { show(4,3); }""", [4, 1, 3, 4, 8, 4]
PROGRAMS["clamped layer in a range"] = WIDTHS.format("m[clamp(k,0,1)].length(1)", "17"), [17]
FAULTS["clamped layer in a range"] = WIDTHS.format("m[clamp(w[k],0,1)].length(1)", "17"), "E0201"
# A layer or level can be used wherever an image variable can. Each program prints everything that it wrote.
PARTS = SHOW + """
gpu void set(Image<float>& a, float v) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] = v + float(10*y+x);
}
gpu void add(Image<float> a, Image<float>& b) {
    parallel for (int y, int x : range(b.length(0), b.length(1)))
        b[y,x] = a[a.length(0)-1-y%a.length(0),x%a.length(1)] + 1.0;
}
gpu void half(Image<float> a, Image<float>& b) {
    parallel for (int y, int x : range(b.length(0), b.length(1)))
        b[y,x] = (a[2*y,2*x] + a[2*y,2*x+1] + a[2*y+1,2*x] + a[2*y+1,2*x+1])*0.25;
}
cpu void see(Image<float> a) { print(a.levels()); lane(a); show(a.length()); }
cpu void all(Images<float> m) { for (int i=0; i<m.length(0); ++i) for (int k=0; k<m.levels(); ++k) see(m[i].level(k)); }
cpu void both(Images<float>& m, int i, float v) { set(&m[i], v); inner(&m[i].level(0), v); }
cpu void inner(Image<float>& a, float v) {
    add(a, &a);
    Image<float> b(a.length(0),a.length(1));
    set(&b, v);
    if (v > 50.0) a = b;
}
Array<int> n(1);
cpu int next() { n[0] += 1; return n[0]-1; }
cpu Image<float> pick(Images<float> m, int i) { return m[i]; }
cpu Image<float> top(Image<float> a) { return a.level(0); }
cpu Image<float> made(float v) { Images<float> m(2,2,2); set(&m[1], v); return m[1]; }
cpu int say(int i) { print(i); return i; }
cpu int same(Images<float> m, Image<float>& a) { return m.levels() > 0 ? 1 : 0; }
cpu float wipe(Images<float>& m) { clear(m, 9); return 1; }
gpu void two(Image<float>& a, Image<float>& b) {
    parallel for (int i : range(2)) { a[i,1-i] = 2.0; a[i,i] = b[i,i]*0.0 + 1.0; b[i,i] = 2.0; }
}
cpu void swap(Image<float>& a, Image<float>& b) { Image<float> t = a; a = b; b = t; }
cpu void set2(Image<float>& a, Image<float>& b) { set(&a, 1); set(&b, 2); }
cpu void deeper(Image<float>& a, Image<float>& b) {
    set(&a, 1); print(b.levels()); print(b.level(0).levels()+1); set(&b.level(1), 7); see(b.level(1));
}
gpu void column(Image<float>& a, float v) { parallel for (int y : range(a.length(0))) a[y,1] = v; }
gpu void look(Images<float> m, vec3 d) { parallel for (int i : range(1)) out[i] = cube(m,d); }
"""


def parts(body):
    return PARTS + f"cpu void main() {{ {body} }}"


THREE = "Images<float> m(3,2,2); for (int i=0; i<3; ++i) set(&m[i], 100*i);"


def square(v):
    """Returns the output for an image of 2 x 2 pixels after set(): the number of levels, then the pixels."""
    return [1, v, v+1.0, v+10.0, v+11.0]


for name, (body, expected) in {
        "layers": (THREE + "all(m);", square(0.0) + square(100.0) + square(200.0)),
        "copy of a layer": (THREE + "Image<float> a = m[1]; set(&m[1], 5); see(a); see(m[1]);"
                            "a = m[2]; clear(m, 0); see(a);",
                            square(100.0) + square(5.0) + square(200.0)),
        "layer of a layer value": (THREE + "Image<float> a = pick(m,2); see(a); see(pick(m,1));",
                                   square(200.0) + square(100.0)),
        "layer to layer": (THREE + "m[0] = m[2]; m[1] = m[1]; all(m);", square(200.0) + square(100.0) + square(200.0)),
        "saved layers": (THREE + "Images<float> old = m; clear(m[1], 7); set(&m[2], 1); all(old); all(m);",
                         square(0.0) + square(100.0) + square(200.0) + square(0.0) + [1] + [7.0]*4 + square(1.0)),
        "other layer": (THREE + "add(m[2], &m[0]); see(m[0]); see(m[2]);",
                        [1, 211.0, 212.0, 201.0, 202.0] + square(200.0)),
        "same layer": (THREE + "add(m[1], &m[1]); int i = 2; add(m[i], &m[2]); all(m);",
                       square(0.0) + [1, 111.0, 112.0, 101.0, 102.0, 1, 211.0, 212.0, 201.0, 202.0]),
        "through functions": (THREE + "both(&m, 1, 3); both(&m, 2, 60); all(m);",
                              square(0.0) + [1, 14.0, 15.0, 4.0, 5.0] + square(60.0)),
        "order of the numbers": (THREE + "add(m[next()], &m[next()]); m[next()] = m[n[0]-2]; all(m);",
                                 square(0.0) + [1, 11.0, 12.0, 1.0, 2.0]*2),
        "new image with levels": ("Image<float> a(1,4); a = mipmaps(a); print(a.levels());"
                                  "for (int k=0; k<a.levels(); ++k) set(&a.level(k), k);"
                                  "for (int k=0; k<a.levels(); ++k) see(a.level(k));",
                                  [3, 1, 0.0, 1.0, 2.0, 3.0, 1, 1.0, 2.0, 1, 2.0]),
        "next level": ("Image<float> a(4,4); a = mipmaps(a); set(&a.level(0), 0);"
                       "for (int k=1; k<a.levels(); ++k) half(a.level(k-1), &a.level(k));"
                       "Image<float> b(4,4); set(&b, 0); b = mipmaps(b);"
                       "for (int k=1; k<3; ++k) { see(a.level(k)); see(b.level(k)); }",
                       [1, 5.5, 7.5, 25.5, 27.5]*2 + [1, 16.5]*2),
        "same level": ("Image<float> a(2,2); a = mipmaps(a); set(&a.level(1), 3); add(a.level(1), &a.level(1));"
                       "add(a.level(0), &a.level(1)); see(a.level(1)); print(a.levels());", [1, 1.0, 2]),
        "layer and level": ("Images<float> m(2,2,2); m = mipmaps(m); set(&m[1].level(1), 3); set(&m.level(0)[0], 5);"
                            "Images<float> old = m; set(&m.level(1)[0], 9); all(m); all(old);",
                            square(5.0) + [1, 9.0, 1] + [0.0]*4 + [1, 3.0] +
                            square(5.0) + [1, 0.0, 1] + [0.0]*4 + [1, 3.0]),
        "write drops the levels": ("Images<float> m(2,2,2); m = mipmaps(m); Images<float> old = m;"
                                   "print(m[1].levels()); set(&m[1], 0); print(m.levels()); print(old.levels());"
                                   "print(m[1].levels()); m = old; clear(m[1], 0); print(m.levels());",
                                   [2, 1, 2, 1, 1]),
        "clear a level": ("Images<float> m(2,2,2); m = mipmaps(m); clear(m.level(1), 3); clear(m[1].level(0), 4);"
                          "all(m);",
                          [1] + [0.0]*4 + [1, 3.0, 1] + [4.0]*4 + [1, 3.0]),
        "levels of a level": ("Image<float> a(4,4); set(&a, 0); a = mipmaps(a); Image<float> b = mipmaps(a.level(1));"
                              "print(b.levels()); see(b.level(1)); print(b.length(1));", [2, 1, 16.5, 2]),
        "swapped": ("Images<float> a(2,1,1); Images<float> b(2,1,1); for (int i=0; i<4; ++i) {"
                    "add(a[i%2], &b[i%2]); Images<float> t = a; a = b; b = t; } all(a); all(b);",
                    [1, 0.0, 1, 1.0, 1, 1.0, 1, 0.0]),
        "part or variable": (THREE + "int i = 1; Image<float> a = i > 0 ? m[2] : m[0];"
                             "m[0] = i > 1 ? m[2] : m[1]; see(a); see(m[0]);",
                             square(200.0) + square(100.0)),
        "returned": (THREE + "Image<float> a = pick(m,1); set(&m[1], 5); a = top(a); a = top(a); Image<float> b = top(a);"
                     "set(&a, 7); see(a); see(b); see(m[1]); a = made(1); b = made(2); see(a); see(b);",
                     square(7.0) + square(100.0) + square(5.0) + square(1.0) + square(2.0)),
        "calls in every operand": (THREE + "set(&m[say(1)], say(2)); clear(m[say(0)], float(say(3)));"
                                   "m[say(2)] = made(say(4)); column(&m[1], wipe(&m)); all(m);"
                                   "add(m.level(say(0))[say(1)], &m.level(say(0))[say(1)]);"
                                   "Image<float> a = m.level(say(0))[say(1)]; set(&m[1], 5); see(a);",
                                   [1, 2, 0, 3, 2, 4, 1] + [9.0]*4 + [1, 9.0, 1.0, 9.0, 1.0, 1] + [9.0]*4 +
                                   [0, 1, 0, 1, 0, 1, 1] + [10.0, 2.0]*2),
        "onto itself": ("Image<float> a(2,2); set(&a, 3); a = mipmaps(a); a.level(0) = a; see(a);"
                        "Images<float> m(2,2,2); set(&m[1], 5); m.level(0) = m; m[1] = m[1]; see(m[1]);",
                        [2] + square(3.0)[1:] + square(5.0)),
        "cleared in another format": (
            "Image<float,unorm8> a(1,1); clear(a, 5); Images<float,f32> m(3,1,1); m[0] = a; clear(a, 0-3); m[1] = a;"
            "Image<float> b(1,1); clear(b, 0.1); m[2] = b; all(m); a.level(0) = b; see(a);",
            [1, 1.0, 1, 0.0, 1, 0.0999755859375, 1, 25/255]),
        "two layers": (THREE + "two(&m[0], &m[2]); int i = 1; two(&m[i], &m[i-1]); all(m);",
                       [1] + [2.0]*4 + [1, 1.0, 2.0, 2.0, 1.0, 1, 2.0, 201.0, 210.0, 2.0]),
        "a layer of a level": (THREE + "two(&m[0], &m[2]); two(&m.level(0)[1], &m[0]); all(m);",
                               [1] + [2.0]*4 + [1, 1.0, 2.0, 2.0, 1.0, 1, 2.0, 201.0, 210.0, 2.0]),
        "layers of a saved image": (THREE + "Images<float> old = m; swap(&m[0], &m[1]); all(m); all(old);",
                                    square(100.0) + square(0.0) + square(200.0) + square(0.0) + square(100.0) + square(200.0)),
        "two levels": ("Image<float> a(2,2); a = mipmaps(a); set2(&a.level(0), &a.level(1)); see(a); see(a.level(1));",
                       [2] + square(1.0)[1:] + [1, 2.0]),
        # The first write removes the smaller levels of the image, but not those of the other argument.
        "level of the other layer": ("Images<float> m(2,2,2); m = mipmaps(m); Images<float> old = m; deeper(&m[0], &m[1]);"
                                     "all(m); deeper(&old[1], &old[0]); all(old);",
                                     [2, 2, 1, 7.0] + square(1.0) + [1] + [0.0]*4 +
                                     [2, 2, 1, 7.0, 1] + [0.0]*4 + square(1.0)),
        "cube of a level": ("Images<float> m(6,1,2); m = mipmaps(m); for (int i=0; i<6; ++i) set(&m[i].level(1), i+1);"
                            "look(m.level(1), vec3(0,1,0)); show(1); look(m.level(1), vec3(0,0,0-1)); show(1);",
                            [3.0, 6.0]),
}.items():
    PROGRAMS["part: " + name] = parts(body), expected
for name, (body, code) in {
        "layer": (THREE + "int i = 3; see(m[i]);", "E0201"), "written layer": (THREE + "set(&m[0-1], 1);", "E0201"),
        "cleared layer": (THREE + "clear(m[3], 1);", "E0201"), "length": (THREE + "print(m[3].length());", "E0201"),
        "level": (THREE + "see(m[0].level(1));", "E0201"),
        "written level": (THREE + "set(&m[0].level(0-1), 1);", "E0201"),
        "assigned level": ("Image<float> a(2,2); Image<float> b(1,1); a.level(1) = b;", "E0201"),
        "size": ("Image<float> a(2,2); a = mipmaps(a); a.level(1) = a.level(0);", "E0202"),
}.items():
    FAULTS["part: " + name] = parts(body), code
for name, (body, helper) in {
        "parameter": ("f(m);", "cpu void f(Images<float> m) { set(&m[0], 1); }"),
        "level of a parameter": ("f(m[0]);", "cpu void f(Image<float> a) { clear(a.level(0), 1); }"),
        "two writes": ("f(&m[1], &m[1]);", "cpu void f(Image<float>& a, Image<float>& b) { set(&a, 1); set(&b, 1); }"),
        "two writes by number": ("int i = 1; f(&m[i], &m[2-i]);", "gpu void f(Image<float>& a, Image<float>& b) {"
                                 "parallel for (int i : range(2)) { a[i,i] = 1.0; b[i,i] = 2.0; } }"),
        "layer and level": ("m = mipmaps(m); f(&m[1], &m.level(1)[1]);",
                            "cpu void f(Image<float>& a, Image<float>& b) { set(&b, 1); }"),
        "layer and all layers": ("f(&m[1], &m.level(0));", "cpu void f(Image<float>& a, Images<float>& b) { set(&a, 1); }"),
        "part and image": ("f(&m, &m[1]);", "cpu void f(Images<float>& m, Image<float>& b) { set(&b, 1); }"),
}.items():
    FAULTS["part: " + name] = parts(THREE + body) + helper, "E0103"
RUN = "gpu void run() {{ {} }} cpu void main() {{ run(); }}"
REJECTED = {
    "three components": ("Image<vec3> a(2,2); cpu void main() {}", "E0101.*float, vec2 or vec4"),
    "unknown format": ("Image<vec4,half> a(2,2); cpu void main() {}", "E0101.*Cannot store vec4 as half"),
    "srgb8 of float": ("Image<float,srgb8> a(2,2); cpu void main() {}", "E0101.*Cannot store f32 as srgb8"),
    "one length": ("Image<vec4> a(2); cpu void main() {}", "E0101"),
    "format of a parameter": ("gpu void f(Image<vec4,f32> a) {} cpu void main() {}", "E0101"),
    "CPU pixel": ("cpu void main() { Image<float> a(2,2); print(a[0,0]); }", "E0101.*CPU code cannot index an image"),
    "one index": ("Image<float> a(2,2);" + RUN.format("parallel for (int i : range(2)) a[i] = 1.0;"), "E0101"),
    "write a layer": ("Images<float> a(2,2,2);" + RUN.format("parallel for (int i : range(2)) a[i][0,0] = 1.0;"),
                      "E0101.*created with two lengths, not a"),
    "level on the GPU": ("Image<float> a(2,2);" + RUN.format("parallel for (int i : range(2)) a.level(0)[i,i] = 1.0;"),
                         "E0101.*level requires CPU code"),
    "pixel of a layer": ("Images<float> m(2,2,2); cpu void main() { print(m[0][1,1]); }",
                         "E0101.*CPU code cannot index an image"),
    "layer argument": ("Images<float> m(2,2,2); gpu float f(Image<float> b) { return b[0,0]; } Array<float> x(2);" +
                       RUN.format("parallel for (int i : range(2)) x[i] = f(m[i]);"), "E0101.*got a layer"),
    "sample layers": ("Images<float> m(2,2,2); Array<float> x(2);" +
                      RUN.format("parallel for (int i : range(2)) x[i] = sample(m,vec2(0));"), "E0101.*expects an image"),
    "cube of a layer": ("Images<float> m(6,2,2); Array<float> x(2);" + RUN.format(
        "parallel for (int i : range(2)) x[i] = cube(m[0],vec3(1));"), "E0101.*cube expects"),
    "cube of an image": ("Image<float> m(2,2); Array<float> x(2);" +
                         RUN.format("parallel for (int i : range(2)) x[i] = cube(m,vec3(1));"), "E0101.*cube expects"),
    "tile a depth": ("Depth z(shadowSize,1); Array<float> x(2);" +
                     RUN.format("parallel for (int i : range(2)) x[i] = tile(z,vec2(0));"), "E0101.*expects an image"),
    "sample on the CPU": ("Image<float> a(2,2); cpu void main() { print(sample(a,vec2(0))); }", "E0101.*GPU code"),
    **{name: ("Image<vec4> a(2,2); Array<float> x(2);" + RUN.format(
        f"parallel for (int i : range(2)) x[i] = {name}(a,vec2(0)).x;"), rf"E0101.*{name} is now .*\[?") for name in
       ("texture", "textureLod", "textureSize", "texelFetch")},
    "repeated component": ("Image<vec4> a(2,2);" +
                           RUN.format("parallel for (int i : range(2)) a[i,i].xx = vec2(1,2);"), "E0101.*Repeated"),
    "GPU assignment": ("Image<float> a(2,2); Image<float> b(2,2);" + RUN.format("a = b;"), "E0101.*Copy an image"),
    "write depth": ("Depth z(2,2);" + RUN.format("parallel for (int i : range(2)) z[i,i] = 1.0;"),
                    "E0101.*Only a draw writes z"),
    "extern": ("extern cpu int f(in Image<float> a); cpu void main() {}", "E0101"),
}

# Draws the direction from eye into every pixel of the six faces, then samples them. Prints the largest error.
CUBE = """struct Corner { vec3 p; };
struct Way { vec3 d; };
Mesh<Corner> box = {
    {vec3(1,-1,-1)}, {vec3(1,1,-1)}, {vec3(1,1,1)}, {vec3(1,-1,-1)}, {vec3(1,1,1)}, {vec3(1,-1,1)},
    {vec3(-1,-1,-1)}, {vec3(-1,1,1)}, {vec3(-1,1,-1)}, {vec3(-1,-1,-1)}, {vec3(-1,-1,1)}, {vec3(-1,1,1)},
    {vec3(-1,1,-1)}, {vec3(1,1,1)}, {vec3(1,1,-1)}, {vec3(-1,1,-1)}, {vec3(-1,1,1)}, {vec3(1,1,1)},
    {vec3(-1,-1,-1)}, {vec3(1,-1,-1)}, {vec3(1,-1,1)}, {vec3(-1,-1,-1)}, {vec3(1,-1,1)}, {vec3(-1,-1,1)},
    {vec3(-1,-1,1)}, {vec3(1,-1,1)}, {vec3(1,1,1)}, {vec3(-1,-1,1)}, {vec3(1,1,1)}, {vec3(-1,1,1)},
    {vec3(-1,-1,-1)}, {vec3(1,1,-1)}, {vec3(1,-1,-1)}, {vec3(-1,-1,-1)}, {vec3(-1,1,-1)}, {vec3(1,1,-1)}
};
vec3 eye = vec3(3,-2,5);
gpu vec4 seen(Corner c, vec3 center, mat4 view) { return view*vec4(center + 4*c.p, 1); }
gpu Way way(Corner c, vec3 center) { return Way{ center + 4*c.p - eye }; }
gpu void draw(Mesh<Corner> mesh, Array<vec3> centers, mat4 view, Image<vec4>& map, Depth& z) {
    parallel for (auto f : instances(CULL(mesh), centers, seen, way, view, target(map, z)))
        f.emit(vec4(normalize(f.d), 1));
}
Array<float> errors(4096); Array<vec3> centers(1);
gpu float hash(int i, int k) { return fract(sin(12.9898*i + 78.233*k)*4358.5453); }
gpu void compare(Images<vec4> m, Array<float>& e) {
    parallel for (int i : range(e.length())) {
        vec3 d = normalize(vec3(hash(i,1), hash(i,2), hash(i,3)) - 0.5);
        e[i] = distance(cube(m, d, 0).xyz, d);
    }
}
gpu float most(Array<float> e) { return max(e); }
cpu void main() {
    centers[0] = eye;
    Images<vec4,f32> m(6,64,64);
    for (int k = 0; k < 6; ++k) { Depth z(64,64); draw(box, centers, cubeFace(eye,k,0.1,50), &m[k], &z); }
    compare(m, &errors); print(most(errors));
    vec4 p = cubeFace(eye,3,0.5,50)*vec4(eye + vec3(0,-0.5,0),1); print(p.z/p.w);
    p = cubeFace(eye,3,0.5,50)*vec4(eye + vec3(0,-50,0),1); print(p.z/p.w);
    present(m[0]);
}
"""


class ImagesTest(GpuTest):
    @each(PROGRAMS)
    def test_values(self, name, source, expected):
        self.close(evaluate(source), (expected, None))
        for options in ({}, {"reference": True}):
            with self.subTest(options=options):
                self.close(observe(source, "vulkan", options), (expected, None))

    def close(self, actual, expected):
        self.assertEqual(actual[1], expected[1])
        self.assertEqual(len(actual[0]), len(expected[0]))
        for x, y in zip(actual[0], expected[0]):
            y = min(y, key=lambda v: abs(x - v)) if isinstance(y, tuple) else y
            self.assertAlmostEqual(x, y, delta=1e-6*max(1, abs(y)))

    @each(FAULTS)
    def test_faults(self, name, source, code):
        self.assertEqual(evaluate(source), ([], code))
        for options in ({}, {"reference": True}):
            with self.subTest(options=options):
                self.assertEqual(observe(source, "vulkan", options), ([], code))

    def test_rejected(self):
        for name, (source, message) in REJECTED.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                parse(source)
        with self.assertRaisesRegex(ValueError, "E0102.*requires graphics"):
            parse(PROGRAMS["in place"][0], target="native")  # The native target shares this check.

    def test_dispatch_check_of_a_layer(self):
        """The check before the launch covers this load, so the compiler must not remove the load."""
        source = WIDTHS.format(2, "m[clamp(w[i],0,1)].length(1)")
        self.assertEqual(evaluate(source), ([], "E0201"))
        for options in ({}, {"reference": True}):
            self.assertEqual(observe(source, "vulkan", options), ([], "E0202"))

    def test_known_layers(self):
        """A literal index below the known layer count needs no check, and no extra launch for it."""
        for side, checks in (("m[1].length(0)", 0), ("a[0].length(1)", 0), ("a[1].length(0)", 1), ("m[k].length(1)", 1),
                             ("m[clamp(k,0,1)].length(1)", 0)):
            with self.subTest(side):
                inside, before = (parse(sides(body, 0), target="vulkan").plan
                                  for body in (ONE + side + ";", f"parallel for (int i : range({side})) w[0] = 1;"))
                self.assertEqual(sum(n.op == "valid" for n in inside[0].loops[0].walk()), checks)
                self.assertEqual(len(before), 1 + checks)

    def test_cube_sizes(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(FAULTS["cube of rectangles"][0])
        self.assertRegex(error.exception.stdout,
                         r"VG E0202  cube expects six square images, got \[6, 2, 3\]\n.* in see\(\)")

    @each({"front": (True,), "back": (False,)})
    def test_draw_a_cube(self, side, inside):
        """The eye inside the box sees back faces, but a cube image mirrors its faces, so they count as front faces."""
        found, _ = observe(CUBE.replace("CULL", side), "vulkan", {})
        self.assertLess(abs(found[1]) + abs(found[2] - 1), 1e-5)  # The depth of the near and the far plane.
        self.assertLess(found[0], 0.01) if inside else self.assertAlmostEqual(found[0], 1, delta=1e-5)

    def test_volume(self):
        """A linear field is interpolated between the pixel centers. Outside the outer centers it is clamped."""
        values, error = observe("""
Images<float,f32> v(4,8,16); Images<vec4> one(1,1,1); Array<float> off(343); Array<float> alone(1);
gpu void fill(Image<float>& a, int k) {
    parallel for (int y, int x : range(8,16)) a[y,x] = (x + 0.5)/16 + 2*(y + 0.5)/8 + 4*(k + 0.5)/4;
}
gpu void read(Images<float> v, Images<vec4> one, Array<float>& off) {
    parallel for (int i : range(343)) {
        vec3 p = vec3(i % 7, i/7 % 7, i/49)/5.0 - 0.1;
        vec3 edge = 0.5/vec3(16,8,4);
        off[i] = abs(volume(v, p) - dot(clamp(p, edge, 1 - edge), vec3(1,2,4)));
        if (i == 0) alone[0] = volume(one, p).w;
    }
}
gpu float most(Array<float> a) { return max(a); }
cpu void main() {
    for (int k = 0; k < 4; ++k) fill(&v[k], k);
    clear(one[0], vec4(5));
    read(v, one, &off); print(most(off)); print(alone[0]);
}""", "vulkan", {})
        self.assertIsNone(error)
        self.assertLess(values[0], 0.002)  # A sampler has 256 steps between two pixels.
        self.assertEqual(values[1], 5)

    def test_shadow_layers(self):
        """shadowTest() averages 5 x 5 pixels around a point moved along its normal. A layer works like a depth map."""
        source = """
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
const int h = 40; const int w = 64;
const mat4 view = mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,2,1),vec4(0,0,-1,0));  // depth 2 - 1/z
const vec3 n = vec3(2,3,0);
Depth z(h,w); Images<float,f32> maps(2,h,w); Array<float> off(5*80*80);
gpu vec4 across(Corner c) { return vec4(c.p, 0.5*c.p.x + 0.5, 1); }
gpu vec4 down(Corner c) { return vec4(c.p, 0.5*c.p.y + 0.5, 1); }
gpu void castDown(Depth& z) { parallel for (auto f : rasterize(screen, down, target(z))) f.emit(); }
gpu void castAcross(Depth& z) { parallel for (auto f : rasterize(screen, across, target(z))) f.emit(); }
gpu vec3 place(int r, int c, float depth) {
    return vec3((vec2(c,r) + 0.5)*2/vec2(w,h) - 1.0, 1)/(2 - depth) - 0.021*n;
}
gpu float lit(int at, int size, int first) {
    float sum = 0;
    for (int k = -2; k <= 2; ++k) sum += clamp(at + k, 0, size - 1) >= first ? 0.2 : 0.0;
    return sum;
}
gpu void compare(Depth z, Images<float> maps, Array<float>& off) {
    parallel for (int i : range(80*80)) {
        int c = i % 80 - 8; int r = i/80 - 8;
        bool on = min(c, r) >= 0 && c < w && r < h;
        vec3 p = place(r, c, 18.5/w + 0.0002);  // just behind column 18, which still counts as equal
        off[5*i] = abs(shadowTest(z, view, p, n) - (on ? lit(c,w,18) : 1.0));
        off[5*i+1] = abs(shadowTest(maps, 2, view, p, n) - (on ? lit(c,w,18) : 1.0));
        off[5*i+2] = abs(shadowTest(maps, 0, view, place(r, c, 11.5/h + 0.0002), n) - (on ? lit(r,h,11) : 1.0));
        off[5*i+3] = abs(shadowTest(z, view, place(r, c, 1.2), n) - 1);
        off[5*i+4] = abs(shadowTest(z, view, place(r, c, 18.5/w + 0.001), n) - (on ? lit(c,w,19) : 1.0));
    }
}
gpu float most(Array<float> a) { return max(a); }
cpu void main() {
    clear(z, 1); castDown(&z); copy(z, &maps[0]);
    clear(z, 1); castAcross(&z); copy(z, &maps[1]);
    compare(z, maps, &off); print(most(off));
    Image<vec4> picture(8,8); present(picture);
}"""
        for options in ({}, {"reference": True}):
            values, error = observe(source, "vulkan", options)
            self.assertIsNone(error)
            self.assertLess(values[0], 1e-6)
        for size in ("4,64", "80,64", "40,63", "40,65"):  # A copy has the size of its source.
            self.assertEqual(observe(source.replace("maps(2,h,w)", f"maps(2,{size})"), "vulkan", {})[1], "E0201")

    def test_cube_seams(self):
        """Halfway between two faces both have the same weight."""
        self.close(observe(looks(FLAT, "1,0,1", "1,0,0-1", "0,1,1"), "vulkan", {}),
                   ([3.0]*4 + [3.5]*4 + [4.0]*4, None))

    def test_own_names(self):
        """A program can declare functions with these names. They take precedence if they fit. A layer or an image can
        be the first argument of its own functions and of the built-in ones."""
        source = SHOW + """
struct Z { float x; };
gpu float sample(Image<float> a) { return a[0,0]+100.0; }
gpu float sample(vec2 p, float k) { return p.x*k; }
gpu float sample(float p) { return -p; }
gpu float tile(Z z) { return z.x; }
gpu float cube(float x) { return x*x*x; }
gpu void see(Images<float> m, Image<float> a) {
    parallel for (int i : range(1)) {
        out[0] = sample(a);
        out[1] = sample(a,vec2(0.5));
        out[2] = sample(m[1],vec2(0.5),0)*2.0;
        out[3] = sample(a[0,0]*2);
        out[4] = sample(vec2(a[0,0],1),7);
        out[5] = tile(Z{4}) + tile(a,vec2(0.5));
        out[6] = cube(2) + cube(m,vec3(1,0,0),0);
        out[7] = sample(m[2][0,0]);
    }
}
cpu void main() { Images<float> m(6,4,4); clear(m,2); Image<float> a(4,4); clear(a,3); see(m,a); show(8); }
"""
        expected = [103.0, 3.0, 4.0, -6.0, 21.0, 7.0, 10.0, -2.0], None
        self.assertEqual(evaluate(source), expected)
        self.assertEqual(observe(source, "vulkan", {}), expected)
        with self.assertRaisesRegex(ValueError, "E0101.*Expected the name of an array or image"):
            parse(source.replace("sample(a);", "sample(m[1]);"))
        with self.assertRaisesRegex(ValueError, "E0101.*no lists of depth images, use Images<float>"):
            parse("cpu void main() { Images<Depth> z(4,8,8); }")

    def test_limits(self):
        # Both counts fit an int. No device has an image axis this long.
        for source in (step("", size="40000,50000"), step("a[y,x] = 1.0;", ramp=False, size="1,2000000")):
            self.assertEqual(observe(source, "vulkan", {}), ([], "E0202"))
        # Each workgroup covers eight rows. Some GPUs can dispatch more than 65535 groups in Y.
        body = "if (x+y == 0) a[0,0] = 1.0;"
        _, limits = self.run_program(step(body, span="1,1"))
        expected = ([1, 1, 2, 10, 11, 12], None) if limits["max_groups_y"] >= 75000 else ([], "E0202")
        self.assertEqual(observe(step(body, span="600000,1"), "vulkan", {}), expected)

    def test_tiles(self):
        """Two-dimensional loops that use an image run in tiles, all others in rows."""
        rows, tiles = (128, 1, 1), (16, 8, 1)
        for text, expected in {
                "parallel for (int y, int x : range(h,w)) a[y,x] = 1.0;": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = a[y,x];": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = sample(a,vec2(x,y));": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = pick(m,y);": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = z[y,x];": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = sample(z,vec2(0.5));": tiles,
                "parallel for (int y, int x : range(h,w)) g[y,x] = x;": rows,
                "parallel for (int y, int x : range(a.length(0),w)) g[y,x] = x;": rows,
                "parallel for (int x : range(w)) a[0,x] = 1.0;": rows,
                "parallel for (int y, int x : range(h,w)) g[y,x] = m[0].length(1);": rows,
                "parallel for (int k, int y, int x : range(2,h,w)) g[k*h+y,x] = m[k][y,x];": rows}.items():
            source = """Array<float,2> g(9,9); Depth z(4,4);
gpu float pick(Images<float> m, int y) { return m[1][y,0]; }
gpu void run(Image<float>& a, Images<float> m, int h, int w) { BODY }
cpu void main() { Image<float> a(4,4); Images<float> m(2,4,4); run(&a,m,4,4); }""".replace("BODY", text)
            with self.subTest(text):
                shaders = products(source).shaders.values()  # Also without index checks.
                self.assertEqual({args[2:] for code in shaders for op, args in instructions(code)
                                  if op == "ExecutionMode"}, {expected})

    def test_tile_sizes(self):
        """Every pixel runs once, whether the image, a smaller part or nothing of it is covered."""
        source = SHOW + """
gpu void add(Image<float>& a, int h, int w) { parallel for (int y, int x : range(h,w)) a[y,x] += float(1000*y+x+1); }
gpu void copy(Image<float> a, Array<float,2>& b) {
    parallel for (int y, int x : range(b.length(0),b.length(1))) b[y,x] = a[y,x];
}
cpu void main() {
    Image<float,f32> a(HEIGHT,WIDTH); Array<float,2> b(HEIGHT,WIDTH);
    add(&a,HEIGHT,WIDTH); add(&a,ROWS,COLUMNS); copy(a,&b);
    int bad = 0;
    for (int y=0; y<HEIGHT; ++y) for (int x=0; x<WIDTH; ++x)
        if (b[y,x] != float((y < ROWS && x < COLUMNS ? 2 : 1)*(1000*y+x+1))) ++bad;
    print(bad);
}"""
        for size in ((1, 1, 1, 1), (1, 40, 1, 17), (40, 1, 9, 1), (8, 16, 7, 15), (9, 17, 8, 16), (37, 53, 0, 5),
                     (37, 53, 36, 33), (24, 130, 17, 129)):
            text = source
            for name, n in zip(("HEIGHT", "WIDTH", "ROWS", "COLUMNS"), size):
                text = text.replace(name, str(n))
            with self.subTest(size):
                self.assertEqual(self.compute(text), ["0"])

    def test_tile_iterations(self):
        """A report names the iteration by its index in the range, not by its position in a tile."""
        for body, code, texts in (
                ("a[y,x+int(y == 9 && x == 18)] = 1.0;", "E0201", [r"\[9, 19\], shape \[10, 19\], axis 1", r"iteration \(9, 18\)"]),
                ("if (x+y == 27 || x+y == 26 && y == 9) a[9,y*0] = 1.0;", "E0203",
                 [r"\[9, 0\]", r"iterations? \(9, 1[78]\)", r"iteration \(9, 1[78]\)"])):
            with self.subTest(body):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.compute(step(body, size="10,19", ramp=False))
                for text in (code, *texts):
                    self.assertRegex(error.exception.stdout, text)

    def test_copies(self):
        source = SHOW + """
gpu void mark(Image<vec4>& a) { parallel for (int y, int x : range(1,1)) a[y,x] = vec4(9.0); }
cpu void main() {
    Image<vec4> a(4,8); Image<vec4> b(1,1);
    fill(&a);
    b = a;
    print(b.length());
    BODY
    print(a.length());
}
"""
        for body, copies in (("", 0), ("fill(&b);", 0), ("mark(&b);", 1), ("mark(&b); mark(&b); mark(&a);", 1)):
            with self.subTest(body):
                _, stats = self.run_program(source.replace("BODY", body))
                self.assertEqual((stats["copies"], stats["copy_bytes"]), (copies, copies*4*8*8))

    def test_parts_are_copied_only_when_they_meet(self):
        source = PARTS + """cpu void main() {
    Images<float> m(2,4,4); m = mipmaps(m);
    set(&m[0].level(0), 0); set(&m[1].level(0), 0); set(&m[0].level(1), 0); set(&m[1].level(1), 0);
    BODY print(m.levels());
}"""
        for body, copies in (("half(m[0].level(0), &m[0].level(1));", 0), ("add(m[0].level(1), &m[1].level(1));", 0),
                             ("add(m[1].level(1), &m[1].level(1));", 1), ("m[0].level(1) = m[1].level(1);", 1),
                             # A value that existed only during a call or a condition does not cause a copy later.
                             ("same(m, &m[0]); set(&m[1].level(0), 1);", 0),
                             ("if (same(m, &m[0]) > 0) set(&m[1].level(0), 1);", 0),
                             ("while (same(m, &m[0]) > 1) print(1); set(&m[1].level(0), 1);", 0),
                             ("m[1].level(0) = m[1].level(0); m[1].level(0) = m[1];", 0),
                             ("Images<float> old = m; set(&m[1].level(2), 1); set(&m[1].level(2), 2); all(old);", 1)):
            with self.subTest(body):
                _, stats = self.run_program(source.replace("BODY", body))
                self.assertEqual(stats["copies"], copies)

    def test_grid_is_copied_only_when_values_remain(self):
        source = SHOW + """
gpu void all(KIND& a, int h, int w) {
    parallel for (int y, int x : range(h,w)) a[y,x] = x > 0 ? a[y,x-1] + 1.0 : 5.0;
}
gpu void some(KIND& a, int h, int w) {
    parallel for (int y, int x : range(h,w)) if (x > 0) a[y,x] = a[y,x-1] + 1.0;
}
gpu void corners(KIND a) { parallel for (int i : range(2)) out[i] = a[i,2*i]; }
cpu void main() {
    KIND a(2,3);
    all(&a,2,3);
    CALL
    corners(a);
    show(2);
}
"""
        for kind in ("Array<float,2>", "Image<float>"):
            for call, expected, copies in (("all(&a,2,3);", [5, 2], 0), ("all(&a,2,2);", [5, 1], 1),
                                           ("some(&a,2,3);", [5, 2], 0), ("some(&a,2,2);", [5, 1], 1)):
                with self.subTest(kind=kind, call=call):
                    values, stats = self.run_program(source.replace("KIND", kind).replace("CALL", call))
                    self.assertEqual((values, stats["copies"]), (expected, copies))

    def test_memory_returns(self):
        source = SHOW + """
cpu void main() {
    Image<vec4,f32> kept(8,8);
    while (nextFrame()) {
        Image<vec4,f32> a(1024,1024); Image<vec4,f32> b(1024,512);
        fill(&a); fill(&b);
        kept = LAST;
    }
    print(1);
}
"""
        # Each frame needs 24 MB for its two images.
        for last in ("kept", "b"):
            with self.subTest(last):
                _, _, stats = self.execute(source.replace("LAST", last), frames=30)
                self.assertLess(stats["image_bytes"], 100 << 20)
        # Every round needs another size, so no image can be used again.
        source = SHOW + """
cpu void main() {
    for (int i = 0; i < 10; ++i) { Image<vec4,f32> a(4096+i,2048); fill(&a); }
    print(1);
}
"""
        _, _, stats = self.execute(source)
        self.assertLess(stats["image_bytes"], 800 << 20)

    def test_images_wait_for_the_next_frame(self):
        """Each print waits for the GPU, so the image before it is idle when the next one is needed."""
        for place in ("a", "a.level(0)"):  # mipmaps() replaces the first image before the GPU uses it.
            source = SHOW + f"""
cpu void once(int h, int w) {{ Image<vec4> a(h,w); {"a = mipmaps(a);" * (place != "a")} fill(&{place}); read(a); show(1); }}
cpu void main() {{ while (nextFrame()) {{ once(4,4); once(2,8); once(8,2); }} }}
"""
            with self.subTest(place):
                self.assertEqual(*(self.execute(source, frames=n)[2]["image_allocations"] for n in (2, 6)))

    def test_images_survive_a_skipped_frame(self):
        source = SHOW + """
cpu void once(int w) { Image<vec4> a(1,w); fill(&a); read(a); show(1); }
cpu void main() {
    for (int frame=0; nextFrame(); ++frame) {
        if (frame%PERIOD==0) once(WIDTH);
        once(2);
    }
}
"""
        # Width 2 survives a miss for a new size. Width 1 survives one idle frame and is freed after two.
        for width, period, count in (("frame+1", 2, 4), ("1", 2, 2), ("1", 3, 3)):
            with self.subTest(width=width, period=period):
                program = source.replace("WIDTH", width).replace("PERIOD", str(period))
                _, _, stats = self.execute(program, frames=6)
                self.assertEqual(stats["image_allocations"], count)

    def test_present(self):
        source = """
Image<vec4> color(3,5);
gpu void draw() {
    parallel for (int y, int x : range(3,5)) color[y,x] = vec4(x == 4 ? 1.0 : 0.0, y == 2 ? 0.5 : 0.0, 2.0, 1.0);
}
cpu void main() { while (nextFrame()) { draw(); present(color); } }
"""
        with tempfile.TemporaryDirectory() as tmp:
            image = tools.render(source, Path(tmp), self.device, frames=2)
            width, height = struct.unpack_from("<II", (Path(tmp) / "frame.rgba").read_bytes())
        self.assertEqual((height, width, len(image)), (3, 5, 3*5*4))
        for (y, x), color in (((0, 0), [0, 0, 255, 255]), ((0, 4), [255, 0, 255, 255]),
                              ((2, 0), [0, 188, 255, 255])):  # 0.5 is 188 in sRGB.
            self.assertPixel(image[4*(5*y+x):][:4], color)

    def test_present_a_part(self):
        """Each frame draws into another layer, reads the last one, and swaps two images with levels."""
        source = SHOW + """
Array<float> last(1);
gpu void step(Image<vec4> old, Image<vec4>& c, float r) {
    parallel for (int y, int x : range(c.length(0),c.length(1))) c[y,x] = vec4(r,old[0,0].x,x == 0 ? 1.0 : 0.0,1.0);
}
cpu void main() {
    Images<vec4> now(2,4,8); now = mipmaps(now); Images<vec4> next = now;
    for (int i = 0; nextFrame(); ++i) {
        step(now[i%2].level(1), &next[(i+1)%2].level(1), i%2);
        Images<vec4> t = now; now = next; next = t;
        present(now[(i+1)%2].level(1));
    }
}
"""
        for frames, color in ((1, [0, 0]), (2, [255, 0]), (3, [0, 255]), (4, [255, 0])):
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
                image = tools.render(source, Path(tmp), self.device, frames=frames)
                size = struct.unpack_from("<II", (Path(tmp) / "frame.rgba").read_bytes())
            self.assertNotRegex(log.getvalue(), "SYNC-HAZARD|VUID-|Validation Error")
            self.assertEqual((size, list(image[:8])), ((4, 2), [*color, 255, 255, *color, 0, 255]), frames)

    def test_frames_without_a_picture(self):
        """A frame without present() keeps the last picture, also if the loop ends in this frame."""
        source = """cpu void main() {
    for (int i = 0; nextFrame(); ++i) {
        if (i == 3) break;
        Image<vec4> c(1,1);
        clear(c, vec4(i,0,1,1));
        if (WHEN) present(c);
        print(i);
    }
}"""
        for when, red in (("i != 2", 255), ("i == 0", 0)):
            with self.subTest(when):
                image, values, _ = self.execute(source.replace("WHEN", when), frames=5)
                self.assertEqual((list(image), values), ([red, 0, 255, 255], [0, 1, 2]))
        with tempfile.TemporaryDirectory() as tmp:
            first, _ = self.render(source.replace("WHEN", "i == 0"), Path(tmp), frames=2)
            self.assertIsNotNone(first)
            second, log = self.render(source.replace("WHEN", "i > 9"), Path(tmp), frames=2)
            self.assertIsNone(second)
            self.assertIn("readback=0 B", log)

    def test_offscreen_without_a_picture(self):
        helper = """struct Corner { vec2 p; };
Mesh<Corner> tri = {{vec2(0,0.5)}, {vec2(-0.5,-0.5)}, {vec2(0.5,-0.5)}};
gpu vec4 place(Corner c, vec2 at) { return vec4(c.p+at, 0, 1); }
gpu Corner keep(Corner c, vec2 at) { return c; }
gpu void draw(Array<vec2> spots, Image<vec4>& image) {
    parallel for (auto f : instances(tri, spots, place, keep, target(image))) f.emit(vec4(1));
}
"""
        for drawing in ("", "if (false) present(c);", "if (false) draw(spots,&c);", "draw(spots,&c);"):
            source = helper + """cpu void main() {
    Array<vec2> spots(1);
    Image<vec4> c(2,2); clear(c, vec4(0,0,0,1));
    DRAW
    print(42);
}""".replace("DRAW", drawing)
            with self.subTest(drawing), tempfile.TemporaryDirectory() as tmp:
                image, log = self.render(source, Path(tmp))
                self.assertIsNone(image)
                self.assertIn("42", log)
                self.assertIn("readback_bytes=0", log)

    def test_images_made_from_colors(self):
        """Images declared with a color follow the rules of other images. A copy keeps the four samples of each pixel,
        so that later draws can continue with them."""
        source = """
import "../../lib/graphics.vg";
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Mesh<Corner> edge = { {vec2(-1,-1)}, {vec2(0.0003472,-1)}, {vec2(-1,1)},
                      {vec2(0.0003472,-1)}, {vec2(0.0003472,1)}, {vec2(-1,1)} };
Array<int> out(3);
Image<vec4> color(vec4(0)); Image<vec4> other(vec4(0)); Depth shadow(shadowSize,1); Depth z(1);
gpu vec4 project(Corner v) { return vec4(v.p,0.5,1); }
gpu vec4 behind(Corner v) { return vec4(v.p,0.75,1); }
gpu void draw(Image<vec4>& c, float k) { parallel for (auto f : rasterize(screen, project, target(c))) f.emit(vec4(k)); }
gpu void deeper(Image<vec4>& c, Depth& d, float k) {
    parallel for (auto f : rasterize(screen, behind, target(c,d))) f.emit(vec4(k));
}
gpu void half(Image<vec4>& c, Depth& d) {
    parallel for (auto f : rasterize(edge, project, target(c,d))) f.emit(vec4(1));
}
gpu void invert(Image<vec4> old, Image<vec4>& c) {
    parallel for (auto f : rasterize(screen, project, target(c)))
        f.emit(vec4(1)-old[int(f.pixel.y),int(f.pixel.x)]);
}
gpu void bake() { parallel for (auto f : rasterize(screen, project, target(shadow))) f.emit(); }
gpu void red(Image<vec4> c) { parallel for (int i : range(1)) out[i] = int(c[1079,1439].x); }
gpu void three(Image<vec4> c) { parallel for (int i : range(3)) out[i] = int(4.0*c[5,719+i].x+0.5); }
gpu void deep(Depth d) { parallel for (int i : range(1)) out[i] = int(4*d[2047,2047]); }
cpu void see(Image<vec4> c) { red(c); print(out[0]); }
cpu void middle(Image<vec4> c) { three(c); for (int i=0; i<3; ++i) print(out[i]); }
cpu void both(Image<vec4> old, Image<vec4>& now) { draw(&now, 1.0); see(old); see(now); }
cpu void global(Image<vec4> old) { draw(&color, 1.0); see(old); }
cpu Image<vec4> current() { return color; }
cpu Image<vec4> render(Image<vec4> old) { Image<vec4> next(vec4(0)); invert(old, &next); return next; }
cpu void main() { BODY present(color); }
"""
        path = tools.example("views.vg")
        for body, expected, copies in (
                ("Image<vec4> old(2,2); draw(&color,1.0); old = color; draw(&color,0.0); see(old); see(color);",
                 [1, 0], 1),
                ("draw(&color,1.0); Image<vec4> old = current(); draw(&color,0.0); see(old); print(old.length());",
                 [1, 1080*1440], 1),
                # No pixels are copied if the image was only cleared, or if a clear replaces them.
                ("Image<vec4> old = color; clear(color, vec4(1)); see(old); see(color);", [0, 1], 0),
                ("see(color); Image<vec4> old = color; draw(&color,1.0); see(old);", [0, 0], 0),
                ("draw(&color,1.0); Image<vec4> old = color; clear(color, vec4(0)); see(old); see(color);", [1, 0], 0),
                ("draw(&color,1.0); Image<vec4> old = color; Image<vec4> more = old; draw(&color,0.0); see(more);",
                 [1], 1),
                ("Depth none = shadow; bake(); Depth old = shadow; clear(shadow,0); deep(none); print(out[0]);"
                 "deep(old); print(out[0]);", [4, 2], 0),
                ("draw(&color,1.0); Image<vec4> old = mipmaps(color); draw(&color,0.0); see(old);", [1], 1),
                ("color = other; half(&color,&z); middle(color); see(other);", [4, 1, 0, 0], 0),
                # The samples at the edge are part of the value.
                ("half(&color,&z); Image<vec4> old = color; draw(&color,0.0); clear(z,1); deeper(&old,&z,0.0);"
                 "half(&old,&z); middle(old);", [4, 1, 0], 1),
                ("half(&color,&z); color = mipmaps(color); half(&color,&z); middle(color);", [4, 1, 0], 1),
                ("for (int i=0; i<2; ++i) { clear(z,1); half(&color,&z); Image<vec4> t = color; color = other;"
                 "other = t; } middle(other); middle(color);", [4, 1, 0]*2, 0),
                # The saved depth still hides what lies behind the left half.
                ("half(&color,&z); Depth old = z; clear(z,1); deeper(&color,&z,0.0); half(&color,&z);"
                 "z = old; deeper(&color,&z,1.0); middle(color); deeper(&color,&old,0.0); middle(color);",
                 [4, 4, 4, 4, 1, 0], 1),
                ("both(color,&color); global(color);", [0, 1, 1], 1),
                ("invert(color,&color); see(color); invert(color,&color); see(color);", [1, 0], 1),
                ("for (int i=0; i<4; ++i) color = render(color); see(color);", [0], 0),
                ("for (int i=0; i<3; ++i) { Image<vec4> now = render(color); see(now); color = now; }", [1, 0, 1], 0)):
            with self.subTest(body):
                _, values, stats = self.execute(source.replace("BODY", body), source_path=path)
                self.assertEqual((values, stats["copies"]), (expected, copies))

    def test_draws(self):
        # The sampler follows the images that the fragment loop fetches.
        source = """
import "../../lib/graphics.vg";
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Image<vec4> pixels(2,2);
gpu vec4 project(Corner v) { return vec4(v.p,0.5,1); }
gpu void fill() { parallel for (int y, int x : range(2,2)) pixels[y,x] = vec4(1.0,0.0,1.0,1.0); }
gpu void draw(Image<vec4>& color, Depth& z, Image<vec4> tint, Image<vec4> a) {
    parallel for (auto f : rasterize(screen, project, target(color,z)))
        f.emit(a[1,0].rgb*sample(tint,vec2(0.5)).rgb);
}
cpu void main() {
    Image<vec4> tint(vec4(1,1,0,1)); Depth z(1.0);
    Image<vec4> color(SIZE);
    fill(); draw(&color,&z,tint,pixels); present(color);
}
"""
        path = tools.example("views.vg")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            image = tools.render(source.replace("SIZE", "vec4(0)"), Path(tmp), self.device, source_path=path)
            self.assertEqual(list(image[:4]), [255, 0, 0, 255])
            with self.assertRaises(subprocess.CalledProcessError):
                tools.render(source.replace("SIZE", "1080,1440"), Path(tmp), self.device, source_path=path)
            unread = source.replace("SIZE", "vec4(0)").replace("present(color)", "read(z); present(color)").replace(
                "cpu void main", "gpu void read(Depth z) { parallel for (int i : range(1)) pixels[0,0] = vec4(z[0,0]); }\ncpu void main")
            tested = source.replace("SIZE", "vec4(0)").replace("target(color,z)", "target(color,in z)").replace(
                "a[1,0].rgb", "a[1,0].rgb*z[0,0]")
            for program in unread, tested:
                with self.assertRaises(subprocess.CalledProcessError):
                    tools.render(program, Path(tmp), self.device, source_path=path)
        self.assertIn("VG E0102  z has four samples per pixel and color has one. Create z with a height", log.getvalue())
        self.assertEqual(len(re.findall(
            r"VG E0102  Cannot read z, which has four samples per pixel.*\n.*\n.* in main\(\)", log.getvalue())), 2)

    def test_fragments(self):
        source = """
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Depth mask(shadowSize, 0.25);
gpu vec4 project(Corner v) { return vec4(v.p + sample(mask,vec2(0.5)) - 0.25,0.5,1); }
gpu void stripes(Image<vec4>& a) {
    parallel for (int y, int x : range(8,8)) a[y,x] = vec4(x%2,x%2,1.0-float(x%2),1.0);
}
gpu void draw(Image<vec4>& color, Depth& z, Images<vec4> m) {
    parallel for (auto f : rasterize(screen, project, target(color,z))) {
        int x = int(f.pixel.x);
        vec3 rgb = tile(m[1],f.pixel/(f.pixel.y < 500.0 ? 8.0 : 4.0)).rgb;
        if (f.pixel.y < 1.0) rgb = m[x%2][0,1].rgb;
        else if (f.pixel.y < 2.0) rgb = vec3(f.pixel.x == 3.5 && f.pixel.y == 1.5 ? 1.0 : 0.0);
        else if (f.pixel.y < 3.0) rgb = mask[2047,x] == 0.25 ? vec3(0,1,0) : vec3(1,0,0);
        f.emit(rgb);
    }
}
cpu void main() {
    Image<vec4> a(8,8); stripes(&a);
    Images<vec4,srgb8> m(2,8,8); m[1] = a; m = mipmaps(m);
    Image<vec4> color(vec4(0)); Depth z(1);
    draw(&color,&z,m); present(color);
}
"""
        image, *_ = self.execute(source)
        for (y, x), color in (((0, 2), [0, 0, 0]), ((0, 3), [255, 255, 0]), ((1, 3), [255]*3), ((1, 4), [0]*3),
                              ((2, 9), [0, 255, 0]), ((400, 4), [0, 0, 255]), ((400, 5), [255, 255, 0]),
                              ((800, 4), [188]*3)):  # Two texels per pixel select level 1.
            self.assertPixel(image[4*(1440*y+x):][:3], color)

    def test_cube_fragments(self):
        """The level follows from the differences between neighbouring fragments. A draw can index and sample images."""
        source = """
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
gpu vec4 project(Corner v) { return vec4(v.p,0.5,1); }
gpu void face(Image<vec4>& a, int i) {
    parallel for (int y, int x : range(8,8)) a[y,x] = i == 4 ? vec4((x+y)%2,0,0,1) : vec4(0,0,1,1);
}
gpu void draw(Image<vec4>& color, Depth& z, Images<vec4> sky) {
    parallel for (auto f : rasterize(screen, project, target(color,z))) {
        vec2 at = f.pixel;
        vec3 rgb = cube(sky,vec3(1,at/1440.0)).rgb;
        if (at.x < 720.0) rgb = cube(sky,vec3((at.xy - 360.0)*0.0005,1)).rgb;
        if (at.y < 1.0) rgb = sky[4][0,int(at.x)%8].rgb + sample(sky[0],vec2(0.5)).rgb;
        else if (at.y > 1000.0) rgb = cube(sky,vec3(fract(at*0.5)*2.0-1.0,1)*vec3(0.5,0.5,1)).rgb;
        f.emit(rgb);
    }
}
cpu void main() {
    Image<vec4> a(8,8); Images<vec4> sky(6,8,8);
    for (int i=0; i<6; ++i) { face(&a,i); sky[i] = a; }
    sky = mipmaps(sky);
    Image<vec4> color(vec4(0)); Depth z(1);
    draw(&color,&z,sky); present(color);
}
"""
        image, *_ = self.execute(source)
        for (y, x), color in (((0, 2), [0, 0, 255]), ((0, 3), [255, 0, 255]), ((500, 1000), [0, 0, 255]),
                              ((1040, 1000), [188, 0, 0])):  # Two pixels span half of the face: an average.
            self.assertPixel(image[4*(1440*y+x):][:3], color)

    def run_app(self, source, folder):
        p = subprocess.run([tools.VG, "run", source, "--out", folder / source.stem,
                            "--", "--device", self.device, "--headless"], cwd=folder,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertNotRegex(p.stdout, "SYNC-HAZARD|VUID-|Validation Error")
        return p.stdout

    def test_png(self):
        pixels = bytes([0, 1, 10, 0, 11, 128, 254, 7, 255, 188, 90, 255, 3, 2, 1, 128, 40, 41, 42, 43, 99, 200, 250, 254])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tools.save_png(path/"in.png", 3, 2, pixels)
            (path/"copy.vg").write_text(f"""
import "{(tools.HERE/'lib'/'image.vg').as_posix()}";
Array<float> out(4);
gpu void see(Image<vec4> a) {{ parallel for (int i : range(1)) {{
    vec4 c = a[0,2]; out[0] = c.x; out[1] = c.y; out[2] = a.length(1); out[3] = a[1,0].w; }} }}
cpu void main() {{
    Image<vec4> a = readImage("in.png"); see(a); writePng("out.png", a);
    for (int i = 0; i < 4; ++i) print(out[i]);
}}""")
            log = self.run_app(path/"copy.vg", path)
            shown = [float(x) for x in re.findall(r"(?m)^[\d.]+$", log)]
            for x, y in zip(shown, (1.0, 0.502886, 3.0, 128/255), strict=True):
                self.assertAlmostEqual(x, y, delta=5e-4)
            self.assertEqual(self.pixels(path/"out.png"), pixels)
            # The file must have the size of the level.
            (path/"level.vg").write_text(f"""
import "{(tools.HERE/'lib'/'image.vg').as_posix()}";
cpu void main() {{
    Image<vec4> a(4,6); a = mipmaps(a); a.level(1) = readImage("in.png"); writePng("level.png", a.level(1));
}}""")
            self.run_app(path/"level.vg", path)
            self.assertEqual(self.pixels(path/"level.png"), pixels)
            # A file with 16 bits per channel is also read as sRGB, although it does not state its color space.
            tools.save_png(path/"in.png", 3, 2, bytes(x for value in pixels for x in (value, value)), depth=16)
            self.run_app(path/"copy.vg", path)
            self.assertEqual(self.pixels(path/"out.png"), pixels)

    def pixels(self, path):
        """Undo the row filters of an RGBA file."""
        data, at, packed = path.read_bytes(), 8, b""
        while at < len(data):
            n, kind = struct.unpack_from(">I4s", data, at)
            if kind == b"IHDR":
                width, height = struct.unpack_from(">II", data, at+8)
            packed += data[at+8:at+8+n] if kind == b"IDAT" else b""
            at += n+12
        raw, stride, rows = zlib.decompress(packed), 4*width, [bytes(4*width)]
        for y in range(height):
            method, *line = raw[y*(stride+1):][:stride+1]
            for x, up in enumerate(rows[-1]):
                left, corner = (line[x-4], rows[-1][x-4]) if x > 3 else (0, 0)
                paeth = min((left, up, corner), key=lambda v: abs(left+up-corner-v))
                line[x] = (line[x] + (0, left, up, (left+up)//2, paeth)[method]) % 256
            rows.append(bytes(line))
        return b"".join(rows[1:])

    def test_floor(self):
        """A PNG becomes a mipmapped texture on a mesh, a loop filters the picture, and it is presented."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"assets").mkdir()
            tools.save_png(path/"assets"/"coffee.png", 64, 64, bytes([255, 0, 0, 255]*64 + [0, 255, 0, 255]*64)*32)
            self.run_app(tools.example("floor.vg"), path)
            pixels = self.pixels(path/"preview.png")
        at = lambda y, x: list(pixels[4*(1440*y+x):][:4])
        self.assertEqual(at(10, 700), [196, 206, 221, 255])
        self.assertPixel(at(250, 700), [188, 188, 0, 255])  # Every smaller level is the mean of two rows.
        self.assertEqual({tuple(at(y, 700)[2:]) for y in range(250, 1080)}, {(0, 255)})
        self.assertGreater(max(at(y, 700)[0]-at(y, 700)[1] for y in range(700, 1080)), 200)
        self.assertGreater(max(at(y, 700)[1]-at(y, 700)[0] for y in range(700, 1080)), 200)
