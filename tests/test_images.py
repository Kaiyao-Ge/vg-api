"""Images as two-dimensional arrays: values, versions, stored formats and required errors."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import zlib

import demo
from .differential import observe
from .gpu import GpuTest
from .reference import evaluate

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
    "half": (rounded("float", "0.1", "2049.0", "1.0/3.0"), [0.0999755859375, 2048.0, 0.333251953125]),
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
LAYERS = """
gpu void see(Images<float> m, int k) {{ parallel for (int i : range(2)) out[i] = {}; }}
cpu void main() {{ Images<float> m(3,2,2); Image<float> a({}); m[0] = a; see(m,3); show(2); }}
"""
FAULTS = {
    "read row": (step("a[y,x] = a[y+1,x];"), "E0201"),
    "read column": (step("a[y,x] = a[y,x-1];"), "E0201"),
    "write row": (step("a[y-1,x] = 1.0;"), "E0201"),
    "write column": (step("a[y,x+1] = 1.0;"), "E0201"),
    "same pixel": (step("a[y,x/2] = 1.0;"), "E0203"),
    "no length": (SHOW + "cpu void main() { int n = 0; Image<float> a(2,n); lane(a); }", "E0202"),
    "clear a parameter": (SHOW + "cpu void wipe(Image<float> a) { clear(a, 1); }"
                          "cpu void main() { Image<float> a(1,1); wipe(a); lane(a); }", "E0102"),
    "layer index": (SHOW + LAYERS.format("sample(m[k],vec2(0.5))", "2,2"), "E0201"),
    "layer pixel": (SHOW + LAYERS.format("m[1][2,0]", "2,2"), "E0201"),
    "layer size": (SHOW + LAYERS.format("m[1][0,0]", "2,3"), "E0202"),
    "store layer index": ("cpu void main() { Images<float> m(2,1,1); Image<float> a(1,1); int k = 2; m[k] = a; }", "E0201"),
    "read-only layers": ("cpu void f(Images<float> m, Image<float> a) { m[0] = a; } "
                         "cpu void main() { Images<float> m(1,1,1); Image<float> a(1,1); f(m,a); }", "E0103"),
    "write srgb8": (SHOW + "cpu void main() { Image<vec4,srgb8> a(1,1); fill(&a); read(a); show(4); }", "E0102"),
}
RUN = "gpu void run() {{ {} }} cpu void main() {{ run(); }}"
REJECTED = {
    "three components": ("Image<vec3> a(2,2); cpu void main() {}", "E0101.*float, vec2 or vec4"),
    "unknown format": ("Image<vec4,half> a(2,2); cpu void main() {}", "E0101.*Cannot store vec4 as half"),
    "srgb8 of float": ("Image<float,srgb8> a(2,2); cpu void main() {}", "E0101.*Cannot store f32 as srgb8"),
    "one length": ("Image<vec4> a(2); cpu void main() {}", "E0101"),
    "format of a parameter": ("gpu void f(Image<vec4,f32> a) {} cpu void main() {}", "E0101"),
    "CPU pixel": ("cpu void main() { Image<float> a(2,2); print(a[0,0]); }", "E0101.*CPU code cannot index an image"),
    "one index": ("Image<float> a(2,2);" + RUN.format("parallel for (int i : range(2)) a[i] = 1.0;"), "E0101"),
    "fixed size": ("Image<vec4> a(vec4(0));" + RUN.format("parallel for (int i : range(2)) a[i,i] = vec4(1);"),
                   "E0101.*created with two lengths, not a"),
    "write a layer": ("Images<float> a(2,2,2);" + RUN.format("parallel for (int i : range(2)) a[i][0,0] = 1.0;"),
                      "E0101.*created with two lengths, not a"),
    "layer as a value": ("Images<float> m(2,2,2); cpu void main() { Image<float> a = m[0]; }", "E0101.*Sample m"),
    "layer argument": ("Images<float> m(2,2,2); gpu float f(Image<float> b) { return b[0,0]; } Array<float> x(2);" +
                       RUN.format("parallel for (int i : range(2)) x[i] = f(m[i]);"), "E0101.*got a layer"),
    "sample layers": ("Images<float> m(2,2,2); Array<float> x(2);" +
                      RUN.format("parallel for (int i : range(2)) x[i] = sample(m,vec2(0));"), "E0101.*expects an image"),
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


class ImagesTest(GpuTest):
    def test_values(self):
        for name, (source, expected) in PROGRAMS.items():
            for options in ({}, {"reference": True}):
                with self.subTest(name, options=options):
                    self.close(evaluate(source), (expected, None))
                    self.close(observe(source, "vulkan", options), (expected, None))

    def close(self, actual, expected):
        self.assertEqual(actual[1], expected[1])
        self.assertEqual(len(actual[0]), len(expected[0]))
        for x, y in zip(actual[0], expected[0]):
            self.assertAlmostEqual(x, y, delta=1e-6*max(1, abs(y)))

    def test_faults(self):
        for name, (source, code) in FAULTS.items():
            for options in ({}, {"reference": True}):
                with self.subTest(name, options=options):
                    self.assertEqual(evaluate(source), ([], code))
                    self.assertEqual(observe(source, "vulkan", options), ([], code))

    def test_rejected(self):
        for name, (source, message) in REJECTED.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                demo.parse(source)
        with self.assertRaisesRegex(ValueError, "E0102.*requires graphics"):
            demo.parse(PROGRAMS["in place"][0], target="cpu-ref")  # The native target shares this check.

    def test_limits(self):
        # Both counts fit an int. No device has an image axis this long.
        for source in (step("", size="50000,50000"), step("a[y,x] = 1.0;", ramp=False, size="1,2000000")):
            self.assertEqual(observe(source, "vulkan", {}), ([], "E0202"))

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
                                           ("some(&a,2,3);", [5, 2], 1)):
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

    def test_present(self):
        source = """
Image<vec4> color(3,5);
gpu void draw() {
    parallel for (int y, int x : range(3,5)) color[y,x] = vec4(x == 4 ? 1.0 : 0.0, y == 2 ? 0.5 : 0.0, 2.0, 1.0);
}
cpu void main() { while (nextFrame()) { draw(); present(color); } }
"""
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            image = demo.render(source, Path(tmp), self.device, frames=2, headless=True)
            width, height = struct.unpack_from("<II", (Path(tmp) / "frame.rgba").read_bytes())
        self.assertEqual((height, width, len(image)), (3, 5, 3*5*4))
        for (y, x), color in (((0, 0), [0, 0, 255, 255]), ((0, 4), [255, 0, 255, 255]),
                              ((2, 0), [0, 188, 255, 255])):  # 0.5 is 188 in sRGB.
            self.assertEqual(list(image[4*(5*y+x):][:4]), color)

    def test_draws(self):
        # The sampler follows the images that the fragment loop fetches.
        source = """
import "../lib/graphics.vg";
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Image<vec4> pixels(2,2);
gpu vec4 project(Corner v) { return vec4(v.p,0.5,1); }
gpu void fill() { parallel for (int y, int x : range(2,2)) pixels[y,x] = vec4(1.0,0.0,1.0,1.0); }
gpu void draw(Image<vec4> color, Depth z, Image<vec4> tint, Image<vec4> a) {
    parallel for (auto f : rasterize(screen, project, target(color,z)))
        f.emit(a[1,0].rgb*sample(tint,vec2(0.5)).rgb);
}
cpu void main() {
    Image<vec4> tint(vec4(1,1,0,1)); Depth z(1);
    Image<vec4> color(SIZE);
    fill(); draw(color,z,tint,pixels); present(color);
}
"""
        path = demo.EXAMPLES / "views.vg"
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            image = demo.render(source.replace("SIZE", "vec4(0)"), Path(tmp), self.device, source_path=path,
                                headless=True)
            self.assertEqual(list(image[:4]), [255, 0, 0, 255])
            with self.assertRaises(subprocess.CalledProcessError), redirect_stderr(log):
                demo.render(source.replace("SIZE", "4,4"), Path(tmp), self.device, source_path=path, headless=True)
        self.assertIn("VG E0102  Cannot draw into color", log.getvalue())

    def test_fragments(self):
        source = """
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Depth mask(shadowSize, 0.25);
gpu vec4 project(Corner v) { return vec4(v.p + sample(mask,vec2(0.5)) - 0.25,0.5,1); }
gpu void stripes(Image<vec4>& a) {
    parallel for (int y, int x : range(8,8)) a[y,x] = vec4(x%2,x%2,1.0-float(x%2),1.0);
}
gpu void draw(Image<vec4> color, Depth z, Images<vec4> m) {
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
    draw(color,z,m); present(color);
}
"""
        image, *_ = self.execute(source, headless=True)
        for (y, x), color in (((0, 2), [0, 0, 0]), ((0, 3), [255, 255, 0]), ((1, 3), [255]*3), ((1, 4), [0]*3),
                              ((2, 9), [0, 255, 0]), ((400, 4), [0, 0, 255]), ((400, 5), [255, 255, 0]),
                              ((800, 4), [188]*3)):  # Two texels per pixel select level 1.
            self.assertEqual(list(image[4*(1440*y+x):][:3]), color, (y, x))

    def run_app(self, source, folder):
        p = subprocess.run([sys.executable, "-B", demo.HERE / "vg.py", "run", source, "--out", folder / "app", "--",
                            "--device", self.device, "--headless"], cwd=folder, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, encoding="utf8")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertNotRegex(p.stdout, "SYNC-HAZARD|VUID-|Validation Error")
        return p.stdout

    def test_png(self):
        pixels = bytes([0, 1, 10, 0, 11, 128, 254, 7, 255, 188, 90, 255, 3, 2, 1, 128, 40, 41, 42, 43, 99, 200, 250, 254])
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            path = Path(tmp)
            demo.save_png(path/"in.png", 3, 2, pixels)
            (path/"copy.vg").write_text(f"""
import "{(demo.HERE/'lib'/'image.vg').as_posix()}";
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
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            path = Path(tmp)
            (path/"assets").mkdir()
            demo.save_png(path/"assets"/"coffee.png", 64, 64, bytes([255, 0, 0, 255]*64 + [0, 255, 0, 255]*64)*32)
            self.run_app(demo.EXAMPLES/"floor.vg", path)
            pixels = self.pixels(path/"preview.png")
        at = lambda y, x: list(pixels[4*(1440*y+x):][:4])
        self.assertEqual(at(10, 700), [196, 206, 221, 255])
        self.assertEqual(at(250, 700), [188, 188, 0, 255])  # Every smaller level is the mean of two rows.
        self.assertEqual({tuple(at(y, 700)[2:]) for y in range(250, 1080)}, {(0, 255)})
        self.assertGreater(max(at(y, 700)[0]-at(y, 700)[1] for y in range(700, 1080)), 200)
        self.assertGreater(max(at(y, 700)[1]-at(y, 700)[0] for y in range(700, 1080)), 200)
