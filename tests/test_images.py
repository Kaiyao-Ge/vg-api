"""Images as two-dimensional arrays: values, versions, stored formats and required errors."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import struct
import subprocess
import tempfile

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
}
FAULTS = {
    "read row": (step("a[y,x] = a[y+1,x];"), "E0201"),
    "read column": (step("a[y,x] = a[y,x-1];"), "E0201"),
    "write row": (step("a[y-1,x] = 1.0;"), "E0201"),
    "write column": (step("a[y,x+1] = 1.0;"), "E0201"),
    "same pixel": (step("a[y,x/2] = 1.0;"), "E0203"),
    "no length": (SHOW + "cpu void main() { int n = 0; Image<float> a(2,n); lane(a); }", "E0202"),
    "clear a parameter": (SHOW + "cpu void wipe(Image<float> a) { clear(a, 1); }"
                          "cpu void main() { Image<float> a(1,1); wipe(a); lane(a); }", "E0102"),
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
                   "E0101.*a needs two lengths"),
    "image in a helper": ("Image<float> a(2,2); gpu float f(Image<float> b) { return b[0,0]; }" +
                          RUN.format("parallel for (int i : range(1)) a[i,i] = f(a);"), "E0101.*Pass pixels"),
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
        f.emit(a[1,0].rgb*texture(tint,vec2(0.5)).rgb);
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
