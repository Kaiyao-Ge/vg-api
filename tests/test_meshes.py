"""Meshes made at run time: values, index buffers, facing and integer attributes."""
from contextlib import redirect_stderr
import io
import re
import subprocess
import unittest

import demo
from .differential import mismatch, observe
from .gpu import GpuTest
from .reference import evaluate

POINTS = """
struct Point { float x; int id; };
Array<float> seen(4);
gpu void read(Mesh<Point> m) { parallel for (auto v : m.vertices) seen[v.id] = v.x; }
gpu void move(Mesh<Point>& m, float by) { parallel for (auto v : m.vertices) { v.x += by; } }
gpu bool above(Point p, float low) { return p.x > low; }
gpu Array<Point> select(Array<Point> a, float low) { return filter(a, above, low); }
cpu void show(Mesh<Point> m) {
    read(m);
    for (int i=0; i<4; ++i) print(seen[i]);
}
cpu Array<Point> points(int n) {
    Array<Point> a(n);
    for (int i=0; i<n; ++i) a[i] = Point{i+1, i};
    return a;
}
cpu Array<int> corners(int a, int b, int c) {
    Array<int> at(3);
    at[0] = a; at[1] = b; at[2] = c;
    return at;
}
cpu Mesh<Point> make(int n) { return mesh(points(n), corners(0, 1, n-1)); }
cpu Array<int> flat(int n) { Array<int> a(n); return a; }
cpu void shift(Mesh<Point>& m) { move(&m, 10); }
cpu void main() { BODY }
"""
PROGRAMS = {
    "indexed": ("show(make(4));", [1, 2, 3, 4]),
    "triangles": ("show(mesh(points(3)));", [1, 2, 3, 0]),
    "assigned copy": ("Mesh<Point> a = make(4); Mesh<Point> b = a; move(&b, 10); show(a); show(b);",
                      [1, 2, 3, 4, 11, 12, 13, 14]),
    "changed source": ("Mesh<Point> a = make(4); Mesh<Point> b = a; move(&a, 10); show(b); b = a; show(b);",
                       [1, 2, 3, 4, 11, 12, 13, 14]),
    "changed array": ("Array<Point> p = points(3); Mesh<Point> a = mesh(p); p[1].x = 9; show(a); print(p[1].x);",
                      [1, 2, 3, 0, 9]),
    "changed mesh": ("Array<Point> p = points(3); Mesh<Point> a = mesh(p); move(&a, 5); show(a); print(p[0].x);",
                     [6, 7, 8, 0, 1]),
    "borrowed": ("Mesh<Point> a = make(4); shift(&a); show(a);", [11, 12, 13, 14]),
    "chosen": ("Mesh<Point> a = make(4); Mesh<Point> b = mesh(points(3)); int n = 1;"
               "Mesh<Point> c = n > 0 ? a : b; move(&c, 1); show(c); show(a);", [2, 3, 4, 5, 1, 2, 3, 4]),
    "live length": ("Array<Point> p(4); for (int i=0; i<4; ++i) p[i] = Point{i+1,i}; show(mesh(select(p, 1)));",
                    [0, 2, 3, 4]),
}
FAULTS = {
    "vertex count": ("mesh(points(4));", "E0202", "three vertices per triangle (count 4)"),
    "index count": ("mesh(points(3), flat(4));", "E0202", "three indices per triangle (count 4)"),
    "empty": ("mesh(select(three, 9));", "E0202", "at least one vertex"),
    "too large": ("mesh(points(3), corners(0,3,1));", "E0201", "(index 3, length 3) at position 1"),
    "negative": ("mesh(points(3), corners(0,1,-1));", "E0201", "(index -1, length 3) at position 2"),
}

SCREEN = """
struct V { vec2 p; float u; int id; };
Mesh<V> clockwise = { {vec2(-1,-1),0,1}, {vec2(3,-1),2,2}, {vec2(-1,3),0,3} };
Mesh<V> counter = { {vec2(-1,-1),0,1}, {vec2(-1,3),0,3}, {vec2(3,-1),2,2} };
struct Tile { float x; int id; };
struct Paint { vec3 rgb; int id; };
gpu vec4 project(V v) { return vec4(v.p, 0.5, 1); }
gpu vec4 place(V v, Tile t) { return vec4(v.p.x + t.x, v.p.y, 0.5, 1); }
gpu int number(V v, Tile t) { return t.id; }
gpu Paint paint(V v, Tile t) { return Paint{vec3(1), t.id}; }
gpu vec3 color(int id) { return id == 1 ? vec3(1,0,0) : id == 2 ? vec3(0,1,0) : vec3(0,0,1); }
gpu void draw(Mesh<V> m, Image<vec4> dst, Depth z, int id) {
    parallel for (auto f : rasterize(m, project, target(dst,z))) f.emit(color(id));
}
gpu void slide(Mesh<V>& m, float x) { parallel for (auto v : m.vertices) { v.p.x += x; } }
gpu bool kept(Tile t, int id) { return t.id == id; }
gpu Array<Tile> choose(Array<Tile> a, int id) { return filter(a, kept, id); }
cpu Mesh<V> box(float x0, float x1) {
    Array<V> v(4);
    Array<int> at(6);
    v[0] = V{vec2(x0,-1),0,1}; v[1] = V{vec2(x0,1),0,2}; v[2] = V{vec2(x1,1),1,3}; v[3] = V{vec2(x1,-1),1,3};
    at[1] = 1; at[2] = 2; at[4] = 2; at[5] = 3;
    return mesh(v, at);
}
GPU
cpu void main() {
    while (nextFrame()) {
        Image<vec4> dst(vec4(0)); Depth z(1);
        BODY
        present(dst);
    }
}
"""

class MeshTest(GpuTest):
    def test_values(self):
        for name, (body, expected) in PROGRAMS.items():
            with self.subTest(name):
                source = POINTS.replace("BODY", body)
                self.assertEqual(evaluate(source), (expected, None))
                for options in ({}, {"storage": "device"}, {"reference": True}):
                    self.assertEqual(mismatch((expected, None), observe(source, "vulkan", options)), "")

    def test_faults(self):
        for name, (make, code, text) in FAULTS.items():
            with self.subTest(name):
                source = POINTS.replace("BODY", f"Array<Point> three(3); print(7); Mesh<Point> m = {make} print(8);")
                self.assertEqual(evaluate(source), ([7], code))
                with redirect_stderr(io.StringIO()) as log, self.assertRaises(subprocess.CalledProcessError):
                    self.execute(source)
                self.assertRegex(log.getvalue(), f"^VG {code}  .*{re.escape(text)}\n  courtyard.vg:.*main")

    def test_value_errors(self):
        for body, error in (("Mesh<Point> a = make(3); move(a, 1);", "E0103.*pass &m"),
                            ("print(1); Mesh<Point> a = make(3); twice(&a, &a);", "E0103.*overlapping"),
                            ("Mesh<Point> a = make(3); keep(a);", "E0103.*read-only"),
                            ("Mesh<Point> a = mesh(corners(0,1,2));", "mesh expects"),
                            ("Mesh<Point> a = mesh(points(3), points(3));", "mesh expects")):
            extra = "cpu void twice(Mesh<Point>& a, Mesh<Point>& b) { move(&a, 1); }\n"
            if "keep" in body:
                extra += "cpu void keep(Mesh<Point> a) { move(&a, 1); }\n"
            with self.subTest(body), self.assertRaisesRegex(ValueError, error):
                demo.parse(POINTS.replace("cpu void main", extra + "cpu void main").replace("BODY", body))

    def test_copies_only_after_a_change(self):
        """Neither making, passing nor saving a mesh copies its vertices."""
        shared = "Mesh<Point> a = make(4); Mesh<Point> b = a; show(b); show(a);"
        for body, copies in ((shared, 0), (shared + "move(&a, 1); move(&a, 1);", 1)):
            _, stats = self.run_program(POINTS.replace("BODY", body))
            self.assertEqual(stats["copies"], copies)

    def pixels(self, body, functions="", **options):
        """The colors at the centers of four columns, and the counters."""
        source = SCREEN.replace("BODY", body).replace("GPU", functions)
        image, _, stats = self.execute(source, headless=True, **options)
        names = {(0,0,0): "K", (255,0,0): "R", (0,255,0): "G", (0,0,255): "B"}
        row = 540 * 1440
        return "".join(names.get(tuple(image[4*(row+x):4*(row+x)+3]), "?") for x in (180, 540, 900, 1260)), stats

    def test_draw_indexed(self):
        colors, stats = self.pixels("draw(box(-1,0), dst, z, 1); draw(box(0.5,1), dst, z, 2);")
        self.assertEqual(colors, "RRKG")
        self.assertEqual(stats["triangles"], 4)

    def test_draw_keeps_the_value(self):
        colors, _ = self.pixels("Mesh<V> a = box(-1,-0.5); Mesh<V> b = a; slide(&b, 1.5);"
                                "draw(a, dst, z, 1); draw(b, dst, z, 2); slide(&a, 0.5); draw(a, dst, z, 3);", frames=3)
        self.assertEqual(colors, "RBKG")

    def test_replace_global(self):
        colors, _ = self.pixels("draw(clockwise, dst, z, 1); clockwise = box(-1,0); clear(z, 1);"
                                "draw(clockwise, dst, z, 2);")
        self.assertEqual(colors, "GGRR")

    def test_facing(self):
        """Clip space points down, so the first triangle runs clockwise on the screen."""
        draw = """gpu void side(Mesh<V> m, Image<vec4> dst, Depth z, int id) {
    parallel for (auto f : rasterize(SIDE(m), project, target(dst,z))) f.emit(color(id)); }"""
        for side, mesh, colors in (("front", "clockwise", "KKKK"), ("back", "clockwise", "RRRR"),
                                   ("front", "counter", "RRRR"), ("back", "counter", "KKKK"),
                                   ("front", "box(-1,0)", "RRKK"), ("back", "box(-1,0)", "KKKK")):
            with self.subTest(side=side, mesh=mesh):
                self.assertEqual(self.pixels(f"side({mesh}, dst, z, 1);", draw.replace("SIDE", side))[0], colors)

    def test_facing_depth_only(self):
        code = """gpu void cast(Mesh<V> m, Depth s) {
    parallel for (auto f : rasterize(front(m), project, depthOnly(s))) f.emit();
}
gpu void look(Depth s, Image<vec4> dst, Depth z) {
    parallel for (auto f : rasterize(clockwise, project, target(dst,z)))
        f.emit(texture(s, vec2(0.5)).r < 0.75 ? vec3(1,0,0) : vec3(0,1,0));
}"""
        for mesh, colors in (("clockwise", "GGGG"), ("counter", "RRRR")):
            self.assertEqual(self.pixels(f"Depth s(shadowSize,1); cast({mesh}, s); look(s, dst, z);", code)[0], colors)

    def test_integer_attributes(self):
        """The first vertex decides, while the float beside it still varies."""
        code = """gpu void ids(Mesh<V> m, Image<vec4> dst, Depth z) {
    parallel for (auto f : rasterize(m, project, target(dst,z))) f.emit(f.u < 0.5 ? color(f.id) : vec3(0,0,1)); }"""
        self.assertEqual(self.pixels("ids(clockwise, dst, z);", code)[0], "RRBB")
        # The two triangles of the box start at its first vertex.
        self.assertEqual(self.pixels("ids(box(-1,1), dst, z);", code)[0], "RRBB")

        with self.assertRaisesRegex(ValueError, "E0102.*integer attributes"):
            self.pixels("ids(clockwise, dst, z);", code, glsl=True)

    def test_gpu_indices(self):
        """Indices and vertices from the GPU, replaced while earlier frames still draw."""
        code = """gpu void bend(Array<V> v, Array<int> at, float x, Array<V>& a, Array<int>& b) {
    parallel for (int i : range(v.length())) a[i] = V{vec2(v[i].p.x + x, v[i].p.y), v[i].u, v[i].id};
    parallel for (int i : range(at.length())) b[i] = at[at.length()-1-i]; }
cpu Mesh<V> bent(float x) {
    Array<V> v(3); Array<int> at(3); Array<V> a(3); Array<int> b(3);
    v[0] = V{vec2(-1,-1),0,1}; v[1] = V{vec2(-1,3),0,2}; v[2] = V{vec2(3,-1),1,3};
    at[1] = 1; at[2] = 2;
    bend(v, at, x, &a, &b);
    return mesh(a, b);
}
int frame = 0;"""
        self.assertEqual(self.pixels("draw(bent(frame*0.5), dst, z, frame+1); ++frame;", code, frames=3)[0], "KKBB")

    def test_instances(self):
        code = """gpu void tiles(Mesh<V> m, Array<Tile> t, Image<vec4> dst, Depth z) {
    parallel for (auto f : instances(front(m), t, place, PAYLOAD, target(dst,z))) f.emit(color(FIELD)); }"""
        body = """Array<Tile> t(3); t[0] = Tile{0,1}; t[1] = Tile{0.5,2}; t[2] = Tile{1.5,3};
        tiles(box(-1,-0.5), TILES, dst, z);"""
        for payload, field in (("number", "f"), ("paint", "f.id")):
            draw = code.replace("PAYLOAD", payload).replace("FIELD", field)
            with self.subTest(payload):
                colors, stats = self.pixels(body.replace("TILES", "t"), draw)
                self.assertEqual((colors, stats["indirect_draws"]), ("RGKB", 0))
                colors, stats = self.pixels(body.replace("TILES", "choose(t, 2)"), draw)
                self.assertEqual((colors, stats["indirect_draws"]), ("KGKK", 1))


if __name__ == "__main__":
    unittest.main()
