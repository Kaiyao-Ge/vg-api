"""Drawing into sized images: several outputs, depth, blending, samples and saved values."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from unittest.mock import patch

import demo
from .cases import each
from .differential import observe
from .gpu import RESOLVES, GpuTest

LIBRARY = f'import "{(demo.LIB / "graphics.vg").as_posix()}";\n'
# LEFT covers the pixels with x < 0 in clip space. A 1 x 4 target then has two covered pixels.
SHAPES = LIBRARY + """
struct Corner { vec2 p; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Mesh<Corner> left = { {vec2(-1,-1)}, {vec2(0,-1)}, {vec2(-1,1)}, {vec2(0,-1)}, {vec2(0,1)}, {vec2(-1,1)} };
Mesh<Corner> part = { {vec2(-1,-1)}, {vec2(0.125,-1)}, {vec2(-1,1)}, {vec2(0.125,-1)}, {vec2(0.125,1)}, {vec2(-1,1)} };
Array<float> out(64);
Image<vec4> a(1,4);
Depth z(1,4);
gpu vec4 front(Corner v) { return vec4(v.p,0.25,1); }
gpu vec4 middle(Corner v) { return vec4(v.p,0.5,1); }
gpu vec4 back(Corner v) { return vec4(v.p,0.75,1); }
gpu void reds(Image<vec4> c) { parallel for (int x : range(c.length(1))) out[x] = c[0,x].x; }
gpu void alphas(Image<vec4> c) { parallel for (int x : range(c.length(1))) out[x] = c[0,x].w; }
gpu void depths(Depth d) { parallel for (int x : range(d.length(1))) out[x] = d[0,x]; }
cpu void show(int n) { for (int i=0; i<n; ++i) print(out[i]); }
"""

# The statistics come with whole numbers only.
QUARTERS = "cpu void quarters(int n) { for (int i=0; i<n; ++i) print(int(4*out[i])); }"


def draws(body, main, extra=""):
    return SHAPES + extra + f"gpu void draw() {{ {body} }}\ncpu void main() {{ {main} present(a); }}\n"


def draw(mesh, project, target, emit):
    return f"parallel for (auto f : rasterize({mesh}, {project}, target({target}))) f.{emit};\n"


PROGRAMS = {
    "keeps pixels": (draws(draw("left", "middle", "a,z", "emit(vec4(2,0,0,0.5))"),
                           "clear(a, vec4(3)); draw(); reds(a); show(4); alphas(a); show(4); depths(z); show(4);"),
                     [2, 2, 3, 3, 0.5, 0.5, 3, 3, 0.5, 0.5, 1, 1]),
    "color without alpha": (draws(draw("left", "middle", "a", "emit(vec3(2))"), "draw(); alphas(a); show(4);"),
                            [1, 1, 0, 0]),
    "several outputs": (draws(
        draw("left", "middle", "a,n,s,b,z", "emit(Out{vec4(1,2,3,4),vec2(5,6),7.0,vec4(1,0,0,1)})") +
        "parallel for (int i : range(2)) { out[4*i] = a[0,3*i].y; out[4*i+1] = n[0,3*i].y; out[4*i+2] = s[0,3*i];"
        "out[4*i+3] = b[0,3*i].x; }", "draw(); show(8);",
        "struct Out { vec4 color; vec2 n; float s; vec4 b; };"
        "Image<vec2> n(1,4); Image<float,f32> s(1,4); Image<vec4,srgb8> b(1,4);"), [2, 6, 7, 1, 0, 0, 0, 0]),
    "depth only": (draws(draw("left", "middle", "z", "emit()") + draw("screen", "back", "z", "emit()"),
                         "draw(); depths(z); show(4);"), [0.5, 0.5, 0.75, 0.75]),
    "discard without a color": (draws("""
        parallel for (auto f : rasterize(screen, middle, target(z))) if (cut[int(f.pixel.x)] > 0) discard; else f.emit();
        parallel for (auto f : rasterize(screen, back, target(z))) { if (f.pixel.x < 1.0) discard; f.emit(); }""",
        "cut[0] = 1; cut[2] = 1; draw(); depths(z); show(4);", "Array<int> cut(4);"), [1, 0.5, 0.75, 0.5]),
    "only test depth": (draws(
        draw("left", "middle", "z", "emit()") + draw("screen", "back", "a,in z", "emit(vec3(1))") +
        draw("left", "front", "a,in z", "add(vec3(z[0,0]))"), "draw(); reds(a); show(4); depths(z); show(4);"),
        [0.5, 0.5, 1, 1, 0.5, 0.5, 1, 1]),
    "no depth": (draws(draw("screen", "front", "a", "emit(vec3(1))") + draw("left", "back", "a", "emit(vec3(2))"),
                       "draw(); reds(a); show(4);"), [2, 2, 1, 1]),
    # In the other order the first two pixels would be 0.75.
    "over in order": (draws(
        draw("left", "middle", "a", "over(vec4(0.5,0,0,0.5))") +
        draw("screen", "middle", "a", "over(vec4(0.25,0,0,0.75))"),
        "clear(a, vec4(1,0,0,0)); draw(); reds(a); show(4); alphas(a); show(4);"),
        [0.5, 0.5, 0.5, 0.5, 0.875, 0.875, 0.75, 0.75]),
    "add keeps alpha": (draws(
        draw("left", "middle", "a", "add(vec3(0.5))")*2, "clear(a, vec4(1,0,0,0.25)); draw();"
        "reds(a); show(4); alphas(a); show(4);"), [2, 2, 1, 1, 0.25, 0.25, 0.25, 0.25]),
    # A draw changes level 0 only, so the smaller levels no longer belong to the image.
    "drops levels": (draws(
        draw("left", "middle", "a", "emit(vec3(2))"),
        "clear(a, vec4(4)); a = mipmaps(a); Image<vec4> b = a; draw(); far(a); show(4); far(b); show(4);",
        "gpu void far(Image<vec4> c) { parallel for (int x : range(4)) out[x] = sample(c,vec2(0.25*x+0.125,0.5),1).x; }"),
        [2, 2, 4, 4, 4, 4, 4, 4]),
    "clears layers": (draws(
        draw("left", "middle", "a", "emit(vec3(2))"),
        "clear(m, vec4(3)); draw(); m[0] = a; mixed(); show(4); clear(m, vec4(5)); mixed(); show(4);",
        "Images<vec4> m(2,1,4); gpu void mixed() { parallel for (int x : range(4)) out[x] = m[x%2][0,x].x; }"),
        [2, 3, 0, 3, 5, 5, 5, 5]),
    "blend several": (draws(
        draw("left", "middle", "a,b", "over(Two{vec4(1,0,0,0.5),vec4(3,0,0,0)})"),
        "clear(a, vec4(4)); draw(); reds(a); show(4); reds(b); show(4);",
        "struct Two { vec4 a; vec4 b; }; Image<vec4> b(1,4);"), [3, 3, 4, 4, 3, 3, 0, 0]),
    "loop between draws": (draws(
        draw("screen", "middle", "a", "emit(vec3(1))") +
        "parallel for (int y, int x : range(1,4)) a[y,x] = vec4(float(x));" +
        draw("left", "middle", "a", "add(vec3(0.5))"), "draw(); reds(a); show(4);"), [0.5, 1.5, 2, 3]),
    "saved value": (draws(draw("left", "middle", "a,z", "add(vec3(1))"), """
        Image<vec4> first = a; Depth far = z;
        draw(); draw();
        reds(first); show(4); reds(a); show(4); depths(far); show(4); depths(z); show(4);"""),
        [0]*4 + [1, 1, 0, 0] + [1]*4 + [0.5, 0.5, 1, 1]),
    # Reading the argument means the value at the call, as for arrays.
    "one image as source and target": (draws("", """
        clear(a, vec4(2)); twice(a, &a); reds(a); show(4);""", """
gpu void twice(Image<vec4> src, Image<vec4>& dst) {
    parallel for (auto f : rasterize(left, middle, target(dst))) f.emit(vec4(3.0*src[0,0].x));
}""").replace("gpu void draw() {  }\n", ""), [6, 6, 2, 2]),
    "run-time size": (draws("", """
        int n = 2;
        for (int i=0; i<2; ++i) {
            Image<vec4> c(1,2*n); Depth d(1,2*n);
            paint(&c, &d); reds(c); show(2*n);
            n = 1;
        }""", """
gpu void paint(Image<vec4>& c, Depth& d) {
    parallel for (auto f : rasterize(left, middle, target(c,d))) f.emit(vec3(1));
}""").replace("gpu void draw() {  }\n", ""), [1, 1, 0, 0, 1, 0]),
    # The edge at 2.25 pixels covers one of the four samples of pixel 2.
    "smooth": (draws(draw("part", "middle", "smooth(a),z", "emit(vec3(1))"),
                     "draw(); reds(a); show(4); depths(z); show(4);"), [1, 1, 0.25, 0, 0.5, 0.5, 1, 1]),
    "smooth without depth": (draws(draw("part", "middle", "smooth(a)", "add(vec3(1))"),
                                   "clear(a, vec4(1)); draw(); reds(a); show(4);"), [2, 2, 1.25, 1]),
    "smooth starts from the new pixels": (draws(
        draw("part", "middle", "smooth(a),z", "emit(vec3(1))") +
        "parallel for (int y, int x : range(1,4)) a[y,x] = vec4(0.5);" +
        draw("part", "front", "smooth(a),in z", "add(vec3(1))") +
        draw("screen", "middle", "smooth(a),z", "add(vec3(8))"),
        "draw(); reds(a); show(4);"), [1.5, 1.5, 8.75, 8.5]),
    "output on every branch": (draws("""
        parallel for (auto f : rasterize(screen, middle, target(a))) {
            float x = f.pixel.x;
            if (x < 1.0) discard;
            if (x < 2.0) { float k = 5.0; f.emit(vec4(k)); }
            else if (x < 3.0) discard;
            else { if (x > 9.0) discard; else f.emit(vec3(7)); }
        }""", "clear(a, vec4(3)); draw(); reds(a); show(4);"), [3, 5, 3, 7]),
    "several outputs on branches": (draws("""
        parallel for (auto f : rasterize(screen, middle, target(a,s)))
            if (f.pixel.x < 2.0) f.emit(Out{vec4(1),2.0}); else f.emit(Out{vec4(3),4.0});""",
        "draw(); reds(a); show(4); lane(s); show(4);", """struct Out { vec4 color; float s; }; Image<float> s(1,4);
gpu void lane(Image<float> c) { parallel for (int x : range(4)) out[x] = c[0,x]; }"""), [1, 1, 3, 3, 2, 2, 4, 4]),
    "add on branches": (draws("""
        parallel for (auto f : rasterize(part, middle, target(smooth(a),z)))
            if (f.pixel.x < 1.0) f.add(vec3(1)); else f.add(vec3(2));""",
        "clear(a, vec4(4)); draw(); reds(a); show(4);"), [5, 6, 4.5, 4]),
    # A length is not a read of the pixels.
    "length of its targets": (draws(
        draw("screen", "sized", "a,z", "emit(vec4(z.length(1) + 10*wide(a) + 100*deep(z)))"),
        "draw(); reds(a); show(2); depths(z); show(2);", """
gpu vec4 sized(Corner v) { return vec4(v.p, 1.0/float(z.length(1)), 1); }
gpu int wide(Image<vec4> c) { return c.length(1); }
gpu int deep(Depth d) { return d.length(1); }"""), [444, 444, 0.25, 0.25]),
    "length of a camera depth": (draws(
        "parallel for (int i : range(1)) { out[0] = far.length(0); out[1] = far.length(); }",
        "draw(); show(2); print(far.length(1));", "Depth far(1);"), [1080, 1080*1440, 1440]),
    "size of a shadow": (draws(
        draw("screen", "middle", "shadow", "emit()") + """
        parallel for (int y, int x : range(shadow.length(0),shadow.length(1))) soft[y,x] = shadow[y,x];
        parallel for (int i : range(4)) out[i] = soft[100+600*i,100+600*i];""",
        "draw(); show(4); print(shadow.length(0)); print(shadow.length());",
        "Depth shadow(shadowSize,1); Image<float> soft(2048,2048);"), [0.5]*4 + [2048, 2048*2048]),
    "smooth outputs": (draws(
        draw("part", "middle", "smooth(a),smooth(b)", "add(Two{vec3(1),vec3(2)})"),
        "clear(b, vec4(1)); draw(); reds(a); show(4); reds(b); show(4);",
        "struct Two { vec3 a; vec3 b; }; Image<vec4,f32> b(1,4);"), [1, 1, 0.25, 0, 3, 3, 1.5, 1]),
    # Both draws cover their own samples of pixel 2, so nothing of the old color remains there.
    "smooth draws share samples": (draws(
        draw("part", "middle", "smooth(a)", "emit(vec4(4))") + draw("rest", "middle", "smooth(a)", "emit(vec4(8))"),
        "draw(); reds(a); show(4);", "Mesh<Corner> rest = { {vec2(0.125,-1)}, {vec2(1,-1)}, {vec2(0.125,1)}, "
        "{vec2(1,-1)}, {vec2(1,1)}, {vec2(0.125,1)} };"), [4, 4, 7, 8]),
    # A fixed-point format limits the output before it blends.
    "blend bytes": (draws(
        draw("screen", "middle", "a", "add(vec3(-0.5))") + draw("screen", "middle", "b", "add(vec3(-0.5))"),
        "clear(a, vec4(1)); clear(b, vec4(1)); draw(); reds(a); show(1); reds(b); show(1);",
        "Image<vec4,unorm8> b(1,4);"), [0.5, 1]),
}
# This once crashed the shader compiler of the NVIDIA driver.
PROGRAMS["record and remainder"] = draws(draw("screen", "middle", "a", "emit(vec3(shade(int(f.pixel.x))))"), """
    for (int i=0; i<4; ++i) q[i] = Item{float(i%3),29+i}; draw(); reds(a); show(4);""", """
struct Item { float w; int k; };
Array<Item> q(4);
gpu float shade(int i) { Item v = q[i]; return v.w > 0.5 ? float(v.k%30) : 7.0; }
"""), [7, 0, 1, 7]

# A draw writes one layer or one level like any other image.
PAINT = """
gpu void paint(Mesh<Corner> m, Image<vec4>& c, float v) {
    parallel for (auto f : rasterize(m, middle, target(c))) f.emit(vec4(v,v,v,1));
}
gpu void deep(Mesh<Corner> m, Image<vec4>& c, Depth& d, float v) {
    parallel for (auto f : rasterize(m, middle, target(c,d))) f.emit(vec4(v));
}
struct Both { vec4 a; vec4 b; };
gpu void both(Image<vec4>& c, Image<vec4>& d) {
    parallel for (auto f : rasterize(left, middle, target(c,d))) f.emit(Both{vec4(1),vec4(2)});
}
gpu void behind(Image<vec4>& c, Depth& d) {
    parallel for (auto f : rasterize(screen, back, target(c,d))) f.emit(vec4(9));
}
gpu void soften(Image<vec4>& c) { parallel for (auto f : rasterize(part, middle, target(smooth(c)))) f.emit(vec4(4)); }
gpu void brighter(Image<vec4> old, Image<vec4>& c) {
    parallel for (auto f : rasterize(screen, middle, target(c))) f.emit(old[0,int(f.pixel.x)] + vec4(1));
}
cpu void see(Image<vec4> c) { reds(c); show(c.length(1)); }
cpu void paintAll(Images<vec4>& m, float v) { for (int i=0; i<m.length(0); ++i) paintOne(&m[i], v+i); }
cpu void paintOne(Image<vec4>& c, float v) { paint(left, &c, v); }
"""
for name, (body, expected) in {
        "layers": ("Images<vec4> m(3,1,4); clear(m, vec4(7)); paintAll(&m, 1); Images<vec4> old = m;"
                   "paint(screen, &m[1], 5); for (int i=0; i<3; ++i) see(m[i]); see(old[1]);",
                   [1, 1, 7, 7, 5, 5, 5, 5, 3, 3, 7, 7, 2, 2, 7, 7]),
        "levels": ("Image<vec4> c(1,4); clear(c, vec4(8)); c = mipmaps(c); Depth d(1,2); clear(d, 1);"
                   "deep(left, &c.level(1), &d, 2); behind(&c.level(1), &d); paint(left, &c.level(0), 3);"
                   "for (int k=0; k<3; ++k) see(c.level(k));",
                   [3, 3, 8, 8, 2, 9, 8]),
        "smooth level": ("Image<vec4> c(1,8); c = mipmaps(c); soften(&c.level(1)); see(c.level(1)); see(c.level(2));",
                         [4, 4, 1, 0, 0, 0]),
        "same part": ("Images<vec4> m(2,1,2); brighter(m[1], &m[0]); brighter(m[0], &m[0]);"
                      "brighter(m[0], &m[1]); see(m[0]); see(m[1]);",
                      [2, 2, 3, 3]),
        "two layers": ("Images<vec4> m(3,1,4); clear(m, vec4(7)); both(&m[2], &m[0]); int i = 1; both(&m[i], &m[i+1]);"
                       "for (int k=0; k<3; ++k) see(m[k]);", [2, 2, 7, 7, 1, 1, 7, 7, 2, 2, 7, 7]),
        "level below": ("Image<vec4> c(1,4); c = mipmaps(c); paint(left, &c.level(0), 1);"
                        "for (int k=1; k<c.levels(); ++k) brighter(c.level(k-1), &c.level(k));"
                        "see(c.level(1)); see(c.level(2));",
                        [2, 2, 3]),
        "depth": ("Image<vec4> c(1,4); deep(left, &c, &z.level(0), 1); behind(&c, &z); print(z.levels());"
                  "see(c); depths(z.level(0)); show(4);",
                  [1, 1, 1, 9, 9, 0.5, 0.5, 0.75, 0.75]),
        "formats": ("Images<vec4,srgb8> m(2,1,4); paint(left, &m[1], 1); Images<vec4,f32> n(2,1,4); n[0] = m[1];"
                    "paint(left, &n[1], 300); see(m[1]); see(n[0]); see(n[1]);",
                    [1, 1, 0, 0, 1, 1, 0, 0, 300, 300, 0, 0]),
        "made from a color": ("Image<vec4> c(vec4(0)); Depth d(1); deep(left, &c.level(0), &d, 1); c = mipmaps(c);"
                              "print(c.levels()); paint(left, &c.level(1), 0); paint(right, &c.level(1), 1);"
                              "paint(right, &c.level(0), 1); ends(c.level(0)); ends(c.level(1));"
                              "Image<vec4> kept = c.level(0); paint(left, &c, 0); ends(kept); ends(c);",
                              [11, 1, 1, 0, 1, 1, 1, 0, 1]),
}.items():
    PROGRAMS["part: " + name] = SHAPES + PAINT + """
Mesh<Corner> right = { {vec2(0,-1)}, {vec2(1,-1)}, {vec2(0,1)}, {vec2(1,-1)}, {vec2(1,1)}, {vec2(0,1)} };
gpu void two(Image<vec4> c) { parallel for (int i : range(2)) out[i] = c[0,i*(c.length(1)-1)].x; }
cpu void ends(Image<vec4> c) { two(c); show(2); }
""" + f"cpu void main() {{ {body} present(a); }}", expected

ANY = "Image<vec4> b(1,4); Images<vec4> m(2,1,4); Image<float> s(1,4); Depth w(1,4); struct Two { vec4 a; vec3 b; };"\
    "gpu vec4 first(Image<vec4> c) { return c[0,0]; }"
FAULTS = {
    "sizes": (draws(draw("left", "middle", "a,b", "emit(Two{vec4(1),vec4(1)})"), "draw();",
                    "struct Two { vec4 a; vec4 b; }; Image<vec4> b(4,1);"), "E0202"),
    "depth size": (draws(draw("left", "middle", "a,d", "emit(vec3(1))"), "draw();", "Depth d(1,5);"), "E0202"),
    "parameter without &": (draws("", "paint(a);", """
gpu void paint(Image<vec4> c) { parallel for (auto f : rasterize(left, middle, target(c))) f.emit(vec3(1)); }
""").replace("gpu void draw() {  }\n", ""), "E0103"),
    "loop writes an image made from a color": (draws("parallel for (int i : range(2)) c[i,i] = vec4(1);", "draw();",
                                                     "Image<vec4> c(vec4(0));"), "E0102"),
    "part without samples": (SHAPES + "cpu void main() { Image<vec4> c(vec4(0)); Image<vec4> d(1080,1440);"
                             "d.level(0) = c; c.level(0) = d; }", "E0102"),
    "depth with samples": (SHAPES + "cpu void main() { Depth c(1); Depth d(1080,1440); d.level(0) = c; }", "E0102"),
    "smooth image of fixed size": (draws(draw("left", "middle", "smooth(c)", "emit(vec3(1))"), "draw();",
                                         "Image<vec4> c(vec4(0));"), "E0102"),
}
FAULTS["same layer twice"] = SHAPES + PAINT + ("cpu void main() { Images<vec4> m(2,1,4); int i = 1;"
                                               "both(&m[i], &m[1]); present(a); }"), "E0103"
SEARCH = """Array<int> few(4);
gpu float search(int i) { int k = i; while (few[k] < 5) ++k; return float(k); }
gpu vec4 moved(Corner v) { return vec4(v.p,0.5,search(1)); }
"""
FAULTS["endless search in a fragment"] = draws(draw("left", "middle", "a", "emit(vec3(search(int(f.pixel.x))))"),
                                               "draw();", SEARCH), "E0201"
FAULTS["endless search in a vertex"] = draws(draw("left", "moved", "a", "emit(vec3(1))"), "draw();", SEARCH), "E0201"
BRANCH = "parallel for (auto f : rasterize(screen, middle, target(a))) "
PATH = "Every path through a fragment ends in one emit"
REJECTED = {
    "path without output": (BRANCH + "if (f.pixel.x < 2.0) f.emit(vec4(1));", PATH),
    "output in a loop": (BRANCH + "for (int i=0; i<2; ++i) f.emit(vec4(i));", PATH),
    "two outputs on a path": (BRANCH + "{ if (f.pixel.x < 2.0) f.emit(vec4(1)); f.emit(vec4(2)); }", PATH),
    "statement after the output": (BRANCH + "{ f.emit(vec4(1)); float k = 2.0; }", PATH),
    "only discard": (BRANCH + "discard;", PATH),
    "only discard without a color": (BRANCH.replace("(a)", "(z)") + "discard;", PATH),
    "blend into depth": (draw("left", "middle", "z", "over()"), "over requires images of vec4"),
    "mixed outputs": (BRANCH + "if (f.pixel.x < 2.0) f.emit(vec3(1)); else f.add(vec3(1));", "only one of emit"),
    "helper reads its target": (draw("left", "middle", "a", "emit(first(a))"), "reads its own target a.*without &"),
    "wrong field": (draw("left", "middle", "a,b", "emit(Two{vec4(1),vec3(1)})"),
                    "emit expects .vec4, vec4., got .vec4, vec3."),
    "one value for two": (draw("left", "middle", "a,b", "emit(vec4(1))"), "emit expects"),
    "color into float": (draw("left", "middle", "s", "emit(vec3(1))"), "emit expects .f32., got .vec3."),
    "over without alpha": (draw("left", "middle", "a", "over(vec3(1))"), "over expects .vec4., got .vec3."),
    "over float": (draw("left", "middle", "s", "over(1.0)"), "over requires images of vec4"),
    "value for depth": (draw("left", "middle", "z", "emit(vec3(1))"), "emit expects"),
    "two depths": (draw("left", "middle", "a,z,w", "emit(vec3(1))"), "at most one depth"),
    "depth first": (draw("left", "middle", "z,a", "emit(vec3(1))"), "at most one depth"),
    "nothing to write": (draw("left", "middle", "in z", "emit()"), "needs an image to write"),
    "in color": (draw("left", "middle", "in a,z", "emit(vec3(1))"), "which can be marked in"),
    "layers": (draw("left", "middle", "m", "emit(vec3(1))"), "Expected an image, got Images.vec4."),
    "twice": (draw("left", "middle", "a,a", "emit(vec3(1))"), "named twice"),
    "half smooth": (draw("left", "middle", "smooth(a),b", "emit(vec3(1))"), "all colors smooth or none"),
    "reads its target": (draw("left", "middle", "a", "emit(a[0,0].rgb)"), "reads its own target a.*without &"),
    "samples its target": (draw("left", "middle", "a", "emit(sample(a,f.p).rgb)"), "reads its own target a.*without &"),
    "reads its depth": (draw("left", "middle", "a,z", "emit(vec3(z[0,0]))"), "reads its own target z"),
}


class DrawsTest(GpuTest):
    @each(PROGRAMS)
    @patch.dict(os.environ, RESOLVES)
    def test_values(self, name, source, expected):
        for options in ({}, {"reference": True, "fuse": False}):
            with self.subTest(options=options):
                self.assertEqual(observe(source, "vulkan", options), (expected, None))

    def test_discard_protects_an_index(self):
        source = draws(draw("screen", "middle", "a", "emit(vec3(few[7]))").replace("f.emit", "{ discard; f.emit") + "}",
                       "clear(a, vec4(2)); draw(); reds(a); show(4);", "Array<float> few(4);")
        self.assertEqual(observe(source, "vulkan", {}), ([2, 2, 2, 2], None))

    @each(FAULTS)
    def test_faults(self, name, source, code):
        self.assertEqual(observe(source, "vulkan", {}), ([], code))

    def test_rejected(self):
        for name, (body, message) in REJECTED.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "E0101.*" + message):
                demo.parse(draws(body, "draw();", ANY))
        with self.assertRaisesRegex(ValueError, "E0101.*mipmaps expects an image"):
            demo.parse(draws(draw("left", "middle", "a", "emit(vec3(1))"), "z = mipmaps(z);"))

    def test_faces(self):
        """Drawing into a layer gives what drawing into an image and copying it gives, without the copy."""
        source = SHAPES + PAINT + """
gpu float side(int i, int k) { return i/2 == k ? 1.0-2.0*float(i%2) : 0.0; }
gpu void look(Images<vec4> m) {
    parallel for (int i : range(6)) out[i] = cube(m, vec3(side(i,0),side(i,1),side(i,2))).x;
}
cpu void main() { Images<vec4> m(6,8,8); Image<vec4> c(8,8);
    for (int i=0; i<6; ++i) { BODY } look(m); for (int i=0; i<6; ++i) print(int(out[i])); present(a); }"""
        for body, copies in (("paint(screen, &c, i+1); m[i] = c;", 6), ("paint(screen, &m[i], i+1);", 0)):
            with self.subTest(body):
                values, stats = self.run_program(source.replace("BODY", body))
                self.assertEqual((values, stats["copies"]), ([1, 2, 3, 4, 5, 6], copies))

    def test_copies(self):
        source = draws(draw("left", "middle", "a", "emit(vec3(1))"), "clear(a, vec4(2)); BODY reds(a); print(1);")
        for body, copies in (("draw(); draw();", 0),
                             ("draw(); Image<vec4> b = a; draw(); draw(); reds(b);", 1),
                             ("draw(); Image<vec4> b = a; clear(a, vec4(0)); draw(); reds(b);", 0),
                             # The copy of a cleared image is its color.
                             ("Image<vec4> b = a; draw(); reds(b);", 0)):
            with self.subTest(body):
                _, stats = self.run_program(source.replace("BODY", body))
                self.assertEqual((stats["copies"], stats["copy_bytes"]), (copies, copies*4*8))

    @patch.dict(os.environ, RESOLVES)
    def test_one_pass(self):
        three = "".join(draw("part", at, "smooth(a),z", f"add(vec3({i}))")
                        for i, at in ((1, "back"), (2, "front"), (4, "middle")))
        values, stats = self.run_program(draws(three, "draw(); reds(a); quarters(4);", QUARTERS))
        self.assertEqual(values, [12, 12, 3, 0])
        self.assertEqual((stats["draws"], stats["passes"]), (3, 1))

    def test_depth_is_shared(self):
        source = draws(draw("left", "middle", "a,z", "emit(vec3(1))"),
                       "for (int i=0; i<3; ++i) { draw(); test(&a, z); depths(z); quarters(1); }", QUARTERS + """
gpu void test(Image<vec4>& c, Depth d) {
    parallel for (auto f : rasterize(screen, front, target(c,in d))) f.add(vec3(d[0,0]));
}""")
        values, stats = self.run_program(source)
        self.assertEqual(values, [2, 2, 2])
        self.assertEqual((stats["copies"], stats["passes"]), (0, 6))

    def test_outside_frames(self):
        """Only the output of a frame needs a frame."""
        source = SHAPES + """
gpu void draw(Image<vec4>& c) { parallel for (auto f : rasterize(left, near, target(c,z))) f.add(vec3(1)); }
gpu vec4 near(Corner v) { return vec4(v.p,0.25,1); }
cpu void main() {
    int n = 0;
    draw(&a);
    while (nextFrame()) { clear(z, 1); draw(&a); clear(z, 1); draw(&a); present(a); n += 1; }
    clear(z, 1); draw(&a); reds(a); show(4);
    print(n);
}
"""
        for frames in (1, 3, 12):
            with self.subTest(frames=frames):
                _, values, _ = self.execute(source, frames=frames, headless=True)
                self.assertEqual(values, [2*frames + 2]*2 + [0, 0, frames])
        implicit = SHAPES + "gpu void draw() {" + draw("left", "middle", "picture,depth", "emit(vec3(1))") + "}"
        for body, message in (("draw(); while (nextFrame()) draw();", "undeclared image picture inside nextFrame"),
                              ("draw(); while (nextFrame()) {}", "undeclared image picture inside nextFrame"),
                              ("present(a); while (nextFrame()) draw();", r"one present per active frame\n  .*:\d+:\d+ ")):
            with self.subTest(body), self.assertRaises(subprocess.CalledProcessError) as error:
                self.run_program(implicit + "cpu void main() { " + body + " }", headless=True)
            self.assertRegex(error.exception.stdout, message)

    def test_parameter_named_like_an_undeclared_target(self):
        source = SHAPES + ("gpu void draw() {" + draw("left", "middle", "color,depth", "emit(vec3(1))") + "}"
                           "gpu void paint(Image<vec4>& color) {" + draw("left", "middle", "color", "add(vec3(5))") + "}"
                           "cpu void main() { while (nextFrame()) { draw(); paint(&a); } paint(&a); reds(a); show(4); }")
        image, values, _ = self.execute(source, frames=2, headless=True)
        self.assertEqual((len(image), values), (4*1440*1080, [15, 15, 0, 0]))

    def test_present_and_sample(self):
        source = SHAPES + """
Image<vec4,srgb8> shown(2,3);
gpu void draw() {
    parallel for (auto f : rasterize(left, middle, target(z))) f.emit();
    parallel for (auto f : rasterize(screen, middle, target(smooth(shown))))
        f.emit(vec3(sample(z, vec2(0.2,0.5)), sample(z, vec2(0.9,0.5)), 0));
}
cpu void main() { while (nextFrame()) { draw(); present(shown); } }
"""
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            image = demo.render(source, Path(tmp), self.device, frames=3, headless=True)
            width, height = struct.unpack_from("<II", (Path(tmp) / "frame.rgba").read_bytes())
        self.assertIsNone(re.search("VUID-|SYNC-HAZARD", log.getvalue()))
        self.assertEqual((height, width), (2, 3))
        self.assertPixel(image, [188, 255, 0, 255]*6)
