"""The example scenes look like the hand-written Vulkan programs and need no extra passes, copies or read-backs."""
import os
from pathlib import Path
from unittest.mock import patch
import zlib

import demo
from .gpu import RESOLVES, GpuTest

# Written by tests/bench/scenes.py from the pictures of the hand-written programs.
REFERENCES = Path(__file__).with_name("scenes")
FRAMES = 5, 30
SCENES = {"room": 2, "flow": 3, "deferred": 4, "sparks": 4}  # Passes per frame.
# The largest difference of a block in levels of 256. The hand-written programs differ between two GPUs by 2, 1, 7
# and 5, and on llvmpipe by 10, 1, 8 and 34. The mistakes this test is for give at least 7, 9, 16 and 10.
LIMITS = {"room": 4, "flow": 4, "deferred": 10, "sparks": 7}
SOFTWARE_LIMITS = LIMITS | {"room": 13, "sparks": 40}


def blocks(rgba):
    """The mean color of each 16 x 16 pixels in a picture of 1280 x 720."""
    out = bytearray(b"\xff" * (80*45*4))
    for i in range(80*45):
        block = b"".join(rgba[at:at+64] for at in range(4*(1280*16*(i//80) + 16*(i % 80)), len(rgba), 4*1280)[:16])
        for c in range(3):
            out[4*i+c] = round(sum(block[c::4]) / 256)
    return bytes(out)


def reference(path):
    """The pixels of a file by demo.save_png, whose rows start with a zero."""
    data = path.read_bytes()
    raw = zlib.decompressobj().decompress(data[data.index(b"IDAT")+4:])
    return b"".join(raw[321*y+1:][:320] for y in range(45))


class SceneTest(GpuTest):
    def scene(self, name):
        path, counts = demo.EXAMPLES / name / "main.vg", []
        limit = (SOFTWARE_LIMITS if "llvmpipe" in self.device else LIMITS)[name]
        for frames in FRAMES:
            image, _, stats = self.execute(path.read_text(encoding="utf8"), "auto", source_path=path, frames=frames,
                                           headless=True)
            expected = reference(REFERENCES / f"{name}-{frames}.png")
            off, at = max((abs(a - b), i//4) for i, (a, b) in enumerate(zip(blocks(image), expected, strict=True)))
            self.assertLessEqual(off, limit, f"{name}, frame {frames}, block {at % 80},{at//80}")
            counts.append(stats)
        first, last = counts
        more = {key: last[key] - first[key] for key in ("passes", "image_copies", "copies", "downloads", "host_reads")}
        n = FRAMES[1] - FRAMES[0]
        self.assertEqual(more, {"passes": n*SCENES[name], "image_copies": n, "copies": 0, "downloads": 0,
                                "host_reads": 0})

    @patch.dict(os.environ, RESOLVES)
    def test_room(self):
        self.scene("room")

    def test_flow(self):
        self.scene("flow")

    def test_deferred(self):
        self.scene("deferred")

    def test_sparks(self):
        self.scene("sparks")


class PictureTest(GpuTest):
    """Pictures without a hand-written program are compared with the geometry."""
    def example(self, name, changes, frames=1):
        path = demo.EXAMPLES / name
        source = path.read_text(encoding="utf8")
        for old, new in changes.items():
            self.assertIn(old, source)
            source = source.replace(old, new)
        return self.execute(source, "auto", source_path=path, frames=frames, headless=True)

    def test_shadow_edges_widen_with_the_distance(self):
        # A line on the floor crosses the shadow of the post where a height of 1 or 2 throws it. The two edges hold
        # the points that see 10 to 90 percent of the lamp, 0.687 of its width as seen through a hole at that height.
        probe = """gpu int edge(float seen) { return seen > 0.1 && seen < 0.9 ? 1 : 0; }
gpu void cross(Depth shadow, float height, Array<int>& edges) {
    parallel for (int i : range(edges.length())) {
        float away = height/(9 - height);
        vec3 p = vec3(-1.5,0,-1) + away*vec3(3.5,0,-4) + (0.002*i - 1)*normalize(vec3(4,0,3.5));
        edges[i] = edge(visible(shadow, seenByLamp(vec4(p,1)), seenByLamp(vec4(0,1,0,0)), 1.7*i));
    }
}
gpu int count(Array<int> edges) { return sum(edges); }
cpu void main() {"""
        look = """        Array<int> edges(1000);
        for (int h = 1; h < 3; ++h) { cross(shadow, h, &edges); print(count(edges)); }
        present(picture);"""
        _, widths, _ = self.example("soft-shadows.vg", {"cpu void main() {": probe, "        present(picture);": look})
        for height, width in zip((1, 2), widths, strict=True):
            expected = 2*0.687*1.4*height/(9 - height)/0.002
            self.assertLess(abs(width/expected - 1), 0.2, (height, width, expected))

    def test_floor_mirrors_what_stands_on_it(self):
        # With a perfect mirror as floor and dull objects, a point and its mirror image below the floor look the same.
        look = """        for (int k = 1; k < 5; ++k) {
            vec3 p = worldOf(Solid{ vec3(0,0.25,0.5), vec3(0) }, things[k]);
            vec3 a = onScreen(p);
            vec3 b = onScreen(p*vec3(1,-1,1));
            print(int(a.x)); print(int(a.y)); print(int(b.x)); print(int(b.y));
        }
        present(picture);"""
        image, at, _ = self.example("reflections.vg", {
            "float fresnel = straight + (1 - straight)*pow(clamp(1 + dot(ray, n), 0, 1), 5);":
            "float fresnel = straight > 0.1 ? 1 : 0.0;", "        present(picture);": look})
        colors = [image[4*(1280*y + x):][:3] for x, y in zip(at[::2], at[1::2], strict=True)]
        self.assertEqual(len(colors), 8)
        for there, mirrored in zip(colors[::2], colors[1::2]):
            self.assertPixel(mirrored, there)
        self.assertEqual(len(set(colors[::2])), 4)

    def test_layers_give_the_traced_picture(self):
        # A ray through each fourth pixel finds its stone, a second one the sun. Only edges of shadows can differ.
        probe = """gpu vec2 through(vec3 p, vec3 way, Block b) {  // where the ray enters the stone and leaves it
    vec3 s = (b.center - 0.5*b.size - p)/way;
    vec3 t = (b.center + 0.5*b.size - p)/way;
    vec3 near = min(s,t); vec3 far = max(s,t);
    return vec2(max(near.x, max(near.y, near.z)), min(far.x, min(far.y, far.z)));
}
gpu void judge(Image<vec4> picture, Array<Block> stones, Array<int>& off) {
    parallel for (int j, int i : range(height/4,width/4)) {
        vec4 q = back*vec4(vec2(8*i + 1, 8*j + 1)/vec2(width,height) - 1.0, 1, 1);
        vec3 way = q.xyz/q.w - eye;
        float end = 1; int hit = -1;
        for (int k = 0; k < stones.length(); ++k) {
            vec2 t = through(eye, way, stones[k]);
            if (t.x < t.y && t.x > 0 && t.x < end) { end = t.x; hit = k; }
        }
        vec3 p = eye + end*way;
        vec3 look = vec3(0.22,0.32,0.50);
        if (hit >= 0) {
            vec3 d = (p - stones[hit].center)/stones[hit].size;
            vec3 a = abs(d);
            vec3 n = a.x > max(a.y,a.z) ? vec3(sign(d.x),0,0) : a.y > a.z ? vec3(0,sign(d.y),0) : vec3(0,0,sign(d.z));
            float sun = max(dot(n, toSun), 0);
            for (int k = 0; k < stones.length(); ++k) {
                vec2 t = through(p + 0.01*n, toSun, stones[k]);
                if (max(t.x, 0) < t.y) sun = 0;
            }
            look = stones[hit].color*(vec3(2.6,1.8,1.0)*sun + vec3(0.16,0.22,0.34)*(0.7 + 0.3*n.y));
        }
        float thick = 0;
        for (int k = 0; k < 256; ++k) thick += density(mix(eye, p, (k + 0.5)/256)/field + vec3(0.5,0,0.5))/256;
        look = tone(mix(vec3(0.52,0.47,0.44), look, exp(-thick*distance(eye, p))));
        vec3 d = abs(look - picture[4*j,4*i].rgb);
        off[j*(width/4) + i] = max(d.x, max(d.y, d.z)) > 0.03 ? 1 : 0;
    }
}
gpu int count(Array<int> a) { return sum(a); }
cpu void main() {"""
        look = """        Array<int> off((height/4)*(width/4)); judge(picture, stones, &off); print(count(off));
        present(picture);"""
        _, (off,), _ = self.example("gbuffer.vg", {"cpu void main() {": probe, "        present(picture);": look})
        self.assertLess(off, 0.025*180*320)

    @patch.dict(os.environ, RESOLVES)
    def test_only_the_named_passes(self):
        for name, passes in ("soft-shadows.vg", 2), ("reflections.vg", 2), ("gbuffer.vg", 4):
            with self.subTest(name):
                first, last = (self.example(name, {}, frames)[2] for frames in (2, 12))
                more = {key: last[key] - first[key] for key in ("passes", "copies", "downloads", "host_reads",
                                                                "image_allocations")}
                self.assertEqual(more, {"passes": 10*passes, "copies": 0, "downloads": 0, "host_reads": 0,
                                        "image_allocations": 0})
