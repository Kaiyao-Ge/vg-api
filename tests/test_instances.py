"""An ordinary filter result drives rendering without a CPU count or an image copy."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import demo
from .gpu import GpuTest


SCENE = """
struct Corner { vec2 p; };
struct Tile { vec2 p; vec3 rgb; };
Mesh<Corner> triangle = { {vec2(-1,-1)}, {vec2(1,-1)}, {vec2(0,1)} };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Array<int> ids(3);
Array<int> chosen;
Array<Tile> tiles;
float limit = 2;
gpu bool visible(int id) { return float(id) < limit; }
gpu Tile place(int id) {
    return Tile{vec2(0.6 * float(id-1),0), vec3(1,0,0)};
}
gpu void prepare() {
    chosen = filter(ids, visible);
    tiles = map(chosen, place);
}
gpu vec4 position(Corner v, Tile t) { return vec4(t.p + v.p * 0.22, 0.5, 1); }
gpu vec3 ink(Corner v, Tile t) { return t.rgb; }
gpu void draw(Mesh<Corner> mesh, Array<Tile> items, Image<vec4> picture, Depth z) {
    parallel for (auto rgb : instances(mesh, items, position, ink, target(picture,z))) {
        rgb.emit(rgb);
    }
}
gpu vec4 project(Corner v) { return vec4(v.p,0.5,1); }
gpu void post(Image<vec4> src, Image<vec4> dst, Depth z) {
    parallel for (auto f : rasterize(screen, project, target(dst,z))) {
        f.emit(texelFetch(src, ivec2(gl_FragCoord.xy), 0).gbr);
    }
}
cpu void main() {
    ids[0] = 2; ids[1] = 0; ids[2] = 1;
    while (nextFrame()) {
        prepare();
        Image<vec4> scene(vec4(0,1,0,1)); Depth z(1);
        draw(triangle, tiles, scene, z);
        Image<vec4> result(vec4(0)); clear(z,1);
        post(scene, result, z);
        present(result);
    }
}
"""


class InstanceTest(unittest.TestCase):
    def test_usage_includes_instances_and_their_length(self):
        ir = demo.parse(SCENE)
        self.assertEqual(ir.effects(ir.functions["draw"].body[0])["items"], "read")
        self.assertNotIn("chosen", ir.arrays)
        self.assertRegex(ir.dump(), r"coverage .*tiles#1.*tiles.length#1")
        self.assertNotIn("vg.read(", demo.codegen.lower(ir)[-1])

    def test_formal_can_have_the_same_name_as_a_dynamic_global(self):
        src = SCENE.replace("items", "tiles")
        ir = demo.parse(src)
        self.assertIn("tiles", ir.effects(ir.functions["draw"].body[0]))

    def test_instance_is_a_vertex_input(self):
        bad = SCENE.replace("rgb.emit(rgb)", "rgb.emit(instance(items).rgb)")
        with self.assertRaisesRegex(ValueError, "vertex"):
            demo.parse(bad)
        bad = SCENE.replace("instances(mesh, items", "instances(mesh, limit")
        with self.assertRaisesRegex(ValueError, "Array"):
            demo.parse(bad)


class InstanceGpuTest(GpuTest):
    def frame(self, source, limit, fuse=True, frames=1, indirect=True):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            pixels = demo.render(source, Path(tmp), "RTX", {"limit": limit},
                                 headless=True, frames=frames, fuse=fuse)
            self.assertIn("host_reads=0", log.getvalue())
            self.assertIn(f"indirect_draws={frames if indirect else 0}", log.getvalue())
            return pixels

    def test_lanterns_real_frame_matches_without_fusion(self):
        path = demo.EXAMPLES / "lanterns.vg"
        src = path.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            def render(fuse, frames=1):
                with redirect_stdout(io.StringIO()) as log:
                    pixels = demo.render(src, Path(tmp), "RTX", source_path=path,
                                         headless=True, frames=frames, fuse=fuse)
                    self.assertIn("host_reads=0", log.getvalue())
                    self.assertIn(f"indirect_draws={frames}", log.getvalue())
                    return pixels
            first = render(True)
            self.assertTrue(first == render(False))
            self.assertTrue(first != render(True, 4))

    def test_gpu_count_and_postprocess(self):
        bg, fg = bytes([255,0,0,255]), bytes([0,0,255,255])
        for n in (0, 1, 3):
            frame = self.frame(SCENE, n)
            for i, x in enumerate((288, 720, 1152)):
                offset = (1440 * 540 + x) * 4
                self.assertEqual(frame[offset:offset+4], fg if i < n else bg)
            if not n:
                self.assertTrue(frame == bg * (1440 * 1080))
            self.assertTrue(frame == self.frame(SCENE, n, fuse=False))

    def test_split_add_observer_and_repeat(self):
        reference = self.frame(SCENE, 2)
        extra = SCENE.replace("        present(result);", """
        Image<vec4> another(vec4(0));
        clear(z,1);
        post(scene, another, z);
        present(result);""")
        self.assertTrue(reference == self.frame(extra, 2))
        split = SCENE.replace("    tiles = map", "} gpu void transform() { tiles = map").replace(
            "prepare();", "prepare(); transform();")
        self.assertTrue(reference == self.frame(split, 2, frames=10))
        count_down = SCENE.replace("        prepare();", "        limit -= 1; prepare();")
        self.assertTrue(self.frame(SCENE, 0) == self.frame(count_down, 3, frames=3))

    def test_fixed_and_dynamic_bind_to_the_same_draw(self):
        fixed = SCENE.replace("Array<Tile> tiles;", "Array<Tile> tiles(3);").replace(
            "    chosen = filter(ids, visible);", "").replace("Array<int> chosen;", "").replace(
            "map(chosen,", "map(ids,")
        self.assertTrue(self.frame(fixed, 0, indirect=False) == self.frame(SCENE, 3))
