"""Regression tests for composition, attachment contents and actual storage identity."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import demo
from .gpu import GpuTest
from .programs import parse


SCREEN = """
struct V { vec2 p; };
Mesh<V> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
gpu vec4 project(V v) { return vec4(v.p, 0.5, 1); }
gpu void paint(Mesh<V> m, Image<vec4>& dst, Depth& z, vec3 ink) {
    parallel for (auto f : rasterize(m, project, target(dst,z))) { f.emit(ink); }
}
gpu vec3 pixel(Image<vec4> src) { return sample(src, vec2(0.5)).rgb; }
gpu void copy(Image<vec4> src, Image<vec4>& dst, Depth& z) {
    parallel for (auto f : rasterize(screen, project, target(dst,z))) { f.emit(pixel(src)); }
}
"""
RED = bytes([255, 0, 0, 255])
GREEN = bytes([0, 255, 0, 255])


def main(body):
    return SCREEN + "cpu void main() { while (nextFrame()) {" + body + "} }"


ARRAYS = """
gpu void add(Array<int> x, Array<int>& y) {
    parallel for (int i : range(x.length())) { y[i] = x[i] + 1; }
}
cpu Array<int> build(int value) {
    Array<int> a(3);
    a[1] = value;
    add(a, &a);
    return a;
}
cpu void main() {
    Array<int> first = build(40);
    Array<int> second = build(99);
    for (int i = 0; i < 24; ++i) {
        Array<int> tmp = build(i);
        add(tmp, &tmp);
    }
    add(first, &first);
    print(first[1]);
    print(second[1]);
    print(first[0]);
}
"""


class FlowTest(unittest.TestCase):
    def test_versions_preserve_input_value_and_partial_writes(self):
        src = """
Array<int> a(2);
cpu void update(Array<int>& x, Array<int> y) {
    x[0] = 7;
    print(y[0]);
}
gpu void change(Array<int>& t) { parallel for (int i : range(t.length())) { t[i] += 1; } }
cpu void main() { update(&a,a); change(&a); print(a[1]); }
"""
        dump = parse(src).dump()
        for edge in ("value a#0 -> y#1", "a#0 -> a#1", "print y#1", "a#1 -> a#2", "print a#2"):
            self.assertIn(edge, dump)

    def test_draw_reads_previous_definitions_and_clear_breaks_only_depth(self):
        src = main("""
            Image<vec4> pic(size, vec4(0)); Depth test(size, 1);
            paint(screen,&pic,&test,vec3(1));
            clear(test, 1);
            paint(screen,&pic,&test,vec3(0));
            present(pic);
        """)
        program = parse(src)
        self.assertEqual(program.batches()[0].resources,
                         {"m.vertices": "read", "dst": "read_write", "z": "read_write"})
        dump = program.dump()
        self.assertIn("pic#2, test#3 -> pic#3, test#4", dump)
        self.assertIn("present pic#3", dump)

    def test_image_helper_requires_the_right_kind(self):
        src = SCREEN.split("gpu void paint")[0] + """
gpu vec3 readColor(Image<vec4> src) { return sample(src, vec2(0.5)).rgb; }
Image<vec4> pic(vec4(0));
Depth z(1);
Depth shadow(shadowSize, 1);
parallel for (auto f : rasterize(screen, project, depthOnly(shadow))) { f.emit(); }
parallel for (auto f : rasterize(screen, project, target(pic,z))) { f.emit(readColor(shadow)); }
"""
        with self.assertRaisesRegex(ValueError, r"No readColor takes \(Depth\)"):
            parse(src)

    def test_types_and_initialization(self):
        for bad, pattern in [
            ("Image<vec3> a(vec3(0));", "vec4"),
            ("Image<vec4> a;", "initial"),
            ("Depth z(1); present(z);", "Image"),
            ("Depth z(1); clear(z,vec4(1));", "f32"),
            ("Image<vec4> a(vec4(1)); clear(a,1);", "vec4"),
            ("Array<int> a(-1);", "length"),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, pattern):
                parse(main(bad))


class LifetimeGpuTest(GpuTest):
    def frame(self, source, frames=1, fuse=True):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            pixels = demo.render(source, Path(tmp), self.device, frames=frames, headless=True, fuse=fuse)
            return pixels, log.getvalue()

    def test_local_return_alias_and_reuse(self):
        for fuse in (True, False):
            self.assertEqual(self.compute(ARRAYS, fuse=fuse), ["42", "100", "2"])

    def test_static_loop_uses_declared_image_initializers(self):
        src = SCREEN.split("gpu void paint")[0] + """
Image<vec4> bg(vec4(0,1,0,1));
Depth z(0);
parallel for (auto f : rasterize(screen,project,target(bg,z))) { f.emit(vec3(1,0,0)); }
"""
        self.assertEqual(self.frame(src)[0][:4], GREEN)

    def test_loops_show_the_last_image_and_pile_up(self):
        def add(target, ink):
            return f"parallel for (auto f : rasterize(screen,project,target({target}))) {{ f.add({ink}); }}\n"

        src = SCREEN.split("gpu void paint")[0] + """
Image<vec4> first(vec4(0,0,1,1));
Image<vec4> last(vec4(0,0,0,1));
"""
        red, green = "vec3(1,0,0)", "vec3(0,1,0)"
        loops = add("last", red) + add("first", red) + add("last", green)
        for source, expected in [(src + loops, [255,255,0,255]), (src + loops + add("first", green), [255]*4)]:
            for fuse in (True, False):
                self.assertEqual(self.frame(source, fuse=fuse)[0][:4], bytes(expected))

    def test_every_frame_starts_from_the_cleared_values(self):
        src = SCREEN + """
Image<vec4> pic(vec4(0,0,1,1));
Depth z(1);
gpu void brighten() {
    parallel for (auto f : rasterize(screen,project,target(pic,z))) { f.add(vec3(0.25,0,0)); }
}
cpu void main() { while (nextFrame()) { RESET brighten(); present(pic); } }
"""
        both = "clear(pic, vec4(0,0,1,1)); clear(z, 1);"
        for reset, frames, expected in [("", 1, 137), (both, 1, 137), (both, 5, 137), ("", 5, 137),
                                        ("clear(z, 1);", 5, 255)]:
            with self.subTest(reset=reset, frames=frames):
                self.assertPixel(self.frame(src.replace("RESET", reset), frames=frames)[0][:4], [expected,0,255,255])

    def test_present_initial_value_without_draw(self):
        src = "cpu void main() { Image<vec4> p(vec4(1,0,0,1)); present(p); }"
        pixels, _ = self.frame(src)
        self.assertEqual(pixels, RED * (1440 * 1080))

    def test_global_targets_and_shadow_can_be_sampled_before_any_draw(self):
        src = SCREEN + """
Image<vec4> picture(vec4(0));
Depth z(1);
Depth shadow(shadowSize, 1);
gpu void fill(Depth& mask) {
    parallel for (auto f : rasterize(screen,project,depthOnly(mask))) { f.emit(); }
}
gpu void inspect(Depth mask) {
    parallel for (auto f : rasterize(screen,project,target(picture,z))) {
        float depth = sample(mask, vec2(0.5));
        f.emit(depth < 0.75 ? vec3(0,1,0) : vec3(1,0,0));
    }
}
cpu void main() {
    inspect(shadow);
    present(picture);
}
"""
        self.assertEqual(self.frame(src)[0][:4], RED)
        self.assertEqual(self.frame(src.replace("inspect(shadow);", "fill(&shadow); inspect(shadow);"))[0][:4], GREEN)

    def test_present_observes_call_site_and_sampling_can_be_first_use(self):
        src = main("""
            Image<vec4> a(vec4(1,0,0,1)); Image<vec4> b(vec4(0)); Depth z(1);
            copy(a, &b, &z);
            present(b);
            clear(b, vec4(0,1,0,1));
            clear(z, 1);
            paint(screen, &b, &z, vec3(0,1,0));
        """)
        self.assertEqual(self.frame(src)[0][:4], RED)

    def test_colour_and_depth_can_be_reset_separately(self):
        src = main("""
            Image<vec4> a(vec4(0)); Depth z(1);
            paint(screen,&a,&z,vec3(1,0,0));
            RESET
            paint(screen,&a,&z,vec3(0,1,0));
            present(a);
        """)
        for reset, expected in [("", RED), ("clear(z,1);", GREEN),
                                ("clear(a,vec4(0,0,1,1));", bytes([0,0,255,255]))]:
            self.assertEqual(self.frame(src.replace("RESET", reset))[0][:4], expected)

    def test_same_shader_rebinds_actual_samples_and_survives_return(self):
        src = SCREEN + """
cpu Image<vec4> saved(Image<vec4> input) {
    Image<vec4> result(vec4(0)); Depth z(1);
    copy(input,&result,&z);
    return result;
}
cpu void main() {
    Image<vec4> red(vec4(1,0,0,1));
    Image<vec4> green(vec4(0,1,0,1));
    while (nextFrame()) {
        for (int i = 0; i < 8; ++i) { Image<vec4> t = saved(red); }
        Image<vec4> pic = saved(green);
        present(pic);
    }
}
"""
        pixels, log = self.frame(src, frames=3)
        self.assertEqual(pixels[:4], GREEN)
        self.assertIn("targets=4 ", log)

    def test_source_and_target_can_be_one_image(self):
        src = main("Image<vec4> a(vec4(0)); Depth z(1); paint(screen,&a,&z,vec3(1,0,0)); clear(z,1);"
                   "copy(a,&a,&z); present(a);")
        self.assertEqual(self.frame(src)[0][:4], RED)

    def test_sail_survives_interleaved_targets_and_unmerged_passes(self):
        source = (demo.EXAMPLES / "sail.vg").read_text(encoding="utf-8")
        reference, _ = self.frame(source)
        source = source.replace("Image<vec4> picture(vec4(0));\nDepth z(1);\n", "")
        source = source.replace("parallel for (auto v : boat.vertices)", """
gpu void objects(Image<vec4>& picture, Depth& z) {
parallel for (auto v : boat.vertices)""")
        source = source.replace("parallel for (auto f : rasterize(sky", """
}
gpu void other(Image<vec4>& picture, Depth& z) {
    parallel for (auto f : rasterize(sky,project,target(picture,z))) { f.emit(vec3(0,1,0)); }
}
gpu void background(Image<vec4>& picture, Depth& z) {
parallel for (auto f : rasterize(sky""") + """
}
cpu void main() {
    Image<vec4> a(vec4(0)); Depth z(1);
    Image<vec4> b(vec4(0)); Depth zb(1);
    objects(&a,&z);
    other(&b,&zb);
    background(&a,&z);
    present(a);
}
"""
        for fuse in (True, False):
            actual, log = self.frame(source, fuse=fuse)
            self.assertTrue(actual == reference, "interleaved sail differs from one-pass reference")
            self.assertIn("passes=3" if fuse else "passes=5", log)

    def test_typed_split_preserves_day_and_restarts_depth(self):
        src = (demo.EXAMPLES / "split.vg").read_text(encoding="utf-8")
        reference, _ = self.frame(src)
        fresh = src.replace("clear(z, 1);", "Depth fresh(1);").replace(
            "evening(day, &split, &z);", "evening(day, &split, &fresh);")
        self.assertTrue(reference == self.frame(fresh)[0])
        self.assertTrue(reference != self.frame(src.replace("clear(z, 1);", ""))[0])

    def test_local_handle_needs_no_kernel_or_unused_mesh(self):
        src = """
struct V { vec2 p; };
Mesh<V> unused = load("unreferenced.bin");
Array<int> n(1);
gpu void use() { parallel for (int i : range(1)) n[i] = 1; }
cpu Array<int> make(int n) {
    Array<int> data(n);
    data[0] = n;
    return data;
}
cpu void main() {
    use();
    Array<int> a = make(17);
    Array<int> b = a;
    b[0] += 1;
    print(a[0]);
}
"""
        self.assertEqual(self.compute(src, dispatches=1), ["17"])

    def test_dynamic_alias_length_and_bounds(self):
        source = """
Array<int> data(8);
Array<int> selected;
gpu bool keep(int i) { return i > 0; }
gpu void prepare() { selected = filter(data, keep); }
cpu Array<int> get() { prepare(); return selected; }
cpu void inspect(Array<int> x) { print(x.length()); print(x[0]); }
cpu void main() {
    data[3] = 42;
    Array<int> result = get();
    inspect(result);
}
"""
        self.assertEqual(self.compute(source), ["1", "42"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(source.replace("print(x[0])", "print(x[1])"))
        self.assertIn("index out of bounds", error.exception.stdout)

    def test_gpu_traversal_of_returned_array_uses_its_live_count(self):
        source = """
Array<int> data(69);
Array<int> chosen;
Array<int> seen(69);
gpu bool keep(int i) { return i > 0; }
gpu void prepare() { chosen = filter(data, keep); }
cpu Array<int> get() { prepare(); return chosen; }
gpu void visit(Array<int> items) {
    parallel for (int i : range(items.length())) {
        seen[i] += items.length();
    }
}
cpu void main() {
    data[1] = 12;
    data[3] = 34;
    Array<int> result = get();
    visit(result);
    data[1] = 0;
    data[3] = 0;
    prepare();
    visit(result);
    print(seen[1]);
    print(seen[2]);
}
"""
        self.assertEqual(self.compute(source, indirect=2, reads=2), ["4", "0"])

    def test_dynamic_reduction_cannot_read_the_capacity(self):
        src = """
Array<int> a(8);
Array<int> chosen;
int result = 0;
gpu bool keep(int x) { return x > 0; }
gpu void selectItems() { chosen = filter(a, keep); }
gpu void reduceItems(Array<int> data) { result = sum(data); }
cpu void main() {
    a[0] = 1; a[7] = 8;
    selectItems(); reduceItems(chosen); print(result);
    a[7] = 0;
    selectItems(); reduceItems(chosen); print(result);
    a[0] = 0;
    selectItems(); reduceItems(chosen); print(result);
}
"""
        self.assertEqual(self.compute(src, reads=3), ["9", "1", "0"])

    @patch.dict(os.environ, VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation")
    def test_array_of_a_recorded_loop_that_reads_only_its_length(self):
        source = """
Array<int> out(4);
gpu void count(Array<int> x) { parallel for (int i : range(4)) out[i] += x.length(); }
cpu void step(int n) { Array<int> x(n); count(x); }
cpu void main() { step(100); step(200); print(out[0]); }
"""
        for storage in ("mapped", "device", "auto"):
            with self.subTest(storage=storage):
                self.assertEqual(self.run_program(source, storage)[0], [300])

    def test_multiple_output_alias_is_rejected_before_dispatch(self):
        source = """
Array<int> data(8);
gpu void writeBoth(Array<int>& a, Array<int>& b) {
    parallel for (int i : range(a.length())) { a[i] = i; b[i] = 2; }
}
cpu void main() { writeBoth(&data, &data); }
"""
        with self.assertRaisesRegex(ValueError, "E0103.*overlapping writable"):
            parse(source)

    def test_persistent_image_across_frames(self):
        src = SCREEN + """
cpu void main() {
    Image<vec4> p(vec4(0)); Depth z(1);
    while (nextFrame()) {
        if (seconds() == 0) paint(screen,&p,&z,vec3(1,0,0));
        paint(screen,&p,&z,vec3(0,1,0));
        present(p);
    }
}
"""
        self.assertEqual(self.frame(src, frames=4)[0][:4], RED)

    def test_mesh_alias_and_rebinding(self):
        src = SCREEN + """
Mesh<V> other = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
gpu void move(Mesh<V>& part) {
    parallel for (auto v : part.vertices) { v.p.x += 5; }
}
cpu void main() {
    move(&screen);
    while(nextFrame()) {
        Image<vec4> p(vec4(0)); Depth z(1);
        paint(other,&p,&z,vec3(1,0,0));
        clear(z, 1);
        paint(screen,&p,&z,vec3(0,1,0));
        present(p);
    }
}
"""
        self.assertEqual(self.frame(src, frames=10)[0][:4], RED)
