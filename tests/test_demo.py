"""Run with the same Python as demo.py. The integration test requires Vulkan."""
from contextlib import redirect_stdout
import io
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import demo
from compiler.collectives import GROUP_SIZE
from compiler.ir import COLOR, DEPTH
from compiler.spirv import BINDING, LOCATION, READONLY, WRITEONLY
from .gpu import GpuTest
from .shaders import calls, host_calls, instructions, marked, names, operand, steps


SCENE = """struct Vertex { vec3 position; vec3 normal; vec3 albedo; };
Mesh<Vertex> scene = load("courtyard.bin");
Image<vec4> pic(vec4(0)); Image<vec4> result(vec4(0)); Depth z(1); Depth z2(1); Depth zmap(shadowSize, 1);
"""
EYE = SCENE + """vec3 eyePosition = vec3(8, 10, 14);
gpu vec4 eye(Vertex v) {
    mat4 view = ortho(eyePosition, vec3(0.32, 1.42, 0), vec2(8.4, 6.3), 0.1, 55.0);
    return view * vec4(v.position, 1.0);
}
"""
BLACK = "parallel for (auto v : scene.vertices) { v.albedo = vec3(0.0); }\n"
RED = "parallel for (auto v : scene.vertices) { v.albedo.r = 1.0; }\n"
DRAW = "parallel for (auto f : rasterize(scene, eye, target(pic,z))) { f.emit(f.albedo); }\n"
COPY = """parallel for (auto f : rasterize(scene, eye, target(result,z2))) {
    f.emit(sample(pic, f.pixel / vec2(1440, 1080)).rgb);
}
"""


class TypedTest(unittest.TestCase):
    arrays = (demo.EXAMPLES / "arrays.vg").read_text(encoding="utf-8")
    chain = (demo.EXAMPLES / "chain.vg").read_text(encoding="utf-8")

    def test_typed_ir(self):
        self.assertTrue(hasattr(demo, "parse"), "no typed frontend")
        program = demo.parse(self.chain, fuse=False)
        scale, add = (program.functions[name].body[0] for name in ("scale", "add"))
        self.assertEqual(scale.effects(), {"src": "read", "dst": "write"})
        self.assertEqual(add.effects(), {"values": "read_write"})
        self.assertEqual(program.functions["main"].body[0].effects(), {"a": "write"})
        # The CPU call takes an f32, including for the integer literal in scale(a,&b,2).
        call = program.functions["main"].body[1]
        self.assertEqual(str(call.args[2].type), "f32")
        self.assertEqual(str(scale.body[0].args[-1].type), "f32")
        self.assertEqual(demo.parse(self.arrays).functions["compute"].body[0].effects(),
                         {"a": "read", "b": "write"})

    def test_type_errors(self):
        explicit = self.arrays.replace("b = map(a, twice);",
                                       "parallel for (int i : range(1024)) { b[i] = a[i] * 2; }")
        for source, error in [
            (self.arrays.replace("a[0] = 42", "a[0.5] = 42"), "index"),
            (explicit.replace("a[i] * 2", "a[i] * missing"), "missing"),
            (explicit.replace("b[i] =", "b[2.5] ="), "index"),
            (self.chain.replace("Array<float> b", "Array<int> b"), "Array"),
            (self.chain.replace("scale(a, &b, 2)", "scale(a, &b)"), "No scale takes"),
            (explicit.replace("range(1024)", "range(1.5)"), "range"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                demo.lower(source)

    def test_binding_from_effects(self):
        code = self.chain.replace("float factor", "float factor, Array<float> unused")
        code = code.replace("scale(a, &b, 2)", "scale(a, &b, 2, a)")
        code = code.replace("scale(b, &a, 0.5)", "scale(b, &a, 0.5, b)")
        plan, shaders, *_ = demo.lower(code)
        self.assertIn("arrays 2", plan)
        self.assertEqual(marked(shaders["0.comp"], BINDING), ["v_src", "v_dst"])
        self.assertEqual(marked(shaders["0.comp"], READONLY), ["v_src"])
        self.assertEqual(marked(shaders["0.comp"], WRITEONLY), ["v_dst"])

    def test_ir_calls(self):
        # The same formal parameters denote different allocations at each call site.
        program = demo.parse(self.chain)
        calls = program.functions["main"].body
        self.assertEqual(program.effects(calls[1]), {"a": "read", "b": "write"})
        self.assertEqual(program.effects(calls[-2]), {"b": "read", "a": "write"})
        alias = demo.parse(self.chain.replace("scale(a, &b, 2)", "scale(a, &a, 2)"))
        self.assertEqual(alias.effects(alias.functions["main"].body[1]), {"a": "read_write"})


class MapTest(unittest.TestCase):
    source = """
Array<float> a(65);
Array<float> b(65);
gpu float times(float x, float k) { return x * k; }
gpu float plus(float x, float k) { return x + k; }
gpu void scale(Array<float> src, Array<float>& dst, float k) { dst = map(src, times, k); }
gpu void add(Array<float>& dst, float k) { dst = map(dst, plus, k); }
cpu void main() {
    a[64] = 64;
    scale(a,&b,2);
    add(&b,1);
    print(b[64]);
}
"""

    def test_fuse_calls(self):
        program = demo.parse(self.source)
        batch, = program.batches()
        self.assertEqual(program.effects(batch.loops[0]), {"a": "read", "b": "write"})
        plan, shaders, *_ = demo.codegen.lower(program)
        self.assertEqual(len(shaders), 1)
        self.assertIn("arrays 2", plan)
        self.assertEqual(steps(shaders["0.comp"]), ["FMul", "FAdd"])
        used = operand(shaders["0.comp"], "AccessChain", 2)
        self.assertEqual((used.count("v_a"), used.count("v_b")), (1, 1))
        self.assertEqual(len(demo.parse(self.source, fuse=False).batches()), 2)

    def test_boundaries(self):
        for change in [
            self.source.replace("add(&b,1);", "print(b[64]); add(&b,1);"),
            self.source.replace("add(&b,1);", "b[0] = 3; add(&b,1);"),
            self.source.replace("return x + k;", "return x + a[0];"),
            self.source.replace("add(&b,1);", "add(&a,1);"),
            self.source.replace("add(&b,1);", "add(&b,a[0]);"),
        ]:
            with self.subTest(change=change):
                self.assertEqual(len(demo.parse(change).batches()), 2)

    def test_nested(self):
        code = """
Array<int> data(8);
Array<vec3> colors(8);
gpu float halfValue(int x) { return float(x) * 0.5; }
gpu vec3 grey(float x) { return vec3(x); }
gpu void paint() { colors = map(map(data, halfValue), grey); }
cpu void main() { paint(); }
"""
        program = demo.parse(code)
        batch, = program.batches()
        self.assertEqual(program.effects(batch.loops[0]), {"data": "read", "colors": "write"})
        _, shaders, _, _, host = demo.codegen.lower(program)
        self.assertEqual(host.count('call i8* @"vg_alloc"'), 2)
        self.assertEqual(steps(shaders["0.comp"]), ["ConvertSToF", "FMul", "CompositeConstruct"])
        for change, error in [("Array<vec3> colors(7)", "length"), ("Array<float> colors(8)", "vec3")]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                demo.lower(code.replace("Array<vec3> colors(8)", change))

    def test_in_place_source_stays_live(self):
        # a is both the input and the output of the first call, even though passed once.
        code = self.source.replace("a[64] = 64;", "add(&a,1);").replace("add(&b,1);", "")
        self.assertIn("a", demo.parse(code).arrays)

    def test_long_chain(self):
        code = self.source.replace("cpu void", "Array<float> t(65); Array<float> u(65); cpu void")
        code = code.replace("scale(a,&b,2);", "scale(a,&t,2); scale(t,&u,2); scale(u,&b,2);")
        program = demo.parse(code)
        self.assertEqual(list(program.arrays), ["a", "b"])
        self.assertEqual(len(program.batches()), 1)
        with self.assertRaisesRegex(ValueError, "length"):
            demo.parse(code.replace("u(65)", "u(64)"))

    def test_array_is_not_geometry(self):
        code = SCENE + """
Array<Vertex> points(3);
gpu vec4 project(Vertex v) { return vec4(v.position, 1); }
gpu Vertex identity(Vertex v) { return v; }
parallel for (auto f : coverage(map(points, project), map(points, identity), target(pic,z))) {
    f.emit(f.albedo);
}
"""
        with self.assertRaisesRegex(ValueError, "mesh"):
            demo.parse(code)
        pair = code.replace("Array<Vertex> points", "Array<Vertex> other(3); Array<Vertex> points")
        pair = pair.replace("project(Vertex v)", "project(Vertex v, Vertex w)")
        with self.assertRaisesRegex(ValueError, "mesh"):
            demo.parse(pair.replace("map(points, project)", "map(points, other, project)"))


class LoopInferenceTest(unittest.TestCase):
    source = (demo.EXAMPLES / "loops.vg").read_text(encoding="utf-8")
    split = source.replace("    parallel for (int j", "}\ngpu void finish() {\n    parallel for (int j")
    split = split.replace("run();", "run(); finish();")
    inplace = source.replace("    parallel for (int j",
                             "    parallel for (int k : range(scratch.length())) { scratch[k] += 2; }\n"
                             "    parallel for (int j")

    def test_lift_and_fuse(self):
        program = demo.parse(self.source)
        loop, = program.functions["run"].body
        self.assertEqual(loop.name, "map")
        self.assertEqual(program.effects(loop), {"a": "read", "b": "write"})
        self.assertNotIn("scratch", program.arrays)
        plan, shaders, _, _, host = demo.codegen.lower(program)
        self.assertEqual(plan, ["arrays 2", "kernel run"])
        self.assertNotIn("scratch", " ".join(names(shaders["0.comp"])))
        self.assertNotIn("g.scratch", host)
        self.assertEqual(len(demo.parse(self.source, fuse=False).batches()), 2)

    def test_ordinary_loop_matches_explicit_map(self):
        explicit = TypedTest.arrays
        loop = explicit.replace("b = map(a, twice);",
                                "parallel for (int i : range(1024)) { b[i] = twice(a[i]); }")
        self.assertEqual(demo.parse(explicit).dump(), demo.parse(loop).dump())
        first, second = map(list, (demo.lower(explicit), demo.lower(loop)))
        for lowered in (first, second):  # Only the source positions differ.
            lowered[-1] = re.sub(r'\[\d+ x i8\]( c"<source>.*")?', "", lowered[-1])
            code = instructions(lowered[1]["0.comp"])
            lowered[1]["0.comp"] = [(op, args) for op, args in code if op != "Line"]
        self.assertEqual(first, second)
        self.assertNotIn("parallel map", demo.parse(loop, fuse=False).dump())

    def test_loop_dependencies(self):
        for before, after in [
            ("scratch[j]", "scratch[64 - j]"),
            ("scratch[j]", "scratch[0]"),
            ("scratch[i] =", "scratch[64 - i] ="),
            ("scratch[i] =", "if (i > 0) scratch[i] ="),
            ("scratch[i] =", "a[i] = 3; scratch[i] ="),
            ("range(a.length())", "range(64)"),
            ("range(scratch.length())", "range(64)"),
            ("return x * 2", "return x * b[0]"),
        ]:
            with self.subTest(after=after):
                program = demo.parse(self.source.replace(before, after))
                self.assertEqual(len(program.batches()), 2)
                self.assertIn("scratch", program.arrays)

    def test_live_output_still_fuses(self):
        observed = self.source.replace("print(b[64]);", "print(scratch[64]); print(b[64]);")
        program = demo.parse(observed)
        batch, = program.batches()
        self.assertEqual(program.effects(batch.loops[0]),
                         {"a": "read", "scratch": "write", "b": "write"})
        self.assertIn("scratch", program.arrays)

    def test_intermediates_after_fusion(self):
        for source in (self.split, self.inplace):
            with self.subTest(source=source):
                program = demo.parse(source)
                batch, = program.batches()
                self.assertEqual(program.effects(batch.loops[0]), {"a": "read", "b": "write"})
                self.assertNotIn("scratch", program.arrays)
        # A separate call still needs the original producer and its output.
        shared = demo.parse(self.split.replace("print(b[64]);", "print(b[64]); run();"))
        self.assertIn("scratch", shared.arrays)
        self.assertIn("run", shared.functions)

    def test_mixed_maps(self):
        src = self.source.replace("parallel for (int j : range(scratch.length())) {\n"
                                  "        b[j] = scratch[j] + 1;\n    }", "b = map(scratch, twice);")
        self.assertNotEqual(src, self.source)
        self.assertEqual(len(demo.parse(src).batches()), 1)
        same = self.source.replace("a[i];", "a[i] + a[i];")
        self.assertEqual(len(demo.parse(same).batches()), 1)

    def test_value_capture_and_two_reads(self):
        source = "float gain = 2;\n" + self.source.replace("x * 2", "x * gain")
        source = source.replace("scratch[j] + 1", "scratch[j] * scratch[j]")
        program = demo.parse(source)
        batch, = program.batches()
        self.assertEqual(program.effects(batch.loops[0]), {"a": "read", "b": "write", "gain": "read"})
        self.assertEqual(calls(demo.codegen.lower(program)[1]["0.comp"]).count("twice"), 1)


class StreamGraphTest(unittest.TestCase):
    graph = (demo.EXAMPLES / "graph.vg").read_text(encoding="utf-8")
    join = """
Array<float> a(65);
Array<float> b(65);
Array<float> x(65);
Array<float> y(65);
Array<float> result(65);
gpu float twice(float v) { return v * 2; }
gpu float add(float x, float y) { return x + y; }
gpu void run() {
    x = map(a, twice);
    parallel for (int i : range(b.length())) { y[i] = b[i] - 1; }
    result = map(x, y, add);
}
cpu void main() { a[64] = 3; b[64] = 4; run(); print(result[64]); }
"""
    calls = """
Array<int> a(65);
Array<int> b(65);
Array<int> t(65);
Array<int> result(65);
gpu void sum(Array<int> x, Array<int> y, Array<int>& z) {
    parallel for (int i : range(z.length())) { z[i] = x[i] + y[i]; }
}
cpu void main() {
    a[64] = 3;
    b[64] = 4;
    sum(a, b, &t);
    sum(t, a, &a);
    sum(a, t, &result);
    print(a[64]);
    print(result[64]);
}
"""

    def test_add(self):
        source = """
Array<float> a(65);
Array<float> b(65);
Array<float> c(65);
gpu void run() {
    parallel for (int i : range(a.length())) { c[i] = a[i] + b[i]; }
}
cpu void main() { run(); }
"""
        loop, = demo.parse(source).functions["run"].body
        self.assertEqual(loop.name, "map")
        self.assertEqual(loop.effects(), {"a": "read", "b": "read", "c": "write"})
        partial, = demo.parse(source.replace("b(65)", "b(66)")).functions["run"].body
        self.assertEqual(partial.name, "")

    def test_diamond(self):
        raw = demo.parse(self.graph, fuse=False)
        self.assertEqual(len(raw.batches()), 4)
        program = demo.parse(self.graph)
        loop, = program.functions["run"].body
        self.assertEqual(program.effects(loop), {"a": "read", "b": "read", "result": "write"})
        self.assertEqual(list(program.arrays), ["a", "b", "result"])
        # The shared a[i] + b[i] must be evaluated once.
        self.assertEqual([s.op for s in loop.body], ["let", "store"])
        self.assertEqual(loop.body[0].args[1].op, "+")
        self.assertEqual(demo.codegen.lower(program)[0], ["arrays 3", "kernel run"])

    def test_join_and_nested_map(self):
        program = demo.parse(self.join)
        self.assertEqual(len(program.batches()), 1)
        self.assertEqual(list(program.arrays), ["a", "b", "result"])
        nested = self.join.replace("result = map(x, y, add);", "result = map(map(x, twice), y, add);")
        self.assertEqual(steps(demo.lower(nested)[1]["0.comp"]), ["FMul", "FMul", "FAdd"])
        with self.assertRaisesRegex(ValueError, "length"):
            demo.parse(self.join.replace("y(65)", "y(66)"))

    def test_dependencies_and_observers(self):
        observed = self.graph.replace("print(result", "print(c[64]); print(result")
        program = demo.parse(observed)
        self.assertEqual(list(program.arrays), ["a", "b", "c", "result"])
        self.assertEqual(len(program.batches()), 1)
        for change in ("b[64 - i]", "b[0]", "b[i] + a[0]"):
            with self.subTest(change=change):
                blocked = demo.parse(self.graph.replace("a[i] + b[i]", "a[i] + " + change))
                self.assertEqual(len(blocked.batches()), 2)
                self.assertIn("c", blocked.arrays)
        with self.assertRaisesRegex(ValueError, "exceeds b"):
            demo.lower(self.graph.replace("b(65)", "b(64)"))
        # Two unrelated writes with the same extent do not form a dependency.
        disjoint = self.join.replace("    result = map(x, y, add);", "")
        self.assertEqual(len(demo.parse(disjoint).batches()), 2)

    def test_call_aliases(self):
        program = demo.parse(self.calls)
        batch, = program.batches()
        self.assertEqual(program.effects(batch.loops[0]),
                         {"a": "read_write", "b": "read", "result": "write"})
        self.assertNotIn("t", program.arrays)
        observed = self.calls.replace("sum(t, a, &a);", "print(t[64]); sum(t, a, &a);")
        self.assertIn("t", demo.parse(observed).arrays)
        self.assertEqual(len(demo.parse(observed).batches()), 2)


class GraphicsIRTest(GpuTest):
    live = (demo.EXAMPLES / "live.vg").read_text(encoding="utf-8")
    sail = (demo.EXAMPLES / "sail.vg").read_text(encoding="utf-8")

    def test_coverage_ir(self):
        program = demo.parse(self.live)
        depth, color = program.functions["render"].body
        self.assertEqual((depth.op, color.op), ("coverage", "coverage"))
        self.assertEqual(len(depth.args[2].args), 1)  # No interpolation for depth only.
        position, payload = color.args[2].args
        self.assertEqual((position.op, position.name), ("call", "fromEye"))
        self.assertEqual(position.args[0], payload)
        self.assertNotIn("rasterize", program.dump())
        self.assertIn("ortho", program.functions)
        self.assertIn("shadowTest", program.functions)
        shaders = demo.codegen.lower(program)[1]
        self.assertNotIn("0.frag", shaders)
        self.assertNotIn("vgSurface", names(shaders["0.vert"]))
        self.assertNotIn("shadowTest", names(shaders["1.vert"]))
        self.assertIn("shadowTest", calls(shaders["1.frag"]))

    def test_custom_coverage_gpu(self):
        source = """
struct V { vec2 p; float weight; };
Mesh<V> screen = { {vec2(-1,-1),0}, {vec2(3,-1),1}, {vec2(-1,3),0} };
Image<vec4> pic(vec4(0));
Depth z(1);
float gain = 1;
gpu vec4 project(V v) { return vec4(v.p, 0.5, 1); }
gpu float red(V v) { return v.weight * gain; }
gpu auto paint(auto m, auto dst) {
    return coverage(map(m.vertices, project), map(m.vertices, red), dst);
}
parallel for (auto f : paint(screen, target(pic,z))) { f.emit(vec3(f,0,0)); }
"""
        program = demo.parse(source)
        draw, = program.functions[""].body
        self.assertEqual(str(draw.args[0].type), "f32")
        self.assertEqual(program.effects(draw)["gain"], "read")
        plan, shaders, *_ = demo.codegen.lower(program)
        self.assertEqual(plan, ["color screen pic z"])
        self.assertEqual(marked(shaders["0.vert"], LOCATION), ["vgSurface"])
        self.assertIn(("vgSurface", "TypeFloat"), list(zip(operand(shaders["0.vert"], "Variable", 1),
                                                           operand(shaders["0.vert"], "Variable", 0))))
        self.assertIn("red", names(shaders["0.vert"]))
        self.assertNotIn("red", names(shaders["0.frag"]))
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            pixels = demo.render(source, Path(tmp), self.device)
            self.assertLess(pixels[0], 10)
            self.assertTrue(130 < pixels[720*4] < 145)
            self.assertTrue(180 < pixels[1439*4] < 195)
        for bad, pattern in [
            (source.replace("vertices, project", "vertices, red"), "vec4"),
            (source.replace("vec3(f,0,0)", "f.albedo"), "albedo"),
            (source.replace("map(m.vertices, red)", "map(other.vertices, red)")
                   .replace("float gain", 'Mesh<V> other = load("other.bin"); float gain'), "same"),
            (source.replace("return coverage", "return paint(m, dst); return coverage"), "Recursive"),
        ]:
            with self.subTest(error=pattern), self.assertRaisesRegex(ValueError, pattern):
                demo.parse(bad)

    def test_live_effects(self):
        program = demo.parse(self.live)
        self.assertEqual(str(program.records["Camera"]["eye"]), "vec3")
        self.assertEqual(str(program.meshes["scene"].vertex), "Vertex")
        depth, color = program.functions["render"].body
        self.assertEqual(depth.args[1].type.element, program.meshes["scene"].vertex)
        self.assertEqual(program.effects(depth), {
            "scene.vertices": "read", "sun": "read", "shadow": "read_write"})
        self.assertEqual(program.effects(color), {
            "scene.vertices": "read", "camera": "read", "sun": "read", "skyColor": "read",
            "shadow": "read", "color": "read_write", "depth": "read_write"})
        self.assertEqual(program.effects(program.functions["update"].body[0]), {"camera": "write"})
        self.assertEqual(demo.codegen.lower(program)[0], demo.lower(self.live)[0])

    def test_sail_groups(self):
        program = demo.parse(self.sail)
        edit, draws = program.batches()
        self.assertEqual(edit.resources, {"boat.vertices": "read_write"})
        self.assertEqual(len(draws.loops), 4)
        self.assertEqual(draws.output, "picture")
        self.assertEqual(draws.resources["boat.vertices"], "read")
        self.assertEqual([str(loop.args[0].type) for loop in draws.loops],
                         ["f32", "Paper", "Point", "Point"])
        self.assertEqual(program.effects(draws.loops[1])["z"], "read_write")
        groups = demo.parse(EYE + DRAW + BLACK + DRAW).batches()
        self.assertEqual([b.output for b in groups], ["pic", "", "pic"])

    def test_coverage_library(self):
        code = SCENE + "gpu vec4 eye(Vertex v) { return vec4(v.position,1); }\n" + DRAW
        with self.assertRaisesRegex(ValueError, "rasterize"):
            demo.parse(code, library="")
        user = """import "math.vg"; gpu auto view(auto m, auto position, auto dst) {
            return coverage(map(m.vertices, position), m.vertices, dst);
        }"""
        self.assertEqual(demo.parse(code).dump(),
                         demo.parse(code.replace("rasterize", "view"), library=user).dump())
        bad = code.replace("gpu vec4 eye", "gpu bool index(Vertex v) { return 1 > 0; } gpu vec4 eye")
        with self.assertRaisesRegex(ValueError, "Invalid map result bool"):
            demo.parse(bad.replace("rasterize(scene, eye,",
                                   "coverage(map(scene.vertices, eye), map(scene.vertices, index),"))

    def test_depth_forwarding(self):
        source = EYE + """
gpu float value(Depth d) { return sample(d, vec2(0.5)); }
gpu float indirect(Depth s) { return value(s); }
parallel for (auto f : rasterize(scene, eye, depthOnly(zmap))) { f.emit(); }
parallel for (auto f : rasterize(scene, eye, target(pic,z))) { f.emit(vec3(indirect(zmap))); }
"""
        program = demo.parse(source)
        self.assertEqual(program.samples(program.batches()[-1].loops[0]), ["zmap"])
        fragment = demo.lower(source)[1]["1.frag"]
        self.assertIn("v_zmap", marked(fragment, BINDING))
        self.assertIn(("v_zmap", "TypeImage"), list(zip(operand(fragment, "Variable", 1),
                                                               operand(fragment, "Variable", 0))))
        # A filter that never samples needs no image.
        constant = source.replace("return value(s);", "return 1.0;")
        self.assertNotIn("v_zmap", marked(demo.lower(constant)[1]["1.frag"], BINDING))
        with self.assertRaisesRegex(ValueError, r"No indirect takes \(Image<vec4>\)"):
            demo.parse(source.replace("indirect(zmap)", "indirect(pic)"))

    def test_depth_skips_attributes(self):
        source = EYE + """
Array<float> tint(1);
gpu float attr(Vertex v) { return tint[0] * v.albedo.r; }
gpu auto draw(auto rows, auto dst) { return coverage(map(rows, eye), map(rows, attr), dst); }
parallel for (auto f : draw(scene.vertices, depthOnly(zmap))) { f.emit(); }
parallel for (auto f : draw(scene.vertices, target(pic,z))) { f.emit(vec3(f)); }
"""
        program = demo.parse(source)
        depth, color = program.batches()
        self.assertFalse(depth.arrays)
        self.assertEqual(program.effects(color.loops[0])["tint"], "read")
        shaders = demo.codegen.lower(program)[1]
        self.assertNotIn("v_tint", names(shaders["0.vert"]))
        self.assertIn("attr", calls(shaders["1.vert"]))

    def test_library_scope(self):
        source = self.live + "\ngpu void step() { parallel for (auto v : scene.vertices) { } }"
        self.assertIn("shadowTest", calls(demo.lower(source)[1]["1.frag"]))

    def test_graphics_types(self):
        for before, after, error in [
            ("camera.eye =", "camera.eyes =", "eyes"),
            ("camera.eye =", "camera.halfSize =", "vec2"),
            ("f.albedo *", "f.unknown *", "unknown"),
            ("f.emit(f.albedo * (sky + direct))", "f.emit(0.0)", "vec3"),
            ("fromEye(Vertex v)", "fromEye(Camera v)", "position|Vertex"),
            ("eye, camera.target", "eye.xx, camera.target", "vec3"),
            ("f.emit(f.albedo", "f.albedo.x = 0; f.emit(f.albedo", "assign"),
        ]:
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, error):
                demo.parse(self.live.replace(before, after))

    def test_split_dependencies(self):
        program = demo.parse((demo.EXAMPLES / "split.vg").read_text(encoding="utf-8"))
        shadow, day, edit, final = program.batches()
        self.assertEqual(shadow.resources["occlusion"], "read_write")
        self.assertIn(("occlusion", DEPTH, "read"), day.arrays)
        self.assertEqual(edit.resources["scene.vertices"], "read_write")
        self.assertIn(("day", COLOR, "read"), final.arrays)
        self.assertIn(("occlusion", DEPTH, "read"), final.arrays)

    def test_indirect_sample_gpu(self):
        code = EYE + """
gpu vec3 previous() { return sample(pic, vec2(0.5)).rgb; }
gpu vec3 readPrevious() { return previous(); }
parallel for (auto f : rasterize(scene, eye, target(pic,z))) { f.emit(vec3(1,0,0)); }
parallel for (auto f : rasterize(scene, eye, target(result,z2))) { f.emit(readPrevious()); }
"""
        program = demo.parse(code)
        self.assertIn(("pic", COLOR, "read"), program.batches()[1].arrays)
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            pixels = demo.render(code, Path(tmp), self.device)
            self.assertEqual(max(pixels[0::4]), 255)
            self.assertIn("host_waits=1", log.getvalue())
        with self.assertRaisesRegex(ValueError, "reads its own target"):
            demo.parse(code.replace("target(result", "target(pic"))
        with self.assertRaisesRegex(ValueError, "reads its own target"):  # The first draw uses eye too.
            demo.parse(code.replace("return view *", "vec3 c = previous(); return view *"))

    def test_static_array_in_fragment_helper_gpu(self):
        source = EYE + """
Array<float> palette(2);
gpu vec3 red() { return vec3(float(palette.length()) / 2, 0, 0); }
parallel for (int i : range(palette.length())) { palette[i] = 1; }
parallel for (auto f : rasterize(scene, eye, target(pic,z))) { f.emit(red()); }
"""
        program = demo.parse(source)
        update, draw = program.batches()
        self.assertEqual(program.effects(update.loops[0])["palette"], "write")
        self.assertEqual(program.effects(draw.loops[0])["palette"], "size")
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            pixels = demo.render(source, Path(tmp), self.device, headless=True)
            self.assertEqual(max(pixels[0::4]), 255)


class DemoTest(GpuTest):
    source = demo.EXAMPLE.read_text(encoding="utf-8")
    live = (demo.EXAMPLES / "live.vg").read_text(encoding="utf-8")

    def test_mesh_compute_with_array_gpu(self):
        code = """
struct V { vec2 p; };
Mesh<V> triangle = { {vec2(-1,-1)}, {vec2(0,1)}, {vec2(1,-1)} };
Array<float> offset(1);
Array<float> result(1);
gpu void move() {
    parallel for (auto v : triangle.vertices) {
        v.p.x += offset[0];
        if (v.p.y > 0) result[0] = v.p.x;
    }
}
cpu void main() { offset[0] = 2; move(); print(result[0]); }
"""
        self.assertEqual(self.compute(code, dispatches=1, waits=1), ["2"])

    def test_cpu_main(self):
        plan, shaders, _, _, host = demo.lower(self.live)
        self.assertEqual(plan, ["images 1 0", "depth scene shadow", "color scene color depth"])
        self.assertIn("next", host_calls(host, "main"))
        self.assertTrue(all("nextFrame" not in names(stage) for stage in shaders.values()))
        for change, error in [
            (self.live.replace("cpu void main()", "cpu void other()"), "main"),
            (self.live.replace("gpu void render()", "gpu float render()"), "Missing return"),
            (self.live + DRAW, "top-level"),
            (self.live + "gpu void render() {" + DRAW + "}", "Duplicate"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                demo.lower(change)

    def test_arrays_gpu(self):
        source = (demo.EXAMPLES / "arrays.vg").read_text(encoding="utf-8")
        self.assertEqual(self.compute(source, dispatches=1, waits=1), ["84"])

    def test_chain_gpu(self):
        source = (demo.EXAMPLES / "chain.vg").read_text(encoding="utf-8")
        for fuse, count in [(False, 3), (True, 2)]:
            with self.subTest(fuse=fuse):
                self.assertEqual(self.compute(source, dispatches=count, waits=2, arrays=2, fuse=fuse),
                                 ["129", "66"])

    def test_inferred_loops_gpu(self):
        source = LoopInferenceTest.source
        self.assertEqual(self.compute(source, arrays=3, dispatches=2, fuse=False), ["129"])
        self.assertEqual(self.compute(source, arrays=2, dispatches=1), ["129"])
        self.assertEqual(self.compute(LoopInferenceTest.split, arrays=2, dispatches=1), ["129"])
        self.assertEqual(self.compute(LoopInferenceTest.inplace, arrays=2, dispatches=1), ["131"])
        observed = source.replace("print(b[64]);", "print(scratch[64]); print(b[64]);")
        self.assertEqual(self.compute(observed, arrays=3, dispatches=1), ["128", "129"])
        reverse = source.replace("scratch[j]", "scratch[64 - j]")
        self.assertEqual(self.compute(reverse, arrays=3, dispatches=2), ["1"])

    def test_inferred_calls_gpu(self):
        source = TypedTest.chain
        observed = source.replace("add(&b, 1);", "print(b[64]); add(&b, 1);")
        self.assertEqual(self.compute(observed, dispatches=3), ["128", "129", "66"])
        alias = source.replace("scale(a, &b, 2);", "scale(a, &a, 2);").replace("add(&b, 1);", "add(&a, 1);")
        alias = alias.replace("b[64]", "a[64]").replace("scale(b, &a, 0.5)", "scale(a, &a, 0.5)")
        self.assertEqual(self.compute(alias, dispatches=2), ["129", "66"])
        # A shorter source leaves the suffix of the destination intact.
        short = source.replace("a(65)", "a(64)").replace("scale(b, &a, 0.5);", "")
        short = short.replace("print(a[64]);", "print(b[64]);")
        self.assertEqual(self.compute(short, dispatches=2), ["1", "4"])

    def test_stream_graph_gpu(self):
        source = StreamGraphTest.graph
        self.assertEqual(self.compute(source, arrays=6, dispatches=4, fuse=False), ["32"])
        self.assertEqual(self.compute(source, arrays=3, dispatches=1), ["32"])
        observed = source.replace("print(result", "print(c[64]); print(result")
        self.assertEqual(self.compute(observed, arrays=4, dispatches=1), ["7", "32"])
        reverse = source.replace("a[i] + b[i]", "a[i] + b[64 - i]")
        self.assertEqual(self.compute(reverse, arrays=4, dispatches=2), ["16"])
        self.assertEqual(self.compute(StreamGraphTest.join, arrays=3, dispatches=1), ["9"])

    def test_graph_calls_gpu(self):
        source = StreamGraphTest.calls
        self.assertEqual(self.compute(source, arrays=4, dispatches=3, fuse=False), ["10", "17"])
        self.assertEqual(self.compute(source, arrays=3, dispatches=1), ["10", "17"])
        observed = source.replace("sum(t, a, &a);", "print(t[64]); sum(t, a, &a);")
        self.assertEqual(self.compute(observed, arrays=4, dispatches=2), ["7", "10", "17"])

    def test_multiple_map_lengths_gpu(self):
        source = """
Array<int> a(65);
Array<int> b(65);
Array<int> c(65);
gpu int plus(int x, int y, int k) { return x + y + k; }
gpu void sum(Array<int> x, Array<int> y, Array<int>& z) { z = map(x, y, plus, 2); }
cpu void apply(Array<int> x, Array<int> y, Array<int>& z) { sum(x, y, &z); }
cpu void main() { a[64] = 3; b[64] = 4; apply(a, b, &c); print(c[64]); }
"""
        self.assertEqual(self.compute(source, arrays=3, dispatches=1), ["9"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(source.replace("b(65)", "b(66)"))
        self.assertIn("equal array lengths", error.exception.stdout)

    def test_mixed_stream_types_gpu(self):
        source = """
Array<vec3> p(65);
Array<int> n(65);
Array<float> delta(65);
Array<vec3> q(65);
Array<int> result(65);
gpu void run() {
    parallel for (int i : range(p.length())) { q[i] = p[i] * float(n[i]) + vec3(delta[i]); }
    parallel for (int i : range(q.length())) { result[i] = int(q[i].z) + n[i]; }
}
cpu void main() {
    p[64] = vec3(1, 2, 3);
    n[64] = 5;
    delta[64] = 2;
    run();
    print(result[64]);
}
"""
        self.assertEqual(self.compute(source, arrays=4, dispatches=1), ["22"])

    def test_map_scratch_gpu(self):
        code = """
struct Item { vec3 p; float w; };
Array<Item> points(65);
Array<vec3> scratch(65);
Array<int> out(65);
gpu vec3 weight(Item x) { return x.p * x.w; }
gpu int red(vec3 c) { return int(c.x); }
gpu void run() {
    scratch = map(points, weight);
    out = map(scratch, red);
}
cpu void main() {
    points[64] = {vec3(7,8,9), 6};
    run();
    print(out[64]);
    print(out[0]);
}
"""
        self.assertNotIn("scratch", demo.parse(code).arrays)
        self.assertEqual(self.compute(code, arrays=3, dispatches=2, fuse=False), ["42", "0"])
        self.assertEqual(self.compute(code, arrays=2, dispatches=1), ["42", "0"])
        observed = code.replace("run();", "run(); print(scratch[64].y);")
        self.assertEqual(self.compute(observed, arrays=3, dispatches=1), ["48", "42", "0"])

    def test_map_calls_gpu(self):
        code = MapTest.source.replace("scale(a,&b,2);", "float k = 2; scale(a,&b,k);")
        self.assertEqual(self.compute(code, dispatches=1), ["129"])
        observed = code.replace("add(&b,1);", "print(b[64]); add(&b,1);")
        self.assertEqual(self.compute(observed, dispatches=2, waits=2), ["128", "129"])
        alias = code.replace("scale(a,&b,k)", "scale(b,&b,k)").replace("a[64] =", "b[64] =")
        self.assertEqual(self.compute(alias, dispatches=1), ["129"])
        dynamic = MapTest.source.replace("b(65)", "b(66)").replace("scale(a,&b,2)", "apply(a,&b)")
        dynamic += "cpu void apply(Array<float> x, Array<float>& y) { scale(x,&y,2); }"
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(dynamic)
        self.assertIn("equal array lengths", error.exception.stdout)

    def test_typed_schedule_gpu(self):
        code = """
Array<int> a(1);
Array<int> b(1);
Array<int> other(1);
cpu void main() {
    a[0] = 3;
    copy(a, &b, 2);
    print(other[0]);
    print(a[0]);
    copy(b, &b, 3);
    a[0] = 27;
    copy(a, &other, 2);
    print(other[0]);
    print(b[0]);
}
gpu void copy(Array<int> src, Array<int>& dst, int factor) {
    parallel for (int i : range(1)) { dst[i] = src[i] * factor; }
}
"""
        # The CPU overwrite of a must wait for the first GPU reader. The two earlier
        # CPU reads must not wait, even when the GPU is also reading a.
        self.assertEqual(self.compute(code, dispatches=3, waits=2), ["0", "3", "54", "18"])
        no_write = code.replace("a[0] = 27;", "")
        self.assertEqual(self.compute(no_write, waits=1), ["0", "3", "6", "18"])

    def test_repeated_dispatch_gpu(self):
        code = """
Array<int> a(1);
gpu void bump(Array<int>& x, int n) {
    parallel for (int i : range(x.length())) { x[i] += n; }
}
cpu void main() {
    for (int i = 1; i <= 40; ++i) bump(&a, i);
    print(a[0]);
}
"""
        self.assertEqual(self.compute(code, dispatches=40), ["820"])

    def test_scalar_capture_gpu(self):
        code = """
Array<float> data(5);
float amount = 2;
gpu void update(Array<float>& values) {
    parallel for (int i : range(values.length())) {
        float x = values[i] + amount;
        values[i] = x * 2;
    }
}
cpu void apply(Array<float>& items) {
    update(&items);
    amount = 3;
    update(&items);
}
cpu void main() {
    apply(&data);
    if (data[0] > 0) print(data[4]);
}
"""
        self.assertEqual(self.compute(code, dispatches=2, waits=1), ["14"])

    def test_multi_loop_bindings_gpu(self):
        # input and output are valid VG names even though GLSL reserves them.
        code = """
Array<int> a(1);
Array<int> b(1);
Array<int> c(1);
gpu void run(Array<int> input, Array<int>& output) {
    parallel for (int i : range(input.length())) { c[i] = input[i] + 1; }
    parallel for (int i : range(output.length())) { output[i] = c[i] * 3; }
}
cpu void main() {
    a[0] = 4;
    run(a, &b);
    print(b[0]);
}
"""
        self.assertIn("arrays 2", demo.lower(code)[0])
        self.assertEqual(self.compute(code, dispatches=2, waits=1), ["15"])

    def test_array_layout_gpu(self):
        code = """
struct Item { vec3 pos; float mass; vec2 uv; };
Array<Item> particles(67);
Array<vec3> velocities(67);
Array<int> result(67);
cpu void init(Array<Item>& items) {
    items[66] = { vec3(2, 3, 4), 5, vec2(6, 7) };
}
gpu void step(Array<Item>& items, int n, vec3 offset, float dt) {
    parallel for (int i : range(n)) {
        items[i].pos += velocities[i] * dt + offset;
    }
    parallel for (int i : range(n)) {
        result[i] = int(items[i].pos.z * items[i].mass + items[i].uv.y);
    }
}
cpu void main() {
    init(&particles);
    velocities[66] = vec3(1, 2, 3);
    step(&particles, 67, vec3(3, 2, 1), 2);
    print(particles[66].pos.x);
    print(result[66]);
    print(result[0]);
}
"""
        self.assertEqual(self.compute(code), ["7", "62", "0"])

    def test_array_errors(self):
        source = (demo.EXAMPLES / "arrays.vg").read_text(encoding="utf-8")
        for change, error in [
            ("Array<float> a(0);", "length"),
            ("Array<Unknown> a(1024);", "Unknown"),
            ("Array<float> b(1024);", "Duplicate"),
            ("Array<float> a(1023);", "length"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                demo.lower(source.replace("Array<float> a(1024);", change))

    def test_array_bounds_gpu(self):
        code = """
Array<int> a(3);
gpu void fill(Array<int>& dst, int n) {
    parallel for (int i : range(n)) { dst[i] = 42; }
}
cpu void main() {
    fill(&a, 1);
    fill(&a, 0);
    print(a[0]);
    print(a[1]);
}
"""
        self.assertEqual(self.compute(code), ["42", "0"])
        for bad, message in [("fill(&a, 4);", "range exceeds"), ("a[-1] = 0;", "index out of bounds")]:
            with self.subTest(bad=bad), self.assertRaises(subprocess.CalledProcessError) as error:
                self.compute(code.replace("fill(&a, 0);", bad))
            self.assertIn(message, error.exception.stdout)

    def test_array_render_gpu(self):
        # Function definitions are in reverse order. The CPU chooses the order at runtime.
        code = """
Array<vec3> colors(1);
struct Corner { vec2 xy; };
struct Light { vec3 rgb; float intensity; };
Mesh<Corner> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
Image<vec4> base(vec4(0));
Image<vec4> pic(vec4(0));
Depth z(1);
Depth z2(1);
gpu vec4 eye(Corner v) { return vec4(v.xy, 0.5, 1); }
gpu void compose(Array<vec3> tint, Light extra) {
    parallel for (auto f : rasterize(screen, eye, target(pic,z))) {
        f.emit(sample(base, vec2(0.5)).rgb + tint[0] + extra.rgb * extra.intensity);
    }
}
gpu void paint() {
    parallel for (auto f : rasterize(screen, eye, target(base,z2))) {
        f.emit(colors[0]);
    }
}
gpu void change(Array<vec3>& dst, vec3 rgb) {
    parallel for (int i : range(dst.length())) { dst[i] = rgb; }
}
cpu void main() {
    while (nextFrame()) {
        change(&colors, vec3(1, 0, 0));
        paint();
        change(&colors, vec3(0, 1, 0));
        compose(colors, Light{vec3(0, 0, 1), 1});
        present(pic);
    }
}
"""
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            pixels = demo.render(code, Path(tmp), self.device, headless=True)
            self.assertEqual(pixels[:4], bytes([255, 255, 255, 255]))

    def test_frame_state_gpu(self):
        # Both host variables and mesh edits must survive the previous frame.
        code = """
struct Corner { vec2 xy; float red; };
struct Paint { vec3 rgb; float step; };
Paint ink = { vec3(0,0,0), 0.25 };
Image<vec4> pic(vec4(0));
Depth z(1);
Mesh<Corner> sheet = {
    {vec2(-1,-1), 0}, {vec2(3,-1), 0}, {vec2(-1,3), 0}
};
cpu void change(float dt) { ink.rgb.y += ink.step; ink.rgb.z = 60 * dt; }
cpu void main() {
    while (nextFrame()) {
        change(deltaTime());
        clear(z, 1);
        paint();
        present(pic);
    }
}
gpu vec4 eye(Corner v) { return vec4(v.xy, 0.5, 1); }
gpu void paint() {
    parallel for (auto v : sheet.vertices) { v.red += ink.step; }
    parallel for (auto f : rasterize(sheet, eye, target(pic,z))) {
        f.emit(vec3(f.red, ink.rgb.y, ink.rgb.z));
    }
}
"""
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            first = demo.render(code, Path(tmp), self.device, frames=1, headless=True)
            last = demo.render(code, Path(tmp), self.device, frames=4, headless=True)
            self.assertEqual(first[0], first[1])
            self.assertTrue(130 < first[0] < 145)
            self.assertEqual(first[2], 0)
            self.assertEqual(last[:4], b"\xff\xff\xff\xff")

    def test_live_gpu(self):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            out = Path(tmp)
            # The live scene leaves the original albedos intact.
            reference = demo.render(self.source.replace("v.albedo *=", "v.albedo += 0.0 *"),
                                    out, self.device)
            first = demo.render(self.live, out, self.device, headless=True)
            later = demo.render(self.live, out, self.device, headless=True, frames=61)
            self.assertEqual(first, reference)
            self.assertNotEqual(first, later)

    def test_source_order(self):
        plan, shaders, *_ = demo.lower(EYE + DRAW + BLACK + RED + COPY)
        self.assertEqual(plan, ["images 1 0", "color scene pic z", "compute scene", "compute scene",
                                "color scene result z2"])
        self.assertEqual(len(shaders), 6)

    def test_undeclared_images(self):
        for source, name in [
            (self.source.replace("depthOnly(shadow)", "depthOnly(unused)"), "unused"),
            (self.source.replace("target(color, depth)", "target(unused, depth)"), "unused"),
            (self.source.replace("target(color, depth)", "target(color, unused)"), "unused"),
            (self.source.replace("shadowTest(shadow,", "shadowTest(unused,"), "unused"),
            (EYE + DRAW + COPY.replace("sample(pic,", "sample(unused,"), "unused"),
            (self.live.replace("Image<vec4> color(vec4(0));", ""), "color"),
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, f"E0101.*Unknown variable {name}"):
                demo.lower(source)

    def test_feedback_and_missing_output(self):
        with self.assertRaisesRegex(ValueError, "reads its own target pic"):
            demo.lower(EYE + DRAW + COPY.replace("result", "pic"))
        with self.assertRaisesRegex(ValueError, "target"):
            demo.lower(SCENE + BLACK)

    def test_image_types(self):
        with self.assertRaisesRegex(ValueError, "named twice"):
            demo.lower(EYE + DRAW.replace("pic,z", "pic,pic"))

    def test_two_inputs(self):
        split = (demo.EXAMPLES / "split.vg").read_text(encoding="utf-8")
        plan, *_ = demo.lower(split)
        self.assertEqual(plan, ["arrays 1", "images 2 0", "depth scene occlusion", "color scene day z",
                                "compute scene", "color scene split z"])

    def test_missing_emit(self):
        with self.assertRaisesRegex(ValueError, "emit"):
            demo.lower(self.source.replace("f.emit();", ""))

    def test_unknown_source(self):
        with self.assertRaises(ValueError):
            demo.lower(self.source.replace("scene.vertices", "another.mesh"))

    def test_mesh_errors(self):
        for change, error in [
            (SCENE.replace("Mesh<Vertex>", "Mesh<Missing>"), "Missing"),
            (SCENE.replace("normal", "position"), "position"),
            (SCENE.replace("vec3 normal", "mat3 normal"), "mat3"),
            (SCENE + 'Mesh<Vertex> scene = load("duplicate.bin");', "scene"),
            ("struct V { vec2 xy; }; Mesh<V> m = { {vec2(0, 0)} };", "triangle"),
            ("struct V { vec2 xy; }; Mesh<V> m = { {vec3(0, 0, 0)} };", "1:52.*Expected vec2, got vec3"),
            ("struct V { float x; }; Mesh<V> m = { {1e999}, {0}, {0} };", "finite"),
            (EYE + DRAW.replace("scene,", "other,"), "other"),
            (EYE + BLACK.replace("scene.", "other."), "other"),
        ]:
            with self.subTest(source=change), self.assertRaisesRegex(ValueError, error):
                demo.lower(change + DRAW)

    def test_variables(self):
        first = demo.lower(EYE + DRAW)
        second = demo.lower(EYE.replace("8, 10, 14", "-8, 10, 14") + DRAW)
        self.assertEqual(first[:3], second[:3])
        self.assertNotEqual(first[3], second[3])
        for decl, error in [
            ("float eyePosition = 1;", "eyePosition"),
            ("vec3 tint = vec2(1, 2);", "tint"),
            ("Vertex sky = { vec3(0, 1, 0) };", "sky"),
            ("float intensity = 1e999;", "finite"),
            ("float scene = 1;", "scene"),
            ("Missing lamp = { 1 };", "Missing"),
        ]:
            with self.subTest(decl=decl), self.assertRaisesRegex(ValueError, error):
                demo.lower(EYE + decl + DRAW)
        for name in ("missing", "camera", "sunAngle"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                demo.lower(self.source, {name: float("inf")})

    def test_variables_gpu(self):
        # Two instances of the same type and a scalar in a vec3's fourth slot.
        code = """
struct Lens { vec2 offset; float zoom; };
struct Lamp { vec3 rgb; float strength; };
vec3 base = vec3(0, 0, 0);
float exposure = 1;
Lens lens = { vec2(0, 0), 1 };
Lamp key = { vec3(1, 0, 0), 1 };
Lamp fill = { vec3(0, 1, 0), 1 };
Image<vec4> pic(vec4(0));
Depth z(1);
struct Corner { vec2 xy; vec3 tint; };
Mesh<Corner> screen = {
    {vec2(-1,-1), vec3(0,0,0)}, {vec2(3,-1), vec3(0,0,0)}, {vec2(-1,3), vec3(0,0,0)}
};
gpu vec3 radiance(Lamp lamp) { return lamp.rgb * lamp.strength * exposure; }
gpu vec4 project(Corner v) { return vec4(v.xy * lens.zoom + lens.offset, 0.5, 1); }
parallel for (auto v : screen.vertices) { v.tint = base + radiance(key); }
parallel for (auto f : rasterize(screen, project, target(pic,z))) {
    f.emit(f.tint + radiance(fill));
}
"""
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            def pixel(src):
                return demo.render(src, Path(tmp), self.device)[:4]

            self.assertEqual(pixel(code), bytes([255, 255, 0, 255]))
            self.assertEqual(pixel(code.replace("vec3(1, 0, 0), 1", "vec3(1, 0, 0), 0")),
                             bytes([0, 255, 0, 255]))
            self.assertEqual(pixel(code.replace("vec2(0, 0), 1", "vec2(4, 0), 1")),
                             bytes([0, 0, 0, 0]))

    def test_meshes_gpu(self):
        # Different layouts, including a float in the tail of a vec3.
        data = """
struct Front { vec3 tint; float z; vec2 xy; };
struct Back { vec2 point; };
Mesh<Front> small = {
    { vec3(0, 0, 0), 0.2, vec2(-0.5,  0.5) },
    { vec3(0, 0, 0), 0.2, vec2( 0.5,  0.5) },
    { vec3(0, 0, 0), 0.2, vec2( 0.0, -0.5) },
};
Mesh<Back> large = {
    { vec2(-1,-1) }, { vec2(3,-1) }, { vec2(-1,3) }
};
Image<vec4> pic(vec4(0));
Depth z(1);
Depth shadow(shadowSize, 1);
gpu vec4 nearEye(Front v) { return vec4(v.xy, v.z, 1); }
gpu vec4 farEye(Back v) { return vec4(v.point, 0.8, 1); }
"""
        paint = "parallel for (auto v : small.vertices) { v.tint.r = 1; }"
        front = "parallel for (auto f : rasterize(small, nearEye, target(pic,z))) { f.emit(f.tint); }"
        back = "parallel for (auto f : rasterize(large, farEye, target(pic,z))) { f.emit(vec3(0,0,1)); }"
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            def render(loops):
                return demo.render(data + loops, Path(tmp), self.device)

            frame = render(paint + front + back)
            self.assertEqual(frame[:4], bytes([0, 0, 255, 255]))
            center = len(frame)//2 + 720*4
            self.assertEqual(frame[center:center+4], bytes([255, 0, 0, 255]))
            self.assertEqual(render(paint + back + front), frame)
            self.assertNotEqual(render(front + back), frame)

            # Both objects also have to survive in one sampled depth map.
            depths = render("""
parallel for (auto f : rasterize(small, nearEye, depthOnly(shadow))) { f.emit(); }
parallel for (auto f : rasterize(large, farEye, depthOnly(shadow))) { f.emit(); }
parallel for (auto f : rasterize(large, farEye, target(pic,z))) {
    float d = sample(shadow, 0.5 * f.point + 0.5);
    f.emit(d < 0.5 ? vec3(1,0,0) : d < 0.9 ? vec3(0,0,1) : vec3(1));
}
""")
            self.assertEqual(depths[:4], frame[:4])
            self.assertEqual(depths[center:center+4], frame[center:center+4])

    def test_sail_gpu(self):
        sail = demo.EXAMPLES / "sail.vg"
        code = sail.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            out = Path(tmp)
            demo.render(code, out, self.device, source_path=sail)
            self.assertEqual((out / "globals.bin").stat().st_size, 0)
            self.assertNotIn("Args", names((out / "1.vert.spv").read_bytes()))
            rows = (out / "plan.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(rows.pop(0), f"workgroup {GROUP_SIZE}")
            size, = (args[2:] for op, args in instructions((out / "0.comp.spv").read_bytes()) if op == "ExecutionMode")
            self.assertEqual(size, (GROUP_SIZE, 1, 1))
            self.assertEqual(rows[:3], ["mesh boat 15 240", "mesh islands 6 96", "mesh sky 3 48"])
            self.assertEqual(rows[3:8], ["compute boat", "color boat picture z", "color boat picture z",
                                        "color islands picture z", "color sky picture z"])
            self.assertEqual(len(rows[8:]), 2)
            self.assertIn("rw:boat.vertices", rows[8])
            self.assertIn("batch 4 picture", rows[9])
            self.assertEqual((out / "meshes.bin").stat().st_size, 384)
            self.assertTrue((out / "sail.png").is_file())
            # An old plan without the shader's group size cannot be dispatched safely.
            (out / "plan.txt").write_text("\n".join(rows), encoding="utf-8")
            old = subprocess.run([demo.launcher("vulkan"), "--raw", ".", "--device", self.device], cwd=out, text=True,
                                 capture_output=True)
            self.assertNotEqual(old.returncode, 0)
            self.assertIn("workgroup size", old.stderr)

    def test_unknown_device(self):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            with redirect_stdout(io.StringIO()) as shown, self.assertRaises(subprocess.CalledProcessError):
                demo.render(EYE + DRAW, Path(tmp), "Abacus")
            self.assertRegex(shown.getvalue(), f"No GPU has Abacus in its name. Vulkan found: .*{self.device}")

    def test_reordered_gpu(self):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            def render(loops):
                return demo.render(EYE + loops, Path(tmp), self.device)

            def frame(*loops):
                """The same loops in one frame, where every draw starts from cleared images."""
                steps = [DRAW, COPY, BLACK, RED]
                code = EYE + "".join(f"gpu void step{i}() {{ {step} }}\n" for i, step in enumerate(steps))
                clear = {DRAW: "clear(pic, vec4(0)); clear(z, 1);", COPY: "clear(result, vec4(0)); clear(z2, 1);"}
                body = " ".join(f"{clear.get(loop, '')} step{steps.index(loop)}();" for loop in loops)
                shown = "result" if loops[-1] == COPY else "pic"
                return demo.render(f"{code}cpu void main() {{ while (nextFrame()) {{ {body} present({shown}); }} }}",
                                   Path(tmp), self.device, headless=True)

            plain = render(DRAW)
            red = render(BLACK + RED + DRAW)
            black = render(RED + BLACK + DRAW)
            self.assertFalse(any(black[::4]))
            self.assertTrue(all(x == 255 for x in red[::4]))
            self.assertNotEqual(plain, red)
            # A named image retains its original pixels across a later mesh edit.
            self.assertEqual(render(DRAW + BLACK + COPY), plain)
            self.assertEqual(frame(DRAW, BLACK, DRAW), black)
            self.assertEqual(frame(BLACK, DRAW, COPY, RED, DRAW, COPY), red)

    def test_gpu(self):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            def render(code):
                return demo.render(code, Path(tmp), self.device)

            original = render(self.source)
            renamed = self.source.replace("camera", "viewer").replace("sun", "key")
            self.assertEqual(render(renamed), original)
            moved = render(self.source.replace("vec3(8, 10, 14)", "vec3(-8, 10, 14)"))
            self.assertNotEqual(moved, original)
            rotated = render(self.source.replace("float sunAngle = 0;", "float sunAngle = -81;"))
            self.assertNotEqual(rotated, original)
            self.assertEqual(rotated, demo.render(self.source, Path(tmp), self.device, {"sunAngle": -81}))
            unshadowed = render(self.source.replace(
                "shadowTest(shadow, lightMatrix(), f.position, f.normal)", "1.0"))
            # Sunlight can only increase the red channel when occlusion is removed.
            a, b = original[::4], unshadowed[::4]
            lit = sum(y > x + 8 for x, y in zip(a, b))
            self.assertGreater(lit, len(a) // 100)
            self.assertLess(lit, len(a) // 2)
            self.assertTrue(all(y >= x for x, y in zip(a, b)))
            print(f"Shadow changed {lit}/{len(a)} pixels (red delta > 8)")
            # Push the light's geometry beyond the far clip plane. The cleared
            # depth map must have the same effect as turning occlusion off.
            empty_shadow = render(self.source.replace("lightMatrix() * vec4(v.position, 1.0)",
                                                      "vec4(0.0, 0.0, 2.0, 1.0)"))
            self.assertEqual(empty_shadow, unshadowed)
            black = render(self.source.replace("v.albedo *=", "v.albedo *= 0.0 *"))
            self.assertLess(sum(black[::4]), sum(a) // 4)
            self.assertEqual(render(self.source), original)
