"""lib/math.vg: its values, the functions that a program can replace, and its error messages."""
from ctypes import c_float
import math
import re
import unittest

from . import tools
from .tools import LIB
from .cases import each
from .differential import launched, observe
from .gpu import GpuTest
from .programs import analyze, products
from .reference import evaluate
from .shaders import instructions

X, Y = 0.4, 1.7
V, W = (0.4, -1.7, 2.25), (0.6, 0.0, 0.8)
SMOOTH = (X + 1)/(Y + 1)
VALUES = {  # Of x, y, the integers k and m, and the vectors v and w.
    "sin(x)": math.sin(X), "cos(x)": math.cos(X), "tan(x)": math.tan(X), "atan(y)": math.atan(Y),
    "atan(-x,-y)": math.atan2(-X, -Y), "exp(x)": math.exp(X), "log(y)": math.log(Y), "log2(y)": math.log2(Y), "pow(x,y)": X**Y,
    "sqrt(k)": math.sqrt(3), "floor(-y)": -2, "ceil(x)": 1, "ceil(-y)": -1, "round(y)": 2, "round(-x)": 0,
    "fract(-x)": 0.6, "sign(-x)": -1, "sign(x)": 1, "sign(0)": 0, "abs(-x)": X, "abs(m)": 5, "min(x,y)": X,
    "max(x,k)": 3, "min(k,m)": -5, "max(k,m)": 3, "clamp(y,0,1)": 1, "clamp(m,0,k)": 0, "clamp(-x,-1,1)": -X,
    "mix(x,y,0.25)": 0.725, "mix(0,k,x)": 1.2, "step(x,y)": 1, "step(y,x)": 0, "mod(-x,1)": 0.6, "mod(k,2)": 1,
    "radians(k)": math.radians(3), "asin(x)": math.asin(X), "acos(-x)": math.acos(-X), "asin(1)": math.pi/2,
    "smoothstep(-1,y,x)": SMOOTH*SMOOTH*(3 - 2*SMOOTH), "dot(v,w)": 2.04, "dot(x,y)": 0.68, "dot(k,m)": -15,
    "length(v)": math.hypot(*V), "distance(v,w)": math.dist(V, W), "normalize(v).y": -1.7/math.hypot(*V),
    "cross(v,w).x": -1.36, "cross(v,w).y": 1.03, "cross(v,w).z": 1.02, "reflect(v,w).z": 2.25 - 2*2.04*0.8,
    "refract(-w,w,0.5).z": -0.8, "refract(vec2(0.6,-0.8),vec2(0,1),0.5).x": 0.3,
    "refract(vec2(0.8,-0.6),vec2(0,1),1.5).x": 0, "max(v,0).y": 0, "min(v,w).z": 0.8, "clamp(v,0,1).z": 1,
    "clamp(v,-w,w).x": 0.4, "mix(v,w,0.5).y": -0.85, "mix(v,w,w).z": 1.09, "pow(w,0.5).z": 0.8**0.5, "step(v,0).y": 1,
    "mod(v,vec3(1,1,2)).z": 0.25, "round(v).y": -2,
    "min(0.5,w).x": 0.5, "sign(v).y": -1,
    "radians(vec4(k)).w": math.radians(3), "atan(v,1).x": math.atan(X), "fract(v).y": 0.3, "floor(v).z": 2,
    "smoothstep(vec2(0),vec2(1),vec2(0.5)).y": 0.5}
PROGRAM = """Array<float> out(COUNT);
gpu void run(float x, float y, int k, int m, vec3 v, vec3 w) {
    parallel for (int i : range(1)) {
GPU
    }
}
cpu void main() {
    float x=0.4; float y=1.7; int k=3; int m=-5; vec3 v=vec3(0.4,-1.7,2.25); vec3 w=vec3(0.6,0,0.8);
    run(x,y,k,m,v,w);
    for (int i=0; i<out.length(); ++i) print(out[i]);
CPU
}"""
FUNCTIONS = {name for path in LIB.glob("*.vg") for name in re.findall(r"\bgpu \w+ (\w+)\(", path.read_text("utf8"))}


def code(shader):
    """Returns the instructions without names and strings."""
    return [x for x in instructions(shader) if x[0] not in ("Name", "String")]


class MathTest(GpuTest):
    def test_values(self):
        gpu = "\n".join(f"out[{i}] = {call};" for i, call in enumerate(VALUES))
        cpu = "\n".join(f"print({call});" for call in VALUES)
        source = PROGRAM.replace("COUNT", str(len(VALUES))).replace("GPU", gpu).replace("CPU", cpu)
        found = list(map(float, self.compute(source)))
        self.assertEqual(len(found), 2*len(VALUES))
        for call, result in zip(VALUES, evaluate(source)[0]):
            with self.subTest(call, place="reference"):
                self.assertAlmostEqual(result, VALUES[call], delta=4e-6*max(1, abs(VALUES[call])))
        for call, *results in zip(VALUES, found, found[len(VALUES):]):
            for place, result in zip(("gpu", "cpu"), results):
                with self.subTest(call, place=place):
                    self.assertAlmostEqual(result, VALUES[call], delta=4e-6*max(1, abs(VALUES[call])))

    def test_constants(self):
        source = """float a = radians(180);
Array<float> b = {mix(1,3,0.5), clamp(7,0,2), asin(1)};
gpu float half(float x) { return x/2; }
float c = half(half(6));
cpu void main() { print(a); print(b[0]); print(b[1]); print(b[2]); print(c); }"""
        self.assertEqual(self.compute(launched(source)), ["3.14159", "2", "2", "1.5708", "1.5"])
        with self.assertRaisesRegex(ValueError, "E0101 .*:2:.*Invalid initializer for q: expected a const"):
            analyze("gpu float f(float x) { float y = x; return y; }\nfloat q = f(1);\ncpu void main() {}")

    def test_rounding_keeps_the_range(self):
        """mod and fract often give a table index, round and log2 a mip level, so the results must stay in range."""
        whole = [0.49999997, -0.49999997, 0.5, -0.5, 8388609, -8388609, 16777213]
        cut = 1 - 1/32
        near = [0.9999, 0.99987876, -0.99987876, 1, -1, cut - 2**-24, cut, cut + 2**-24]
        source = """Array<int> wrong(300); Array<int> logs(31); Array<float> whole = {WHOLE}; Array<float> near = {NEAR};
Array<float> small = {-0.00000001}; Array<float> a(COUNT); Array<float> b(SAMPLES); Array<float> c(SAMPLES); Array<float> d(1);
gpu int failed(float x, float y, float scale) {
    float r = mod(x*scale, y*0.3);
    float s = mod(x*scale, -(y*0.3));
    return r < 0 || r >= y*0.3 || s > 0 || s <= -(y*0.3) ? 1 : 0;
}
gpu void run(int sign) {
    parallel for (int i : range(300)) {
        int n = 0;
        for (int k = 1; k <= 300; ++k) {
            int r = (sign*k % (i+1) + i+1) % (i+1);
            if (mod(float(sign*k), float(i+1)) != r) ++n;
            if (mod(sign*k + 0.25, float(i+1)) != r + 0.25) ++n;
            n += failed(float(sign*k), float(i+1), 0.1) + failed(float(sign*k), float(i+1), 1e-9);
        }
        wrong[i] = n;
    }
    parallel for (int i : range(31)) logs[i] = int(log2(float(1<<i))) - i;
    parallel for (int i : range(whole.length())) a[i] = round(whole[i]) - whole[i];
    parallel for (int i : range(near.length())) { b[i] = acos(near[i]); c[i] = asin(near[i]); }
    parallel for (int i : range(1)) d[i] = fract(small[i]) < 1 && mod(small[i],3) < 3 ? 1 : 0;
}
gpu int total(Array<int> x) { return sum(map(x,size)); }
gpu int size(int x) { return abs(x); }
cpu void main() {
    run(1); print(total(wrong)); run(-1); print(total(wrong)); print(total(logs)); print(d[0]);
    print(fract(small[0]) < 1 && mod(small[0],3) < 3); print(int(log2(8)));
    for (int i=0; i<whole.length(); ++i) { print(a[i]); print(round(whole[i]) - whole[i]); }
    for (int i=0; i<near.length(); ++i) { print(b[i]*100); print(acos(near[i])*100); print(c[i]*100); print(asin(near[i])*100); }
}""".replace("WHOLE", ",".join(map(str, whole))).replace("NEAR", ",".join(map(str, near))).replace("COUNT", str(len(whole)))
        source = source.replace("SAMPLES", str(len(near)))
        expected = [0, 0, 0, 1, 1, 3]
        for x in (c_float(x).value for x in whole):
            expected += [math.floor(x + 0.5) - x]*2
        for x in (c_float(x).value for x in near):
            expected += [100*math.acos(x)]*2 + [100*math.asin(x)]*2
        for target in ("vulkan", "native"):
            found, fault = observe(source, target, {})
            self.assertIsNone(fault)
            self.assertEqual(len(found), len(expected))
            for i, (x, y) in enumerate(zip(found, expected)):
                with self.subTest(target=target, i=i):
                    self.assertAlmostEqual(x, y, delta=6e-6*max(1, abs(y)))

    def test_constant_records(self):
        """A constant expression computes with structs and their operators, also nested ones."""
        source = """struct P { float a; float b; };
gpu float ratio(P p) { return p.a/p.b; }
gpu P operator+(P x, P y) { return P{x.a + y.a, x.b + y.b}; }
float one = ratio(P{3,2});
P two = P{1,2} + P{3,4};
Array<float> list = {ratio(P{-1,4}) - ratio(P{-1,2}), (true ? P{1,2} : P{3,4}).b, mod(mod(mod(mod(47,30),9),5),2)};
mat3 turn = mat3{vec3(0,1,0),vec3(-1,0,0),vec3(0,0,1)}*mat3{vec3(0,1,0),vec3(-1,0,0),vec3(0,0,1)};
mat3 back = transpose(mat3{vec3(1,2,3),vec3(4,5,6),vec3(7,8,9)});
vec3 v = TURN*TURN*TURN*TURN*TURN*TURN*vec3(1,2,3);
cpu void main() {
    print(one); print(two.b); print(list[0]); print(list[1]); print(list[2]); print(turn.x.x); print(back.x.y); print(v.x);
}""".replace("TURN", "mat3{vec3(0,1,0),vec3(-1,0,0),vec3(0,0,1)}")
        self.assertEqual(evaluate(source)[0], [1.5, 6, 0.25, 2, 1, -1, 4, -1])
        self.assertEqual(self.compute(launched(source)), ["1.5", "6", "0.25", "2", "1", "-1", "4", "-1"])

    def test_only_the_library_declares_instructions(self):
        with self.assertRaisesRegex(ValueError, "E0101  <source>:1:8  Expected cpu, got gpu"):
            analyze("extern gpu float sin(float x);\ncpu void main() {}")

    def test_a_program_can_have_functions_with_the_same_names(self):
        self.assertGreater(len(FUNCTIONS), 40)
        for path in sorted(tools.EXAMPLES.rglob("*.vg")):
            source = path.read_text(encoding="utf8")
            if "void main()" not in source:
                continue
            used = {w for p in (path.parent.glob("*.vg") if path.stem == "main" else [path])
                    for w in re.findall(r"[cg]pu \w+ (\w+)\(", p.read_text(encoding="utf8"))}
            extra = "\nstruct Mine { float x; };\n" + "\n".join(
                f"gpu int {name}(Mine x) {{ return 1; }}" for name in sorted(FUNCTIONS - used))
            with self.subTest(path):
                first, second = (products(s, source_path=path).shaders
                                 for s in (source, source + extra))
                self.assertEqual(first.keys(), second.keys())
                self.assertTrue(all(code(first[k]) == code(second[k]) for k in first))

    def test_the_library_keeps_its_own_functions(self):
        source = """gpu float sqrt(float x) { return 100; }
gpu float dot(vec3 a, vec3 b) { return 200; }
gpu float cos(float x) { return 300; }
Array<int> normalize(3);
cpu void main() {
    vec3 v = normalize(vec3(3,4,0));
    print(v.x); print(rotateY(vec3(1,0,0),180).x); print(sqrt(4)); print(dot(v,v)); print(normalize[2]);
}"""
        self.assertEqual(self.compute(launched(source)), ["0.6", "-1", "100", "200", "0"])

    @each({
        "print(atan(vec3(1),vec2(2)));": (
            3, r"No atan takes \(vec3, vec2\). There is atan\(f32\) at vg/lib/math.vg:\d+, atan"),
        "print(normalize(true));": (3, r"No dot takes \(bool, bool\).*\n  inside .*lib/math.vg:.*normalize\(\)"),
        "exclusive(k,&b);": (0, r"Expected i32, got f32.*\n  inside .*lib/streams.vg:.*exclusive\(\)"),
        "scatterAdd(k,b,&b);": (0, "scatterAdd expects.*keys.*one-dimensional"),
        "a[i] = dFdx(a[i]);": (1, "dFdx requires a fragment of a draw"),
        "a[i] = steep(a[i]);": (1, "steep requires a fragment of a draw"),
        "print(fwidth(1.0));": (3, "requires a fragment of a draw")})
    def test_an_error_names_the_call(self, call, place, message):
        lines = ["", "parallel for (int i : range(4))", "", ""]
        lines[place] = call
        source = """Array<float> a(4); Array<float> k(4); Array<int> b(4);
gpu float steep(float x) { float y = fwidth(x); return y*2; }
gpu void run() {
%s
%s
}
cpu void main() { run();
%s
}""" % (call if place == 0 else "parallel for (int i : range(4))", call if place == 1 else "" if place == 0 else
        "a[i] = 0;", call if place == 3 else "")
        line = {0: 4, 1: 5, 3: 8}[place]
        with self.assertRaisesRegex(ValueError, rf"(?s)^VG E0101  <source>:{line}:\d+ in .*" + message):
            analyze(source)

    def test_derivatives(self):
        source = """struct P { vec2 p; };
Mesh<P> screen = { {vec2(-1,-1)}, {vec2(3,-1)}, {vec2(-1,3)} };
gpu vec4 project(P v) { return vec4(v.p,0.5,1); }
gpu void draw(Image<vec4>& image, Depth& z) {
    parallel for (auto f : coverage(map(screen.vertices,project),screen.vertices,target(image,z)))
        f.emit(vec3(dFdx(f.p.x)*720, -dFdy(f.p.y)*540, fwidth(f.p).y*270));
}
cpu void main() { while (nextFrame()) { Image<vec4> image(vec4(0)); Depth z(1); draw(&image,&z); present(image); } }"""
        image, *_ = self.execute(source, frames=1)
        self.assertPixel(image[:4], (255, 0, 188, 255))


if __name__ == "__main__":
    unittest.main()
