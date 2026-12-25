"""Functions with one name: which one a call means, and what happens if none or two fit."""
import unittest

import demo
from .cases import each
from .gpu import GpuTest
from .reference import evaluate

FUNCTIONS = """struct A { float x; };
struct B { float x; };
gpu int one(int x) { return 1; }
gpu int one(float x) { return 2; }
gpu int one(vec3 x) { return 3; }
gpu int one(A x) { return 4; }
gpu int one(B x) { return 5; }
gpu int one(float x, float y) { return 6; }
gpu int one(int x, float y) { return 7; }
gpu int one(Array<int> x, int i) { return 8; }
gpu int one(Array<float> x, int i) { return 9; }
gpu auto one(auto x) { return 10; }
gpu auto one(auto x, auto y) { return 11; }
gpu int pair(int x, float y) { return 12; }
gpu int pair(float x, int y) { return 13; }
gpu float half(float x) { return x/2; }
gpu int linear(A x) { return 14; }
gpu int ortho(vec3 x, float y) { return 15; }
gpu float blend(float a, float b) { float c = a*10; return c+b; }
gpu vec3 blend(vec3 a, vec3 b) { return vec3(5); }
gpu auto blend(auto a, auto b) { return 7; }
float count = 0;
cpu float next() { count = count+1; return count; }
gpu auto twice(auto f, auto x) { return f(x)+f(x); }
"""
CALLS = {
    "one(1)": 1, "one(k)": 1, "one(-k)": 1, "one(1.0)": 2, "one(float(k))": 2, "one(vec3(1))": 3, "one(vec2(1))": 10,
    "one(A{1})": 4, "one(B{1})": 5, "one(vec4(k))": 10, "one(1.0,2.0)": 6, "one(k,2.0)": 7,
    "one(1.0,k)": 6, "one(ints,0)": 8, "one(floats,k)": 9, "one(vec3(1),k)": 11, "one(A{1},B{2})": 11,
    "pair(k,1.0)": 12, "pair(1.0,k)": 13, "linear(A{1})": 14, "int(linear(vec3(1)).x)": 1,
    "ortho(vec3(1),k)": 15, "twice(one,k)": 2, "twice(one,1.0)": 4, "twice(one,vec3(1))": 6, "twice(one,A{1})": 8,
    "twice(one,vec2(1))": 20, "blend(1,2)": 12, "blend(vec2(1),vec2(2,3)).y": 13, "blend(vec3(1),vec3(2)).x": 5,
    "blend(vec3(1),k).z": 11, "blend(k,vec4(1,2,3,4)).w": 14, "blend(vec2(1),vec3(1))": 7, "blend(A{1},1)": 7,
    "blend(vec2(next(),0),next()).y": 2, "count": 2, "twice(half,vec2(4,6)).y": 6}
ERRORS = {
    "pair(k,k)": r"This call equally means pair\(i32, f32\) at \S+:14 and pair\(f32, i32\) at \S+:15",
    "pair(1.0,2.0)": r"No pair takes \(f32, f32\). There is pair\(i32, f32\) at \S+:14, pair\(f32, i32\) at",
    "one(k,k)": r"one\(f32, f32\) at \S+:8 and one\(i32, f32\) at \S+:9", 
    "one()": r"No one takes \(\)", "one(k,k,k)": r"No one takes \(i32, i32, i32\)",
    "half(vec2(1),1)": r"No half takes|Wrong argument count for half", 
    "linear(B{1})": r"No linear takes \(B\). There is linear\(A\) at \S+:17, linear\(f32\) at graphics.vg:\d+",
    "one({1})": "The type of this list is not clear"}

OPERATORS = """struct Dual { float v; float d; };
gpu Dual operator+(Dual a, Dual b) { return Dual{a.v+b.v, a.d+b.d}; }
gpu Dual operator*(Dual a, Dual b) { return Dual{a.v*b.v, a.v*b.d+a.d*b.v}; }
gpu Dual operator*(float a, Dual b) { return Dual{a*b.v, a*b.d}; }
gpu Dual operator-(Dual a) { return -1*a; }
gpu Dual operator-(Dual a, Dual b) { return a + -b; }
gpu auto operator/(Dual a, auto b) { return (1.0/b)*a; }
Array<Dual> duals(4); Array<vec3> turned(4);
gpu void run(mat3 m) {
    parallel for (int i : range(4)) {
        Dual x = {float(i), 1};
        x *= x;
        x += 3*x - x/2;
        duals[i] = -(x*x);
        mat3 t = tangentFrame(normalize(vec3(i,1,1-i)));
        turned[i] = m*(transpose(t)*t*vec3(1,2,3));
    }
}
cpu void main() {
    mat3 m = {vec3(0,1,0), vec3(-1,0,0), vec3(0,0,2)};
    run(m);
    m = m*m;
    vec3 column = m*vec3(1,2,3);
    Dual two = duals[2]-duals[1];
    print(column.x); print(column.y); print(column.z); print(two.v); print(two.d);
    for (int i=0; i<4; ++i) { print(turned[i].x); print(turned[i].y); print(turned[i].z); }
}"""

USES = """struct Own {{ float x; }}; struct Corner {{ vec2 p; }}; {}
Mesh<Corner> tri = {{ {{vec2(-1,-1)}}, {{vec2(3,-1)}}, {{vec2(-1,3)}} }};
gpu bool odd(int x) {{ return x%2 == 1; }}
gpu vec4 put(Corner c) {{ return vec4(c.p,0.5,1); }}
gpu vec4 moved(Corner c, vec2 o) {{ return vec4(c.p+o,0.5,1); }}
gpu void go(Images<float> m, Image<float> im, Array<int> a, Array<int>& r) {{ {gpu} }}
gpu void paint(Image<vec4>& c, Array<vec2> at) {{ parallel for (auto f : rasterize({draw},target(c))) f.emit(vec4(1)); }}
gpu void spread(Image<vec4>& c, Array<vec2> at) {{
    parallel for (auto f : coverage(map(tri.vertices,moved,instance(at)),tri.vertices,target(c))) f.emit(vec4(1));
}}
cpu void main() {{
    Images<float> m(6,4,4); Image<float> im(4,4); Array<int> a(16); Array<int> r(16); go(m,im,a,&r);
    Image<vec4> c(4,4); Array<vec2> at(2); paint(&c,at); spread(&c,at); Array<Corner> v(3); {cpu}
}}"""
LANGUAGE = {
    "sample": ({"gpu": "parallel for (int i : range(1)) r[i] = int(sample(m[1],vec2(0.5),0)+sample(im,vec2(0.5),0));"},),
    "tile": ({"gpu": "parallel for (int i : range(1)) r[i] = int(tile(m[1],vec2(0.5),0));"},),
    "cube": ({"gpu": "parallel for (int i : range(1)) r[i] = int(cube(m,vec3(1,0,0),0));"},),
    "sum": ({"gpu": "int s = sum(a);"},), "max": ({"gpu": "int s = max(a);"},), "dot": ({"gpu": "int s = dot(a,a);"},),
    "scan": ({"gpu": "r = scan(a);"},), "filter": ({"gpu": "Array<int> k = filter(a,odd);"},),
    "map": ({"gpu": "r = map(a,abs);"},), "reshape": ({"cpu": "Array<int,2> z = reshape(a,2,8);"},),
    "flatten": ({"cpu": "Array<int,2> q(2,8); Array<int> z = flatten(q);"},), "mesh": ({"cpu": "Mesh<Corner> z = mesh(v);"},),
    "mipmaps": ({"cpu": "Image<float> z = mipmaps(im);"},), "front": ({"draw": "front(tri),put"},),
    "back": ({"draw": "back(tri),put"},), "coverage": ({},), "instance": ({},), "rasterize": ({},)}


def program(values):
    prints = "".join(f"    print({x});\n" for x in values)
    return FUNCTIONS + f"cpu void main() {{\n    int k=1; Array<int> ints(1); Array<float> floats(1);\n{prints}}}"


class OverloadTest(GpuTest):
    def test_the_closest_function_counts(self):
        source = program(CALLS).replace("print(int(linear(vec3(1)).x));", "print(1);")
        self.assertEqual(evaluate(source), ([*CALLS.values()], None))
        self.assertEqual(list(map(float, self.compute(program(CALLS)))), [*CALLS.values()])

    @each({call: (error,) for call, error in ERRORS.items()})
    def test_error(self, call, error):
        with self.assertRaisesRegex(ValueError, "E0101  <source>:.*" + error):
            demo.analyze(program([call]))

    def test_an_image_that_a_call_creates(self):
        """Its name is still unknown when the arguments decide which function is meant."""
        path = demo.EXAMPLES/"live.vg"
        source = path.read_text(encoding="utf8") + "\nstruct A { float x; }; gpu int shadowTest(A x) { return 1; }"
        self.assertEqual(demo.parse(source, source_path=path).images["shadow"], "depth")

    def test_operators(self):
        """x+3x-x/2 is 3.5x, and here x is the square of i with its derivative."""
        expected = [-1, -2, 12, 12.25*(1 - 16), 12.25*(4 - 32), *[-2, 1, 6]*4]
        for results in (evaluate(OPERATORS)[0], map(float, self.compute(OPERATORS))):
            for result, value in zip(results, expected, strict=True):
                self.assertAlmostEqual(result, value, delta=1e-4)

    @each({
        "gpu A operator+(A a, A b) { return a; }\ncpu void main() { A a = {1}; A b = a*a; }":
            (2, r"No operator\* takes \(A, A\). There is .*operator\*\(mat3, vec3\) at math.vg"),
        "\ncpu void main() { A a = {1}; A b = a+a; }": (2, r"Invalid operands of \+"),
        "\ncpu void main() { A a = {1}; A b = -a; }": (2, "Expected number|No operator-"),
        "\ncpu void main() { mat4 a = mat4(vec4(1),vec4(1),vec4(1),vec4(1)); vec3 b = a*vec3(1); }": (2, r"No operator\* takes \(mat4, vec3\)"),
        "gpu float operator+(float a, float b) { return 1; }": (1, "at least one of them a struct"),
        "gpu A operator+(A a) { return a; }": (1, "expects a GPU function of two operands"),
        "gpu A operator-(A a, A b, A c) { return a; }": (1, "expects a GPU function of two operands"),
        "cpu A operator-(A a) { return a; }": (1, "expects a GPU function"),
        "gpu A operator%(A a, A b) { return a; }": (1, r"Expected \(, got %")})
    def test_operator_error(self, source, line, message):
        with self.assertRaisesRegex(ValueError, f"E0101  <source>:{line}:.*" + message):
            demo.analyze("struct A { float x; }; " + source)

    def test_records_of_the_library(self):
        """A program may give their names to anything of its own."""
        for own in ("struct mat3 { float a; float b; };", "gpu mat3 mat3(vec3 x) { return mat3{x,x,x}; }",
                    "vec3 mat3 = vec3(1);", "Array<int> mat3(3);"):
            body = "print((tangentFrame(vec3(0,0,1))*vec3(1,2,3)).y);"
            with self.subTest(own):
                self.assertEqual(self.compute(f"{own}\ncpu void main() {{ {body} }}"), ["2"])
                self.assertEqual(self.compute(f"cpu void main() {{ {body} }}\n{own}"), ["2"])

    def test_the_language_has_the_name_too(self):
        source = """struct A { float x; }; gpu int max(A a) { return 1; } Array<int> a = {3,5,4};
gpu int largest(Array<int> x) { return max(x); }
cpu void main() { print(largest(a)); print(max(A{1})); }"""
        self.assertEqual(evaluate(source), ([5, 1], None))
        self.assertEqual(self.compute(source), ["5", "1"])

    @each({
        "fil(&a);": ("E0101 .*Unknown function fil",),
        "two(&a);": (r"E0101 .*No two takes \(Array<f32>\). There is two\(Array<vec2>\) at \S+:2, two\(Array<i32>\) at",),
        "one(&a);": ("E0101 .*Expected Array<i32>, got Array<f32>",),
        "one(&b,&b);": ("E0101 .*Wrong argument count for one",),
        "one(b);": ("E0103 .*one: pass &x for parameter x",),
        "sum(&a);": (r"E0101 .*No sum takes \(Array<f32>\). There is sum\(Array<i32>\) at \S+:4. "
                    "In the language: sum over an array requires a GPU function",),
        "Array<int,2> c = reshape(&b,2,2);": ("E0103 .*Unexpected writable argument",)})
    def test_writable_argument(self, call, message):
        """The mark hides neither an unknown function nor one that does not fit."""
        functions = "".join(f"gpu void {name}({kind}& x) {{ parallel for (int i : range(1)) x[i] = {kind[6:-1]}(1); }}\n"
                            for name, kind in (("one", "Array<int>"), ("two", "Array<vec2>"), ("two", "Array<int>"),
                                               ("sum", "Array<int>")))
        with self.assertRaisesRegex(ValueError, message):
            demo.analyze(functions + f"cpu void main() {{ Array<float> a(4); Array<int> b(4); {call} }}")

    @each(LANGUAGE)
    def test_the_language_comes_last(self, name, use):
        """Another function of the program with this name, which does not fit, changes nothing."""
        for own in ("gpu int {}() {{ return 3; }}", "gpu int {}(Own x) {{ return 3; }}",
                    "gpu void {}(Array<vec3>& x) {{ parallel for (int i : range(x.length())) x[i] = vec3(1); }}"):
            with self.subTest(own):
                demo.analyze(USES.format(own.format(name), **{"gpu": "r = a;", "cpu": "", "draw": "tri,put"} | use))

    def test_duplicates(self):
        first = "gpu int f(int x) { return x; }\n"
        for second in (first, "gpu float f(int y) { return 1; }", "cpu int f(float x) { return 1; }",
                       "extern cpu int f(float x);", "int f = 1;", "struct f { int x; };"):
            for source in (first + second, second + first):
                with self.subTest(source), self.assertRaisesRegex(ValueError, "E0101 .*Duplicate declaration f"):
                    demo.analyze(source + "cpu void main() { print(f(1)); }")


if __name__ == "__main__":
    unittest.main()
