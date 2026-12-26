"""Functions with the same name: which one a call selects, and the errors if none or two fit."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import launched
from .gpu import GpuTest
from .programs import analyze, parse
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
    "half(vec2(1),1)": r"No half takes \(vec2, i32\). There is half\(f32\)",
    "linear(B{1})": r"No linear takes \(B\). There is linear\(A\) at \S+:17, linear\(f32\) at vg/lib/graphics.vg:\d+",
    "dot(vec2(1,2),3.0).x": r"No dot takes \(vec2, f32\)", "dot(3,vec3(1)).x": r"No dot takes \(i32, vec3\)",
    "mix(vec2(1),vec3(3),0.5).x": r"No mix takes \(vec2, vec3, f32\). There is mix\(f32, f32, f32\) at vg/lib/math.vg",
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
    return launched(FUNCTIONS + f"cpu void main() {{\n    int k=1; Array<int> ints(1); Array<float> floats(1);\n{prints}}}")


class OverloadTest(GpuTest):
    def test_the_closest_function_counts(self):
        source = program(CALLS).replace("print(int(linear(vec3(1)).x));", "print(1);")
        self.assertEqual(evaluate(source), ([*CALLS.values()], None))
        self.assertEqual(list(map(float, self.compute(program(CALLS)))), [*CALLS.values()])

    @each({
        "same types": ("cpu float mix(float a, float b, float t) { return 100; } gpu float g(float x) { return mix(1,2,x); }",
                       "print(g(0.5));", "mix"),
        "auto function of the library": ("cpu float length(vec2 v) { return 7; } gpu float g(vec2 v) { return length(v); }",
                                         "print(g(vec2(1)));", "length"),
        "in map": ("cpu int abs(int x) { return 7; } Array<int> a(2); gpu void g() { a = map(a,abs); }",
                   "g(); print(a[0]);", "abs"),
        "through an auto function": ("cpu float abs(float x) { return 7; } gpu auto g(auto f, auto x) { return f(x); }",
                                     "print(g(abs,1.0));", "abs"),
        "language function": ("cpu int max(Array<int> a) { return 7; } gpu int g(Array<int> a) { return max(a); }",
                              "Array<int> a(2); print(g(a));", "max")})
    def test_gpu_code_never_steps_aside_for_the_library(self, _, functions, body, name):
        """Only the types select the function. If they select a CPU function, a call in GPU code is an error."""
        source = f"{functions} cpu void main() {{ {body} }}"
        with self.assertRaisesRegex(ValueError, f"E0101  <source>:1:.* in g.*  {name} requires the CPU"):
            parse(source)
        self.assertEqual(evaluate(source), ([], "E0101"))

    def test_other_types_reach_the_library(self):
        source = """cpu int max(int a, vec2 b) { return 7; }
gpu int g(int x) { return max(x,3); } Array<int> r(1);
gpu void go() { parallel for (int i : range(1)) r[i] = g(5); }
cpu void main() { go(); print(r[0]); print(g(4)); print(max(1,vec2(1))); }"""
        self.assertEqual(evaluate(source), ([5, 4, 7], None))
        self.assertEqual(self.compute(source), ["5", "4", "7"])

    @each({
        "a record chooses the element": ("""struct Key { int at; };
gpu int same(int x, int n) { return x == n ? 1 : 0; }
gpu int find(Array<int> a, int n) { return sum(map(a,same,n)); }
gpu int find(Array<int> a, Key k) { return a[k.at]; }
gpu int f(int i) { return find(a,Key{i})+1; }""", [4, 2, 4, 2]),
        "the library has an entry of this name": ("""gpu int exclusive(int a, int b) { return a-b; }
gpu int find(Array<int> a, int n) { return max(a); }
gpu int f(int i) { return exclusive(a[i],1); }""", [2, 0, 2, 3]),
        "a stream behind auto": ("""gpu auto total(auto x) { return sum(x); }
gpu int inner(Array<int> a, int n) { int s = total(a); return s; }
gpu int find(Array<int> a, int n) { return inner(a,n); }
gpu int f(int i) { return a[i]*2; }""", [6, 2, 6, 7]),
        "a scalar global first": ("""int last = 0;
gpu int find(Array<int> a, int n) { last = n; return sum(a); }
gpu int f(int i) { return a[i]; }""", [3, 1, 3, 7])})
    def test_typed_calls_tell_what_a_launch_is(self, _, functions, expected):
        source = f"""Array<int> a = {{3,1,3}}; Array<int> r(3);
{functions}
gpu void go() {{ parallel for (int i : range(3)) r[i] = f(i); }}
cpu void main() {{ go(); print(r[0]); print(r[1]); print(f(2)); print(find(a,3)); }}"""
        self.assertEqual(evaluate(source), (expected, None))
        self.assertEqual(self.compute(source), [*map(str, expected)])

    def test_a_chain_of_launches(self):
        """Each function is tried once, however many of them call each other."""
        steps = "".join(f"gpu int f{i}(Array<int> a) {{ int x = f{i+1}(a); return x+1; }}\n" for i in range(24))
        source = f"{steps}gpu int f24(Array<int> a) {{ return sum(a); }}\ncpu void main() {{ print(f0({{1,2}})); }}"
        self.assertEqual(self.compute(source), ["27"])

    def test_a_launch_that_returns_an_int(self):
        source = """Array<int> a = {3,1,2,5}; float t = 0;
gpu int s(Array<int> x) { return sum(x); }
gpu float half(Array<int> x) { float y = s(x); return y/2; }
gpu void go() { t = s(a); }
cpu void main() { go(); print(t); print(half(a)); }"""
        self.assertEqual(self.compute(source), ["11", "5.5"])

    def test_a_long_chain(self):
        """The callers come first in the source, so the compiler reaches each function before the one that it calls."""
        steps = "".join(f"gpu int f{i}(int x) {{ return f{i+1}(x+1); }}\n" for i in range(100))
        source = (f"{steps}gpu int f100(int x) {{ return x; }}\nArray<int> r(1);\n"
                  "gpu void go() { parallel for (int i : range(1)) r[i] = f0(i); }\ncpu void main() { go(); print(r[0]); }")
        self.assertEqual(self.compute(source), ["100"])

    @each({call: (error,) for call, error in ERRORS.items()})
    def test_error(self, call, error):
        with self.assertRaisesRegex(ValueError, "E0101  <source>:.*" + error):
            analyze(program([call]))

    def test_operators(self):
        """x+3x-x/2 is 3.5x, and here x is the square of i with its derivative."""
        expected = [-1, -2, 12, 12.25*(1 - 16), 12.25*(4 - 32), *[-2, 1, 6]*4]
        for results in (evaluate(OPERATORS)[0], map(float, self.compute(OPERATORS))):
            for result, value in zip(results, expected, strict=True):
                self.assertAlmostEqual(result, value, delta=1e-4)

    @each({
        "gpu A operator+(A a, A b) { return a; }\ncpu void main() { A a = {1}; A b = a*a; }":
            (2, r"No operator\* takes \(A, A\). There is .*operator\*\(mat3, vec3\) at vg/lib/math.vg"),
        "\ncpu void main() { A a = {1}; A b = a+a; }": (2, r"Invalid operands of \+"),
        "\ncpu void main() { A a = {1}; A b = -a; }": (2, "Expected number|No operator-"),
        "\ncpu void main() { mat4 a = mat4(vec4(1),vec4(1),vec4(1),vec4(1)); vec3 b = a*vec3(1); }": (2, r"No operator\* takes \(mat4, vec3\)"),
        "gpu float operator+(float a, float b) { return 1; }": (1, "at least one of them a struct"),
        "gpu A operator+(A a) { return a; }": (1, "expects a GPU function of two operands"),
        "gpu A operator-(A a, A b, A c) { return a; }": (1, "expects a GPU function of two operands"),
        "cpu A operator-(A a) { return a; }": (1, "expects a GPU function"),
        "gpu void operator+(A a, A b) { parallel for (int i : range(1)) { } }": (1, r"operator\+ needs a result"),
        "gpu A operator%(A a, A b) { return a; }": (1, r"Expected \(, got %")})
    def test_operator_error(self, source, line, message):
        with self.assertRaisesRegex(ValueError, f"E0101  <source>:{line}:.*" + message):
            analyze("struct A { float x; }; " + source)

    def test_records_of_the_library(self):
        """A program can use the names of library records for its own declarations."""
        for own in ("struct mat3 { float a; float b; };", "gpu mat3 mat3(vec3 x) { return mat3{x,x,x}; }",
                    "vec3 mat3 = vec3(1);", "Array<int> mat3(3);"):
            body = "print((tangentFrame(vec3(0,0,1))*vec3(1,2,3)).y);"
            with self.subTest(own):
                self.assertEqual(self.compute(launched(f"{own}\ncpu void main() {{ {body} }}")), ["2"])
                self.assertEqual(self.compute(launched(f"cpu void main() {{ {body} }}\n{own}")), ["2"])

    def test_the_order_of_the_imports_does_not_matter(self):
        library = f'import "{(tools.HERE/"lib/system.vg").as_posix()}";'
        for own, body, expected in (
            ("cpu int parseInt(int x) { return 1; } cpu int parseInt(float x) { return 2; }",
             'print(parseInt(5)); print(parseInt("7"));', ["1", "7"]),
            ('cpu string platform() { return "mine"; }', "print(platform());", ["mine"]),
            ("Array<int> platform = {3};", "print(platform[0]);", ["3"]),
        ):
            for imports in ['import "own.vg";', library], [library, 'import "own.vg";']:
                with self.subTest(own, imports=imports), tempfile.TemporaryDirectory() as folder:
                    (Path(folder) / "own.vg").write_text(own)
                    source = Path(folder) / "app.vg"
                    source.write_text("\n".join(imports) + "\ncpu void main() { " + body + " }")
                    result = subprocess.run([tools.VG, "run", source, "--target", "native", "--out", Path(folder) / "out"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.stdout.splitlines()[:len(expected)], expected, result.stderr)

    def test_the_language_has_the_name_too(self):
        source = """struct A { float x; }; gpu int max(A a) { return 1; } Array<int> a = {3,5,4};
gpu int largest(Array<int> x) { return max(x); }
cpu void main() { print(largest(a)); print(max(A{1})); }"""
        self.assertEqual(evaluate(source), ([5, 1], None))
        self.assertEqual(self.compute(source), ["5", "1"])

    @each({
        "fil(&a);": ("E0101 .*Unknown function fil",),
        "two(&a);": (r"E0101 .*No two takes \(Array<f32>\). There is two\(Array<vec2>\) at \S+:2, two\(Array<i32>\) at",),
        "one(&a);": (r"E0101 .*No one takes \(Array<f32>\). There is one\(Array<i32>\)",),
        "one(&b,&b);": (r"E0101 .*No one takes \(Array<i32>, Array<i32>\)",),
        "one(b);": ("E0103 .*one: pass &x for parameter x",),
        "sum(&a);": (r"E0101 .*No sum takes \(Array<f32>\). There is sum\(Array<i32>\) at \S+:4. "
                    "In the language: sum over an array requires a GPU function",),
        "Array<int,2> c = reshape(&b,2,2);": ("E0103 .*Unexpected writable argument",)})
    def test_writable_argument(self, call, message):
        """With & at an argument, an unknown function and one that does not fit are still reported."""
        functions = "".join(f"gpu void {name}({kind}& x) {{ parallel for (int i : range(1)) x[i] = {kind[6:-1]}(1); }}\n"
                            for name, kind in (("one", "Array<int>"), ("two", "Array<vec2>"), ("two", "Array<int>"),
                                               ("sum", "Array<int>")))
        with self.assertRaisesRegex(ValueError, message):
            analyze(functions + f"cpu void main() {{ Array<float> a(4); Array<int> b(4); {call} }}")

    @each(LANGUAGE)
    def test_the_language_comes_last(self, name, use):
        """A function of the program with this name that does not fit the call does not hide the built-in one."""
        for own in ("gpu int {}() {{ return 3; }}", "gpu int {}(Own x) {{ return 3; }}",
                    "gpu void {}(Array<vec3>& x) {{ parallel for (int i : range(x.length())) x[i] = vec3(1); }}"):
            with self.subTest(own):
                analyze(USES.format(own.format(name), **{"gpu": "r = a;", "cpu": "", "draw": "tri,put"} | use))

    def test_duplicates(self):
        first = "gpu int f(int x) { return x; }\n"
        for second in (first, "gpu float f(int y) { return 1; }", "cpu int f(float x) { return 1; }",
                       "extern cpu int f(float x);", "int f = 1;", "struct f { int x; };"):
            for source in (first + second, second + first):
                with self.subTest(source), self.assertRaisesRegex(ValueError, "E0101 .*Duplicate declaration f"):
                    analyze(source + "cpu void main() { print(f(1)); }")


if __name__ == "__main__":
    unittest.main()
