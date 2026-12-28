"""A check applies only to iterations that access the element. Only proven overwrites discard old contents."""
import subprocess
import unittest

from .cases import each
from .gpu import GpuTest
from .programs import parse, products
from .reference import evaluate
from .shaders import calls, opcodes


CROP = """
Array<int> src(4);
Array<int> dst(2);
gpu void crop() {
    parallel for (int i : range(4)) {
        if (i < dst.length()) dst[i] = src[i] + 3;
    }
}
cpu void main() { src[1] = 8; crop(); print(dst[1]); }
"""

STEP = """
Array<int> data(4);
Array<int> other(4);
gpu void step(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) { BODY }
}
cpu void main() {
    data[3] = 91;
    step(data, &other);
    print(other[0]);
}
"""

HEAT = """
Array<int> a(257);
Array<int> b(257);
gpu void step(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(src.length())) {
        int left = i > 0 ? src[i-1] : 0;
        int right = i+1 < src.length() ? src[i+1] : 0;
        dst[i] = (left + 2 * src[i] + right) / 4;
    }
}
cpu void main() {
    a[0]=4096; a[128]=65536; b[0]=999;
    for (int k=0; k<6; ++k) {
        step(a,&b);
        if (k==2) b[256]=1024;
        step(b,&a);
    }
    for (int i=0; i<a.length(); ++i) print(a[i]);
}
"""

HELPERS = """
Array<int> a(65);
Array<int> b(65);
gpu int at(Array<int> x, int i) { int v = i+1 < x.length() ? x[i+1] : 0; return v*2 + x[i]; }
gpu int both(Array<int> x, int i) { int l = at(x,i); int r = i > 0 ? at(x,i-1) : 0; return l*100 + r; }
gpu void run(Array<int> x, Array<int>& y) {
    parallel for (int i : range(x.length())) { int v = 1; y[i] = both(x,i) + v; }
}
gpu void shifted(Array<int> x, Array<int>& y, int k) {
    parallel for (int i : range(x.length())) { y[i] = i % 2 == 0 ? at(x,i+k) : 0; }
}
cpu void main() {
    for (int i = 0; i < 65; ++i) a[i] = i*i;
    run(a,&b);
    print(b[0]); print(b[64]);
    shifted(a,&b,0);
    print(b[64]);
    shifted(a,&b,1);
    print(b[0]);
}
"""

NESTED = """
Array<int> a(4); Array<int> b(4); Array<int,2> c(4,4);
gpu void run(Images<float> m) { parallel for (int i : range(4)) { BODY } }
cpu void main() { Images<float> m(4,1,1); run(m); }
"""


class AccessTest(unittest.TestCase):
    def test_conditional_extent(self):
        for fuse in (True, False):
            for index in ("i", "i+0"):
                products(CROP.replace("dst[i]", f"dst[{index}]"), fuse=fuse)
            for target in ("vulkan", "native"):  # The error comes before code generation.
                with self.assertRaisesRegex(ValueError, "exceeds dst"):
                    parse(CROP.replace("if (i < dst.length()) ", ""), fuse=fuse, target=target)

    @each({"load": ("a[i] = DEEP;",), "store": ("a[DEEP] = i;",), "update": ("a[DEEP] += i;",),
           "axes": ("c[DEEP,DEEP] = i;",), "layer": ("a[i] = int(m[DEEP][0,0]);",),
           "loop": ("for (int j=0; j<DEEP; ++j) a[i] = j;",)})
    def test_nested_subscripts_do_not_double(self, _, body):
        """A check and its access evaluate the subscript once, so the number of checks grows linearly with depth."""
        def checks(levels):
            subscript = "i"
            for _ in range(levels):
                subscript = f"b[({subscript}+1)%4]"
            shaders = products(NESTED.replace("BODY", body.replace("DEEP", subscript))).shaders
            return opcodes(shaders["0.comp"]).count("FunctionCall")

        few, some, many = map(checks, (2, 4, 6))
        self.assertGreater(some, few)
        self.assertEqual(many - some, some - few)

    @each({"sum": ("@+@",), "difference": ("3*@-@",), "product": ("@*@",), "products of sums": ("(@+1)*(@+2)",),
           "minimum": ("min(@,@+1)",), "nested minimum": ("min(i,@)",), "limits": ("max(0,min(1,@))",),
           "equal operands": ("min(@,@)",), "limits of itself": ("min(@,max(@,1))",),
           "choice": ("@>1 ? @ : @+1",), "remainder": ("(@+@)%7+1",)})
    def test_definitions_do_not_double(self, _, value):
        """The compiler analyses each local variable once, however often the next one uses it."""
        chain = "".join(f" int x{k+1} = {value.replace('@', f'x{k}')};" for k in range(60))
        for count, start in (("2", "a[i]"), ("2", "i"), ("p.length()+q.length()+r.length()+s.length()", "i")):
            for use in ("b[i] = a[x60];", "b[x60] = i;", "for (int j=0; j<x60; ++j) b[(i+j)%2] = j;"):
                products(f"""Array<int> a(2); Array<int> b(2);
gpu void go(Array<int> p, Array<int> q, Array<int> r, Array<int> s) {{
    parallel for (int i : range({count})) {{ int x0 = {start};{chain} {use} }}
}}
cpu void main() {{ go(a,a,a,a); print(b[0]); }}""")

    def test_calls_do_not_double(self):
        calls = "".join(f"gpu int f{k+1}(int x) {{ return f{k}(x) + f{k}(x); }}\n" for k in range(40))
        products(f"""Array<int> b(2);
gpu int f0(int x) {{ return x + 1; }}
{calls}gpu void go() {{ parallel for (int i : range(2)) {{ b[i] = f40(i); }} }}
cpu void main() {{ go(); print(b[0]); }}""")

    @each({"and": ("@ && @",), "or": ("@ || @",), "not": ("!(@ && @)",), "choice": ("@ ? @ : false",)})
    def test_conditions_do_not_double(self, _, value):
        chain = "bool t0 = i > 0;" + "".join(f" bool t{k+1} = {value.replace('@', f't{k}')};" for k in range(60))
        products(f"""Array<int> a(2); Array<int> b(2);
gpu void go() {{ parallel for (int i : range(2)) {{ {chain} if (t60) b[i] = a[i-1]; }} }}
cpu void main() {{ go(); print(b[0]); }}""")

    def test_snapshot_of_cross_lane_reads(self):
        for expr in ("data[3-i]", "data[data.length()-1-i]", "data[0]", "i>0 ? data[i-1] : 0",
                     "i<data.length()-1 ? data[i+1] : 0", "i<3 ? data[i+1] : 0"):
            code = f"""
Array<int> data(4);
gpu void update() {{ parallel for (int i:range(4)) {{ data[i]={expr}; }} }}
cpu void main() {{ update(); }}
"""
            with self.subTest(expr=expr):
                self.assertIn("vgNext_data", parse(code).plan[0].versions)

    def test_helpers_use_the_range_of_the_loop(self):
        shaders = products(HELPERS).shaders
        self.assertEqual(calls(shaders["0.comp"]), [])
        self.assertEqual(set(calls(shaders["1.comp"])), {"vgReport"})

    @each({"after the limit": ("if (j <= 2 && j >= 0 && j != 2) b[i] = a[j];",),
           "before the limit": ("if (j != 2 && j <= 2 && j >= 0) b[i] = a[j];",),
           "nested": ("if (j != 2) { if (j >= 0 && j <= 3 && j != 3) b[i] = a[j]; }",),
           "twice": ("bool open = j != 2; bool inside = open && j >= 0 && j <= 2; if (inside && open) b[i] = a[j];",)})
    def test_unequal_makes_a_limit_stricter(self, _, body):
        shaders = products(f"""Array<int> a(2); Array<int> b(2);
gpu void go() {{ parallel for (int i : range(2)) {{ int j = b[i]; {body} }} }}
cpu void main() {{ go(); }}""").shaders
        self.assertEqual(calls(shaders["0.comp"]), [])

    def test_excluded_endpoints(self):
        def checks(values):
            tests = " && ".join(f"j != {k} && {k} != j" for k in values)
            shaders = products(f"""Array<int> a(2); Array<int> b(2);
gpu void go() {{ parallel for (int i : range(2)) {{
    int j = b[i];
    if ({tests} && j >= 0 && j <= 9) b[i] = a[j-8];
}} }}
cpu void main() {{ go(); }}""").shaders
            return calls(shaders["0.comp"])

        self.assertEqual(checks(range(8)), [])
        self.assertEqual(checks(reversed(range(8))), [])
        self.assertEqual(checks([0, 1, 2, 4, 5, 6, 7]), ["vgReport"])

    def test_single_active_lane(self):
        code = """
Array<int> a(4);
gpu void update() { parallel for (int i:range(4)) { if (i<1) a[i]=a[i+1]; } }
cpu void main() { update(); }
"""
        parse(code)
        parse(code.replace("i<1", "i<2"))
        mirror = code.replace("if (i<1) a[i]=a[i+1]", "a[i]=a[3-i]")
        parse(mirror.replace("range(4)", "range(2)"))
        parse(mirror.replace("range(4)", "range(3)"))


class AccessGpuTest(GpuTest):
    def test_empty_runtime_domain(self):
        code = """
Array<int> a(1);
gpu void update(int n) { parallel for (int i:range(n)) { a[1]=i; } }
cpu void main() { update(0); print(a[0]); }
"""
        self.assertEqual(self.run_program(code)[0], [0])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(code.replace("update(0)", "update(1)"))
        self.assertIn("out of bounds", error.exception.stdout)

    def test_guarded_load_and_store(self):
        by_arg = CROP.replace("crop()", "crop(int n)", 1).replace("range(4)", "range(n)").replace(
            "crop();", "crop(0); crop(4);")
        for code in (CROP, by_arg):
            for index in ("i", "i+0"):
                self.assertEqual(self.run_program(code.replace("dst[i]", f"dst[{index}]"))[0], [11])
        select = CROP.replace("if (i < dst.length()) dst[i] = src[i] + 3;",
                              "src[i] = i < dst.length() ? dst[i] : 17;").replace("print(dst[1])", "print(src[3])")
        self.assertEqual(self.run_program(select)[0], [17])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(CROP.replace("i < dst.length()", "i > 0"))
        self.assertIn("out of bounds", error.exception.stdout)

    def test_guarded_dynamic_array(self):
        code = """
Array<int> input(4);
Array<int> selected;
Array<int> dst(2);
gpu bool keep(int x) {return x>0;}
gpu void choose() {selected=filter(input,keep);}
gpu void crop(Array<int> src, Array<int>& out) {
    parallel for (int i:range(src.length())) { if (i<out.length()) out[i]=src[i]; }
}
gpu void readBack() {
    parallel for (int i:range(4)) {input[i] = i<selected.length() ? selected[i] : 0;}
}
cpu void main() {
    choose(); crop(selected,&dst);
    input[0]=3; input[1]=5; input[2]=7; choose();
    crop(selected,&dst); readBack();
    print(dst[1]); print(input[2]); print(input[3]);
}
"""
        values, stats = self.run_program(code)
        self.assertEqual(values, [5, 7, 0])
        self.assertEqual(stats["host_reads"], 3)

    def test_parameter_aliases(self):
        for expr in ("src[3-i]", "i>0 ? src[i-1] : 0", "src[src.length()-1-i]"):
            src = STEP.replace("BODY", f"dst[i] = {expr} + 1;")
            self.assertEqual(self.run_program(src)[0], [1 if "?" in expr else 92])
            same = src.replace("step(data, &other)", "step(data, &data)").replace("print(other", "print(data")
            self.assertEqual(self.run_program(same)[0], [1 if "?" in expr else 92])
        # A single iteration is safe even if both arguments name the same storage.
        one = STEP.replace("BODY", "dst[i]=src[src.length()-1-i]+1;")
        one = one.replace("data(4)", "data(1)").replace("data[3]", "data[0]").replace(
            "step(data, &other)", "step(data, &data)").replace("print(other", "print(data")
        self.assertEqual(self.run_program(one)[0], [92])

    def test_runtime_duplicate_write(self):
        code = """
Array<int> a(2);
gpu void set(int n) {parallel for (int i:range(n)) {a[0]=i;}}
cpu void main(){set(1); print(a[0]);}
"""
        self.assertIn("vg_conflict", products(code).host)
        self.assertEqual(self.run_program(code)[0], [0])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_program(code.replace("set(1)", "set(2)"))
        self.assertIn("conflict", error.exception.stdout)

    def test_overwrite_and_partial_updates(self):
        src = """
Array<int> a(65536);
gpu void update() { parallel for (int i:range(a.length())) { BODY } }
cpu void main() {a[65535]=91; update(); print(a[65535]);}
"""
        for body, last in (("a[i]=i+1;", 65536), ("a[i+0]=i+1;", 65536),
                           ("if (i<1) a[i]=i+1;", 91), ("a[i]+=1;", 92)):
            vals, stats = self.run_program(src.replace("BODY", body))
            self.assertEqual(vals, [last])
            if last == 65536:
                self.assertEqual((stats["zero_bytes"], stats["upload_bytes"]), (0, 0))
        for n in (0, 1):
            code = src.replace("a.length()", str(n)).replace("BODY", "a[i]=i+1;")
            self.assertEqual(self.run_program(code)[0], [91])

    def test_every_path_overwrites(self):
        """The old contents are not needed if every path stores, even with an early exit. Any other path needs them."""
        source = """gpu void step(KIND a, KIND& r) { parallel for (int y, int x : range(r.length(0),r.length(1))) { BODY } }
gpu void read(KIND a, Array<float,2>& r) { parallel for (int y, int x : range(8,8)) r[y,x] = a[y,x]; }
cpu void main() {
    KIND a(8,8); Array<float,2> r(8,8);
    for (int k=0; k<4; ++k) step(a,&a);
    read(a,&r); print(int(r[0,0])); print(int(r[1,0])); print(int(r[7,0]));
}"""
        for body, copied, expected in (
                ("if (y == 0) r[y,x] = 9; else r[y,x] = a[y-1,x];", False, [9, 9, 0]),
                ("if (y == 0) { r[y,x] = 9; continue; } r[y,x] = a[y-1,x];", False, [9, 9, 0]),
                ("if (y == 0) { if (x > 9) r[y,x] = 1; else r[y,x] = 9; } else if (y > 6) r[y,x] = 5; "
                 "else { float s = a[y-1,x]; r[y,x] = s; }", False, [9, 9, 5]),
                ("if (y == 0) r[y,x] = 9; else if (y == 1) r[y,x] = a[y-1,x];", True, [9, 9, 0]),
                ("for (int i=0; i<y; ++i) r[y,x] = a[y-1,x]; if (y == 0) r[y,x] = 9;", True, [9, 9, 0])):
            for kind in ("Array<float,2>", "Image<float>"):
                with self.subTest(body, kind=kind):
                    code = source.replace("KIND", kind).replace("BODY", body)
                    values, stats = self.run_program(code)
                    self.assertEqual((values, stats["copies"] > 0), (expected, copied))

    def test_an_arm_reads_what_was_there_before(self):
        """The loop reads and writes one array. A store in one arm is not visible in the other."""
        source = """gpu void step(Array<int>& a, int k) {
    parallel for (int i : range(a.length())) {
        if (i < 2) { a[i] = 7; a[i] += k; } else a[i] = a[i]*10+a[i-1];
        int s = a[i];
        if (s > 11) a[i] = s-1; else if (i == 0) a[i] = a[k]+s;
    }
}
cpu void main() { Array<int> a = {1,2,3,4}; step(&a,3); for (int i=0; i<4; ++i) print(a[i]); }"""
        self.assertEqual(self.run_program(source)[0], evaluate(source)[0])

    def test_alias_read_preserves_pending_value(self):
        code = STEP.replace("BODY", "dst[i]=src[i]+1;").replace("data, &other", "data, &data").replace(
            "print(other[0])", "print(data[3])")
        for fuse in (True, False):
            self.assertEqual(self.run_program(code, fuse=fuse)[0], [92])

    def test_member_store_preserves_other_fields(self):
        code = """
struct Cell { int x; int y; };
Array<Cell> a(2);
gpu void set() {parallel for (int i:range(2)) {a[i].x=i;}}
cpu void main(){a[1].y=91; set(); print(a[1].x); print(a[1].y);}
"""
        self.assertEqual(self.run_program(code)[0], [1, 91])

    def test_snapshot_before_full_overwrite_and_pool_reuse(self):
        code = """
Array<int> out(32);
gpu void paint(Array<int>& a, int k) {
    parallel for (int i:range(a.length())) { a[i]=k+i; }
}
gpu void save(int k, int old, Array<int> a) {
    parallel for (int i:range(1)) { out[k]=1000*old+a[3]; }
}
cpu void main() {
    for (int k=0; k<32; ++k) {
        Array<int> a(4);
        a[3]=90+k;
        int old=a[3];
        paint(&a,k);
        save(k,old,a);
    }
    for (int i=0; i<32; ++i) print(out[i]);
}
"""
        values, stats = self.run_program(code)
        self.assertEqual(values, [1000*(90+k)+k+3 for k in range(32)])
        self.assertLess(stats["arrays"], 10)

    def test_errors_in_helpers(self):
        """The message names the access in the helper, also if the helper is a part of the loop."""
        values = [i*i for i in range(65)] + [0]
        at = lambda i: values[i+1]*2 + values[i]
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            self.run_program(HELPERS)
        output = caught.exception.stdout
        expected = [at(0)*100 + 1, at(64)*100 + at(63) + 1, at(64)]
        self.assertEqual([int(line) for line in output.splitlines() if line.lstrip("-").isdecimal()], expected)
        self.assertRegex(output, r"E0201.*index 65, length 65[^$]*in at\(\)[^$]*iteration 64")

    def test_length_in_helpers(self):
        """A helper that reads x[i] reports its own error. A loop that never runs reports none."""
        source = """Array<int> a(10); Array<int> b(20);
gpu int get(Array<int> x, int i) { return x[i]; }
gpu void run(Array<int> x, Array<int>& y, int n) { parallel for (int i : range(n)) { y[i] = get(x,i); } }
gpu void all() { parallel for (int i : range(20)) { b[i] = get(a,i) + 1; } }
cpu void main() { a[9] = 4; run(a,&b,10); print(b[9]); if (a[9] == 5) all(); print(b[9]); LAST }"""
        self.assertEqual(self.run_program(source.replace("LAST", ""))[0], [4, 4])
        for last, function in (("run(a,&b,11);", "run"), ("all();", "all")):
            with self.subTest(last=last), self.assertRaises(subprocess.CalledProcessError) as caught:
                self.run_program(source.replace("LAST", last))
            self.assertRegex(caught.exception.stdout, r"4\s+4\s+VG E0201.*index 1\d, length 10[^$]*in get\(\)[^$]*"
                                                      r"iteration 1\d[^$]*in main\(\)")

    def test_chosen_subscripts(self):
        """The number of possible subscripts doubles at every level."""
        steps = "".join(f"int a{k+1} = lo(a{k},b{k}); int b{k+1} = hi(a{k},b{k}); " for k in range(30))
        code = f"""Array<int> a(65); Array<int> b(65);
gpu int lo(int i, int j) {{ return a[i] < a[j] ? i : j; }}
gpu int hi(int i, int j) {{ return a[i] < a[j] ? j : i; }}
gpu void run() {{ parallel for (int i : range(65)) {{ int a0 = i; int b0 = 64-i; {steps}b[i] = a[a30]; }} }}
cpu void main() {{ for (int i=0; i<65; ++i) a[i] = i*7%65; run(); print(b[3]); print(b[40]); }}"""
        self.assertEqual(self.run_program(code)[0], [21, 20])

    def test_stencil(self):
        u = [0] * 257
        u[0], u[128] = 4096, 65536
        for step in range(1, 13):
            x = [0] + u + [0]
            u = [(x[i]+2*x[i+1]+x[i+2])//4 for i in range(257)]
            if step == 5:
                u[256] = 1024
        values, stats = self.run_program(HEAT)
        self.assertEqual(values, u)
        self.assertEqual(stats["upload_bytes"], 12)
