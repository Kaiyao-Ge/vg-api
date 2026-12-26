import unittest

from .programs import parse, products
from .shaders import host_calls


class NativeTest(unittest.TestCase):
    def test_short_circuit_cpu_calls_lower_to_existing_conditional(self):
        ir = parse("extern cpu int f(); cpu void main(){ if (1==1 || 1==2 && f()==0) print(1); }")
        test = ir.functions["main"].body[0].args[0]
        self.assertEqual(test.op, "select")
        self.assertEqual(test.args[2].op, "select")
        with self.assertRaises(ValueError):
            parse("cpu void main(){ if (1 && 2) print(1); }")

    def test_external_effects_follow_actuals_and_are_visible_at_host_boundary(self):
        headers = set()
        source = """
        extern cpu int mixData(in Array<float> src, out Array<int> dst, inout Array<int> state);
        cpu int run(Array<int>& a, Array<float> b, Array<int>& c) { return mixData(b,a,c); }
        """
        for target in ("vulkan", "native"):
            self.assertEqual(parse(source, exports=["run"], target=target).functions["mixData"].external,
                             ("read", "write", "read_write"))
            header = products(source, exports=["run"], target=target).files["vg_module.hpp"].decode()
            headers.add(header)
            self.assertIn("call.bind<const float>(v_b)", header)
            for name in ("a", "c"):
                self.assertIn(f"call.bind<int>(v_{name})", header)
        self.assertEqual(len(headers), 1)

    def test_ordered_even_without_buffers(self):
        host = products("extern cpu int next(); cpu void main(){ next(); print(1); int unused = next(); }").host
        found = [name for name in host_calls(host, "main") if name.startswith(("print", "user_next"))]
        self.assertEqual(found, ["user_next", "print_i32", "user_next"])

    def test_borrow_cannot_change_a_streams_length(self):
        from .test_domains import BASE
        source = BASE + """
        Array<int> left;
        Array<int> right;
        Array<int> result;
        extern cpu void adjust(inout Array<int> values);
        gpu void split() { left = map(selected, twice); right = scan(selected); }
        gpu void join() { result = map(left, right, plus); }
        cpu void main() { choose(3); split(); adjust(left); join(); print(result.length()); }
        """
        for target in ("vulkan", "native"):
            parse(source, target=target)

    def test_unsupported_native_signatures_and_string_contexts(self):
        for decl in ("extern gpu void f();", "extern cpu void f(Array<int> x);",
                     "extern cpu void f(inout float x);", "extern cpu void f(in Array<vec3> x);",
                     "extern cpu vec3 f();", "extern cpu void print(int n);",
                     "gpu string f(){ return \"\"; }", "string x = \"\";", "Array<string> x(2);"):
            with self.subTest(decl=decl), self.assertRaises(ValueError):
                parse(decl + "cpu void main(){}")
        for code in ('print("a" + 1);', 'print("\\u0000");', 'print("\\q");'):
            with self.assertRaises(ValueError):
                parse("cpu void main(){" + code + "}")
        with self.assertRaisesRegex(ValueError, "CPU"):
            parse("extern cpu int f(); Array<int> a(1); gpu void k(){ parallel for(int i:range(1))"
                  "{ a[i]=f(); } } cpu void main(){ k(); }")
        with self.assertRaises(ValueError):
            parse("extern cpu void f();", exports=["f"])
