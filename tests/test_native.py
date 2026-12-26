import unittest

from compiler.frontend import parse
from compiler.ir import inspect
from compiler.native import module_header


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
        for target in ("vulkan", "cpu-ref"):
            ir = parse(source, exports=["run"], target=target)
            access = inspect(ir.functions["run"].body[0], ir.functions)
            self.assertEqual(access.uses, {"b": "read", "a": "write", "c": "read_write"})
            self.assertEqual(set(access.lengths), {"a", "b", "c"})
            self.assertTrue(access.ordered)
            self.assertIn("extern cpu @mixData", ir.dump())
            header = module_header(ir)
            headers.add(header)
            self.assertIn("call.bind<const float>(v_b)", header)
            for name in ("a", "c"):
                self.assertIn(f"call.bind<int>(v_{name})", header)
        self.assertEqual(len(headers), 1)

    def test_ordered_even_without_buffers(self):
        ir = parse('extern cpu void logText(string s); cpu void main(){ logText("hello"); }')
        self.assertTrue(inspect(ir.functions["main"].body[0], ir.functions).ordered)
        self.assertIn("ordered", ir.dump())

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
        for target in ("vulkan", "cpu-ref"):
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
