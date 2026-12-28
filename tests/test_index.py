"""Incremental parser queries as observed by an editor."""
from pathlib import Path
import tempfile
import unittest

from .test_lsp import Client, cursor, point
from .tools import EXAMPLES, LIB


def ask(client, method, path, line, column):
    extra = dict(context=dict(includeDeclaration=True)) if method == "references" else {}
    return client.request("textDocument/" + method, **cursor(path, line, column), **extra)


def work(client):
    entry, = client.request("vg/stats")["entries"]
    return tuple(entry[k] for k in ("files", "declarations", "functions"))


class IndexTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.main = self.root / "main.vg"

    def server(self):
        return Client(self.root, entry="main.vg")

    def test_parameter_offsets_after_equivalent_signature_edit(self):
        original = "cpu int f(int a, Array<int> data) { return a; }\ncpu void main() {}"
        expanded = original.replace("Array<int>", "Array<int,1>")

        def queries(c, text):
            return [ask(c, method, self.main, 0, text.index(word))
                    for word in ("a,", "a;") for method in ("definition", "hover", "references")]

        with self.server() as warm:
            warm.open(self.main, original)
            self.assertEqual(work(warm)[2], 2)
            for v, text in enumerate((expanded, original), 2):
                warm.change(self.main, v, text)
                self.assertEqual(work(warm)[2], 1)
                observed = queries(warm, text)
                self.assertEqual(observed[3][0]["range"]["start"], point(0, text.index("a,")))
                with self.server() as cold:
                    cold.open(self.main, text)
                    self.assertEqual(observed, queries(cold, text))

    def test_merged_edits_can_drop_a_broken_import(self):
        child = self.root / "a.vg"
        source = "cpu int f(){return 1;}\ncpu void main(){print(f());}"
        with self.server() as c:
            c.open(self.main, 'import "a.vg";' + source)
            c.open(child, "cpu void unused(){}")
            self.assertEqual(work(c)[2], 3)
            c.change(self.main, 2, source)
            c.change(child, 2, "/*")
            hit, = ask(c, "definition", self.main, 1, source.splitlines()[1].index("f("))
            self.assertEqual(hit["range"]["start"], point(0, 8))
            self.assertFalse(c.diagnostics(self.main, 2))
            updates = c.request("vg/stats")["entries"][0]["updates"]
            c.change(child, 3, "bad")
            self.assertEqual(c.request("vg/stats")["entries"][0]["updates"], updates)

    def test_compound_operator_dependency(self):
        for op, first, second in (("+", "++x", "x+=1"), ("-", "--x", "x-=1")):
            base = ("struct A {int value;};\n"
                    f"gpu A operator{op}(A a,float b){{return a;}}\n"
                    f"cpu void main(){{A x={{1}}; {first}; {second}; print(x.value);}}")
            extra = base + f"\ngpu A operator{op}(A a,int b){{return A{{a.value{op}b}};}}"
            with self.subTest(op=op), self.server() as c:
                c.open(self.main, base)
                for v, (text, target) in enumerate(((base, 1), (extra, 3), (base, 1)), 1):
                    if v > 1:
                        c.change(self.main, v, text)
                    self.assertFalse(c.diagnostics(self.main, v))
                    for token in (op + op, op + "="):
                        hit, = ask(c, "definition", self.main, 2, text.splitlines()[2].index(token))
                        self.assertEqual(hit["range"]["start"]["line"], target)
                c.change(self.main, 4, base.replace("operator" + op, "operator*"))
                self.assertTrue(c.diagnostics(self.main, 4))

    def test_library_gpu_bodies_only_when_open_and_private_completions(self):
        graphics = LIB / "graphics.vg"
        row, line = next((i, line) for i, line in enumerate(graphics.read_text().splitlines()) if "radians(" in line)
        with self.server() as c:
            c.open(self.main, "cpu void main() {}")
            self.assertEqual(work(c)[2], 1)
            labels = {item["label"] for item in ask(c, "completion", self.main, 0, 17)}
            self.assertIn("rotateY", labels)
            self.assertFalse(labels & {"vgSum", "vgCount", "vgCompact", "vgEmpty", "vgScan", "vgScatterOne"})
            c.open(graphics)
            hit, = ask(c, "definition", graphics, row, line.index("radians"))
            self.assertEqual(hit["uri"], (LIB / "math.vg").as_uri())
            self.assertGreater(work(c)[2], 0)
            c.send("textDocument/didClose", textDocument=dict(uri=graphics.as_uri()))
            self.assertEqual(work(c)[2], 0)

    def test_replay_sibling_overloads(self):
        a, b = self.root / "a.vg", self.root / "b.vg"
        caller = "cpu int caller(){ return pick(1); }"
        a.write_text(caller)
        self.main.write_text('import "a.vg"; import "b.vg"; cpu void main(){ print(caller()); }')
        original = "cpu int pick(float x){ return 1; }\ncpu int other(){ return 3; }"
        b.write_text(original)
        both = original + "\ncpu int pick(int x){ return x; }"
        at = caller.index("pick")

        def queries(c):
            return [ask(c, method, a, 0, at) for method in ("definition", "hover", "references", "completion")]

        with self.server() as warm:
            warm.open(b)
            self.assertEqual(work(warm)[2], 4)
            edits = [(original.replace("1;", "2+2;"), 1, 0), ("\n" + original, 1, 1),
                     (original, 0, 0), (both, 2, 2), (original, 1, 0),
                     (original.replace("pick", "miss"), 2, None), (both, 3, 2),
                     ("/*", None, None), (both, None, 2), ("", None, None), (original, None, 0)]
            for version, (text, functions, line) in enumerate(edits, 2):
                with self.subTest(text=text):
                    warm.change(b, version, text)
                    files, declarations, checked = work(warm)
                    if functions is not None:
                        self.assertEqual((files, checked), (1, functions))
                    if version in (2, 3, 4):
                        self.assertEqual(declarations, 0)
                    if version == 5:
                        self.assertGreater(declarations, 0)
                    observed = queries(warm)
                    with self.server() as cold:
                        cold.open(b, text)
                        self.assertEqual(observed, queries(cold))
                    self.assertEqual([d["range"]["start"]["line"] for d in observed[0]],
                                     [] if line is None else [line])

    def test_relative_positions_diagnostics_undo_and_truncation(self):
        good = "cpu int a(){ return 1; }\ncpu void main(){ int n=a(); print(n); }"
        longer = good.replace("return 1;", "\n    return 2+3;")
        bad = longer.replace("print(n)", "print(unbound)")
        with self.server() as c:
            c.open(self.main, good)
            self.assertEqual(work(c)[2], 2)
            for version, text in enumerate((longer, bad, good, "", "cpu", "cpu void main(){", "/*", good), 2):
                c.change(self.main, version, text)
                counts = work(c)
                diagnostics = c.diagnostics(self.main, version)
                with self.server() as cold:
                    cold.open(self.main, text)
                    self.assertEqual(diagnostics, cold.diagnostics(self.main, 1))
                if text in (good, longer):
                    row = text.count("\n")
                    column = text.splitlines()[-1].index("print(n)") + 6
                    ref, = ask(c, "definition", self.main, row, column)
                    self.assertEqual(ref["range"]["start"], point(row, 21))
                if version == 2:
                    self.assertEqual(counts, (1, 0, 1))
                if text == bad:
                    self.assertIn("unbound", diagnostics[0]["message"])

    def test_loop_locals_fields_parameters_and_shadowing(self):
        lines = ["struct A { int value; int size; };", "struct B { float value; };", "int x;",
                 "cpu int get(A x){", "    if (true) { int temp=x.value; print(temp); }",
                 "    for (int i=0; i<2; ++i) print(i);", "    return x.size;", "}",
                 "cpu void main(){ x=get(A{1,2}); }"]
        with self.server() as c:
            c.open(self.main, "\n".join(lines))
            self.assertFalse(c.diagnostics(self.main, 1))

            def query(method, line, word):
                return ask(c, method, self.main, line, lines[line].rindex(word))

            for row, word, target in [(4, "x.", 3), (4, "value", 0), (4, "temp", 4), (8, "x=", 2), (6, "size", 0)]:
                hit, = query("definition", row, word)
                self.assertEqual(hit["range"]["start"]["line"], target)
            self.assertEqual(len(query("references", 5, "i)")), 4)
            self.assertEqual(len(query("references", 0, "value")), 2)

            def labels(row, word):
                return {item["label"] for item in query("completion", row, word)}
            self.assertEqual(labels(4, "value"), {"size", "value"})
            self.assertIn("temp", labels(4, "print"))
            self.assertIn("i", labels(5, "print"))
            self.assertFalse({"temp", "i"} & labels(6, "return"))

    def test_imports_change_while_child_has_no_disk_file(self):
        old = self.root / "old.vg"
        old.write_text("cpu int value(){ return 1; }")
        new = self.root / "new.vg"
        text = 'import "old.vg";\ncpu void main(){ print(value()); }'
        with self.server() as c:
            c.open(self.main, text)
            c.open(new, "cpu int value(){ return 2; }")
            for version, path in enumerate((old, new, old, new), 2):
                c.change(self.main, version, text.replace("old.vg", path.name))
                definition, = ask(c, "definition", self.main, 1, 23)
                self.assertEqual(definition["uri"], path.as_uri())
            self.assertFalse(new.exists())

    def test_overloaded_function_passed_to_map(self):
        lines = ["gpu int twice(int x){ return x+x; }", "gpu float twice(float x){ return x+x; }",
                 "Array<int> a(4); Array<int> b(4);", "gpu void run(){ b = map(a, twice); }",
                 "cpu void main(){ run(); }"]
        with self.server() as c:
            c.open(self.main, "\n".join(lines))
            self.assertFalse(c.diagnostics(self.main, 1))
            hit, = ask(c, "definition", self.main, 3, lines[3].index("twice"))
            self.assertEqual(hit["range"]["start"]["line"], 0)

    def test_global_position_and_formula(self):
        text = ("gpu int sizeOf(int x){ return x; }\nArray<int> data(sizeOf(3));\n"
                "cpu void main(){ print(data.length()); }")
        shifted = text.replace("return x;", "\n  return x;")
        with self.server() as c:
            c.open(self.main, text)
            self.assertFalse(c.diagnostics(self.main, 1))
            c.change(self.main, 2, shifted)
            definition, = ask(c, "definition", self.main, 3, shifted.splitlines()[-1].index("data"))
            self.assertEqual(definition["range"]["start"], point(2, 11))
            self.assertEqual(work(c), (1, 0, 0))
            c.change(self.main, 3, shifted.replace("return x;", "return -x;"))
            error, = c.diagnostics(self.main, 3)
            self.assertIn("array length", error["message"])
            c.change(self.main, 4, text)
            self.assertFalse(c.diagnostics(self.main, 4))

    def test_specialization_rechecks_caller(self):
        text = ("gpu auto ident(auto x){ return x; }\n"
                "cpu int use(){ return ident(3); }\ncpu void main(){ print(use()); }")
        with self.server() as c:
            c.open(self.main, text)
            self.assertFalse(c.diagnostics(self.main, 1))
            c.change(self.main, 2, text.replace("return x;", "return x + 0.5;"))
            error, = c.diagnostics(self.main, 2)
            self.assertIn("Expected i32, got f32", error["message"])
            self.assertEqual(error["range"]["start"]["line"], 1)
            c.change(self.main, 3, text)
            self.assertFalse(c.diagnostics(self.main, 3))

    def test_thermal(self):
        root = EXAMPLES / "simulation/thermal"
        shared = root / "simulation.vg"
        line, text = next((i, s) for i, s in enumerate(shared.read_text().splitlines()) if "afterFrame(" in s)
        for name in ("main.vg", "viewer.vg"):
            with Client(root, entry=name) as c:
                c.open(shared)
                hit, = ask(c, "definition", shared, line, text.index("afterFrame"))
                self.assertEqual(hit["uri"], (root / name).as_uri())
