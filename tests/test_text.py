"""The text of a program must keep all that later passes use."""
from dataclasses import make_dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import demo
from compiler.frontend import PLACES, compile
from compiler.ir import I32, Function, Op, Program, Site
from compiler.text import ENTRIES, read, show, write
from .cases import each
from .programs import analyze, lower, parse, products

VG = demo.HERE / "vg.py"
PLATE = demo.EXAMPLES / "thermal/plate.vg"
MAIN = "cpu void main() { BODY }"
CHECKED = """
Array<int> a(4); Array<int> b(4);
gpu void run(int k) { parallel for (int i : range(4)) { b[i] = a[k] + a[k]; } }
cpu void main() { run(1); }
"""


def program(*body, **fields):
    return Program({}, {}, {"main": Function("cpu", (), body)}, **fields)


class TextTest(unittest.TestCase):
    def test_format(self):
        one = Op("literal", I32, name="1", site=Site("a.vg", 2, 7, "f(1);", "main"))
        call = Op("call", I32, (one, one), "f")
        self.assertEqual(write(program(call, lengths={(None, "b"), ("main", "a")}, formats={"b": "x", "a": "y"},
                                       capacities={("main", "a"): {10, 9, None}})), """\
$0 "i32" none 1
$1 "void" none 1
@0 "a.vg" 2 7 "f(1);" "main" () ""
%0 "literal" $0 () "1" () @0
%1 "call" $0 (%0 %0) "f" () none
functions "main" Function(stage "cpu" params () body (%1) result $1 external none writable {} provided "" owner "")
merge true
lengths ("main" "a")
lengths (none "b")
capacities ("main" "a") {10 9 none}
fault none
target ""
formats "b" "x"
formats "a" "y"
""")

    def test_a_line_has_no_other_end(self):
        """Editors and Python also end a line at a carriage return."""
        text = write(analyze(MAIN.replace("BODY", r'print("a\r\n\"\\");')))
        self.assertIn(r' "a\r\n\"\\" ', text)
        self.assertEqual((write(read(text)), text.count("\r")), (text, 0))

    def test_equal_nodes_keep_their_places(self):
        for source in (CHECKED, CHECKED.replace("a[k] + a[k]", "a[k] + b[k]")):
            sites = [n.site.column for s in analyze(source).functions["run"].body for n in s.walk() if n.op == "valid"]
            self.assertEqual(len(sites), len(set(sites)))
        first, second = (Op("literal", I32, name="1", site=Site("a.vg", 1, k, "1+1")) for k in (1, 3))
        loop, = read(write(program(Op("+", I32, (first, second))))).functions["main"].body
        self.assertEqual([n.site.column for n in loop.args], [1, 3])
        self.assertIsNot(*loop.args)

    def test_shared_nodes_stay_shared(self):
        inner = Op("neg", I32, (Op("literal", I32, name="1"),))
        shared, = read(write(program(Op("+", I32, (inner, inner))))).functions["main"].body
        self.assertIs(*shared.args)
        apart, = read(write(program(Op("+", I32, (inner, Op("neg", I32, inner.args)))))).functions["main"].body
        self.assertIsNot(*apart.args)

    def test_strings(self):
        for text in ("", "你好 \"x\"", "a\\n", "\\", "a\nb", "\t\r\x00\u2028", "(%0 $0 @0) none"):
            with self.subTest(text):
                node = Op("literal", I32, name=text)
                stored = write(program(node, sites=(text, text)))
                self.assertEqual(stored.count("\n"), 9)
                again = read(stored)
                self.assertEqual((again.functions["main"].body, again.sites), ((node,), (text, text)))

    def test_unknown_values_are_errors(self):
        for value in (1.5, make_dataclass("Other", ["x"])(1)):
            with self.assertRaises(KeyError):
                write(program(startup=(value,)))
        with self.assertRaises(AttributeError):
            read("workgroup 64\n")

    def test_long_expression(self):
        for source in (MAIN.replace("BODY", "print(1" + " + 1"*400 + ");"), MAIN.replace("BODY", "")):
            for ir in (analyze(source), parse(source)):
                self.assertEqual(read(write(ir)), ir)
        deep = Op("literal", I32, name="1")
        for _ in range(20000):
            deep = Op("neg", I32, (deep,))
        stored = write(program(deep))
        self.assertEqual(write(read(stored)), stored)

    def test_examples_continue_from_every_text(self):
        cases = [(path, ()) for pattern in ("*.vg", "*/main.vg") for path in demo.EXAMPLES.glob(pattern)]
        for path, exports in (*cases, (PLATE, ("measure", "advance"))):
            source = path.read_text(encoding="utf8")
            if not exports and "void main()" not in source:
                continue
            for fuse in (True, False):
                options = {"source_path": path, "exports": exports, "fuse": fuse}
                direct = compile(source, "source", "plan", **options)
                expected = write(direct), products(direct)
                for place in ENTRIES:
                    with self.subTest(path.stem, fuse=fuse, place=place):
                        stored = write(compile(source, "source", place, **options))
                        again = compile(read(stored), place, "plan")
                        self.assertEqual((write(again), products(again)), expected)

    def test_order_does_not_depend_on_the_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in "123":
                subprocess.run([sys.executable, "-B", VG, "emit", demo.EXAMPLES / "lanterns.vg", "--out",
                                Path(tmp) / seed, "--after", "plan"], env=dict(os.environ, PYTHONHASHSEED=seed), check=True)
            self.assertEqual(len({(Path(tmp) / seed / "plan.ir").read_bytes() for seed in "123"}), 1)

    def test_stop_at_every_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "数.vg"
            source.write_text(MAIN.replace("BODY", 'print("好");'), encoding="utf8")
            for place in PLACES[1:]:
                subprocess.run([sys.executable, "-B", VG, "emit", source, "--out", tmp, "--after", place],
                               check=True)
                found = compile(source.read_text(encoding="utf8"), "source", place, source_path=source)
                self.assertEqual((Path(tmp) / f"{place}.ir").read_text(encoding="utf8"), show(place, found))
            self.assertIn('"main" "数.vg" 1 10\n', (Path(tmp) / "tokens.ir").read_text(encoding="utf8"))
            self.assertIn('"call" ', (Path(tmp) / "parse.ir").read_text(encoding="utf8"))

    def emit(self, source, out, *options):
        subprocess.run([sys.executable, "-B", VG, "emit", source, "--out", out, *options], check=True)
        return {path.name: path.read_bytes() for path in out.iterdir()}

    @each({"arrays": ("arrays.vg",), "without fusion": ("loops.vg", "--no-fuse"),
           "native": ("scan.vg", "--target", "native"),
           "reference": ("scan.vg", "--reference"),
           "module": ("thermal/plate.vg", "--export", "measure", "advance")})
    def test_products(self, name, source, *options):
        """They are the same from every text. Only the choice of a target comes after two of the texts."""
        source, module = demo.EXAMPLES / source, name == "module"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            direct = self.emit(source, tmp / "direct", *options)
            extra = {"module.d", "vg_module.hpp", "vg_native.h"} if module else set()
            self.assertLessEqual({"app.o", "app.ll"} | extra, direct.keys())
            self.assertEqual("plan.txt" in direct, name != "native")
            later = [] if module or "--no-fuse" in options else options
            for place in ENTRIES:
                self.emit(source, tmp / "text", *options, "--after", place)
                found = self.emit(tmp / f"text/{place}.ir", tmp / place, *later)
                self.assertEqual({n: d for n, d in found.items() if n != "module.d"},
                                 {n: d for n, d in direct.items() if n != "module.d"})

    def test_options_change_the_program(self):
        source = (demo.EXAMPLES / "loops.vg").read_text(encoding="utf8")
        with tempfile.TemporaryDirectory() as tmp:
            for option, fuse in ((), True), (("--no-fuse",), False):
                found = self.emit(demo.EXAMPLES / "loops.vg", Path(tmp) / str(fuse), *option)
                shaders = lower(source, fuse=fuse, source_path=demo.EXAMPLES / "loops.vg")[1]
                self.assertEqual([found[name + ".spv"] for name in shaders], list(shaders.values()))
                self.assertEqual(len(shaders), 1 if fuse else 2)

    def test_rejected_texts(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.emit(demo.EXAMPLES / "arrays.vg", Path(tmp), "--after", "logical")
            shutil.copy(Path(tmp) / "logical.ir", Path(tmp) / "access.ir")
            for name, after, message in (("access", "plan", "continues from typed, logical, plan"),
                                         ("logical", "typed", "typed comes earlier")):
                result = subprocess.run([sys.executable, "-B", VG, "emit", Path(tmp) / f"{name}.ir", "--out", tmp,
                                         "--after", after], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
