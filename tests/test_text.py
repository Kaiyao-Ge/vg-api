"""The files that `vg emit` writes."""
from pathlib import Path
import tempfile
import unittest

from . import tools
from .cases import each
from .programs import analyze, products, text

MAIN = "cpu void main() { BODY }"
CHECKED = """
Array<int> a(4); Array<int> b(4);
gpu void run(int k) { parallel for (int i : range(4)) { b[i] = a[k] + a[k]; } }
cpu void main() { run(1); }
"""


class TextTest(unittest.TestCase):
    def test_a_line_has_no_other_end(self):
        """A carriage return in a string is escaped, because editors and Python also end a line there."""
        found = text(MAIN.replace("BODY", r'print("a\r\n\"\\");'), "logical")
        self.assertIn(r' "a\r\n\"\\" ', found)
        self.assertNotIn("\r", found)

    def test_equal_nodes_keep_their_places(self):
        for source in (CHECKED, CHECKED.replace("a[k] + a[k]", "a[k] + b[k]")):
            sites = [n.site.column for s in analyze(source).functions["run"].body for n in s.walk() if n.op == "valid"]
            self.assertEqual(len(sites), len(set(sites)))

    def test_stop_at_every_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "数.vg"
            source.write_text(MAIN.replace("BODY", 'print("好");'), encoding="utf8")
            for place, part in (("typed", '"数.vg" 1 '), ("access", '"好"'), ("streams", '"好"'), ("logical", 'target ""'),
                                ("target", 'target "native"'), ("plan", 'target "native"')):
                with self.subTest(place):
                    out = Path(tmp) / place
                    tools.emit(source, out, "--after", place)
                    self.assertEqual([path.name for path in out.iterdir()], [f"{place}.ir"])
                    self.assertIn(part, (out / f"{place}.ir").read_text(encoding="utf8"))

    @each({"vulkan": ({}, {"plan.txt", "globals.bin", "meshes.bin", "0.comp.spv", "1.comp.spv"}),
           "native": ({"target": "native"}, set()),
           "module": ({"target": "native", "exports": ["run"]}, {"module.d", "vg_module.hpp", "vg_native.h"})})
    def test_products(self, name, options, names):
        self.assertEqual(products(CHECKED, **options).files.keys(), {tools.PROGRAM, "app.ll"} | names)


if __name__ == "__main__":
    unittest.main()
