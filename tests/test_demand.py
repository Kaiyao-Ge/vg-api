"""Demand for individual results of the same draw."""
import unittest

from .differential import observe
from .gpu import APPLICATIONS
from .programs import parse
from .test_draws import SHAPES

DRAW = SHAPES + """
struct Pair { vec4 color; float id; };
gpu void paint(Image<vec4>& dst, Image<float>& aux) {
    parallel for (auto f : rasterize(screen, middle, target(dst,aux)))
        f.emit(Pair{vec4(3),4.0});
}
gpu void readId(Image<float> src) {
    parallel for (int i : range(4)) out[i] = src[0,i];
}
cpu void main() {
    Image<vec4> shown(1,4);
    Image<float> scratch(1,4);
    clear(scratch,0);
    paint(&shown,&scratch);
    present(shown);
}
"""


class DemandTest(unittest.TestCase):
    def test_unread_output(self):
        program = parse(DRAW)
        self.assertNotIn("aux", program.plan[0].resources)
        self.assertFalse(any(n.op in ("clear", "allocate") and (n.name or n.args[0].name) == "scratch"
                             for s in program.functions["main"].body for n in s.walk()))

    @unittest.skipUnless("vulkan" in APPLICATIONS, "Requires Vulkan")
    def test_middle_output_and_checks(self):
        source = (DRAW.replace("float id;", "float id; vec4 last;")
                  .replace("& aux)", "& aux, Image<vec4>& last)")
                  .replace("target(dst,aux)", "target(dst,aux,last)")
                  .replace("4.0}", "4.0,vec4(7)}")
                  .replace("paint(&shown,&scratch);", "print(42); paint(&shown,&scratch,&a); reds(a); show(1);"))
        for fuse in (True, False):
            self.assertEqual(observe(source, "vulkan", {"fuse": fuse}), ([42, 7], None))
            fault = source.replace("4.0,", "out[64+int(f.pixel.x)],")
            self.assertEqual(observe(fault, "vulkan", {"fuse": fuse}), ([42], "E0201"))

    def test_keep_possible_reader_or_different_size(self):
        for source in (DRAW.replace("present", "if (out[0]>0) readId(scratch); present"),
                       DRAW.replace("present", "Image<float> saved = scratch; readId(saved); present"),
                       DRAW.replace("present", "Image<float> other(1,4); paint(&shown,&other); readId(other); present"),
                       DRAW.replace("scratch(1,4)", "scratch(1,3)")):
            self.assertIn("aux", parse(source).plan[0].resources)
        self.assertIn("aux", parse(DRAW, fuse=False).plan[0].resources)
