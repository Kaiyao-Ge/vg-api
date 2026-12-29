"""A change in the layout of a read must preserve its value, checks and other array accesses."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from . import test_layouts as layouts, tools
from .gpu import DEVICE, GpuTest


# Enough reads to select the copy on a discrete GPU. A non-inlined helper can fail even if its result is unused.
WORK = """
gpu int bad(Array<float> a) {
    int t=0; for (int j=0; j<3; ++j) t+=int(a[8192+j]); return t;
}
gpu void work(Array<float> w, Array<float> vgTurned_w, int columns, Array<float,2>& y) {
    parallel for (int n, int o : range(y.length(0), y.length(1))) {
        float s=0; for (int i=0; i<columns; ++i) s+=EXPR; y[n,o]=s;
    }
}
cpu void main() {
    Array<float> w(8192); Array<float> v(8192); Array<float,2> y(512,128);
    for (int i=0; i<w.length(); ++i) { w[i]=1; v[i]=3; }
    work(w,v,64,&y); print(y[0,1]);
}
"""
COLLISION = WORK.replace("EXPR", "w[o*64+i]+vgTurned_w[i]")
CALL = WORK.replace("EXPR", "w[o*64+i+0*bad(vgTurned_w)]")
OTHER_CALL = WORK.replace("EXPR", "w[o*64+i]+bad(vgTurned_w)")


class TurnPlanTest(unittest.TestCase):
    def variant(self, source):
        batches = layouts.plan(source)
        turn = next(b["turned"] for b in batches if b["turned"])
        return batches[turn["variant"]]

    def test_names(self):
        names = [a["name"] for a in self.variant(COLLISION)["arrays"]]
        self.assertIn("vgTurned_w", names)
        self.assertEqual(len(names), len(set(names)))

    def test_no_discarded_call(self):
        self.assertFalse(any(b["turned"] for b in layouts.plan(CALL)))

    def test_suffix_or_empty(self):
        for start in (63, 64):
            source = WORK.replace("EXPR", "w[o*64+i]").replace("i=0; i<columns", f"i={start}; i<columns")
            self.assertFalse(any(b["turned"] for b in layouts.plan(source)))

    def test_bindings(self):
        for extra, keep in (("", False), ("+w.length()", False), ("+w[i]", True)):
            variant = self.variant(layouts.reads("LOOK(w)").replace("w[at+o*step+i]", "w[at+o*step+i]" + extra))
            names = [a["name"] for a in variant["arrays"]]
            self.assertEqual("w" in names, keep)
            self.assertNotIn("vgFault", names)
            self.assertFalse(variant["checks"])

    def test_axis_check(self):
        variant = self.variant(layouts.matrix("Array<float,2> z(3,3); part(m,1,3,&z); show(z);"))
        self.assertTrue(variant["checks"])
        modes = {a["name"]: a["access"] for a in variant["arrays"]}
        self.assertNotIn("m", modes)
        self.assertEqual(modes["vgFault"], "read_write")

    def test_helper_check(self):
        variant = self.variant(OTHER_CALL)
        modes = {a["name"]: a["access"] for a in variant["arrays"]}
        self.assertEqual(modes["vgFault"], "read_write")
        self.assertEqual(modes["vgTurned_w"], "read")

    def test_repeated_definitions(self):
        # Both the analysis and the host expressions in the plan have to stay small.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "app.vg"
            for start, op in (("o", "@+@"), ("columns", "@+@"), ("columns", "min(@,@)")):
                chain = f"int x0={start};" + "".join(
                    f"int x{k+1}={op.replace('@', f'x{k}')};" for k in range(60))
                path.write_text(WORK.replace("float s=0;", chain + "float s=0;").replace("EXPR", "w[o*64+x60+i]"))
                run = subprocess.run([tools.VG, "check", path, "--target", "vulkan", "--plan", "--json"],
                                     capture_output=True, check=True, timeout=10)
                self.assertLess(len(run.stdout), 100000)
                self.assertFalse(any(b["turned"] for b in json.loads(run.stdout)["entries"][0]["plan"]))


@unittest.skipUnless(DEVICE, "requires Vulkan")
class TurnTest(GpuTest):
    observe = layouts.LayoutTest.observe

    def test_name_collision(self):
        for choice in ("off", "", "force"):
            run = self.observe(COLLISION, choice)
            self.assertEqual((run.values, run.error), ([256], ""))
            if choice == "force":
                self.assertEqual(run.stats["layout_copies"], 1)

    def test_helper_fault(self):
        for source in (CALL, OTHER_CALL):
            for choice in ("off", "", "force"):
                run = self.observe(source, choice, fails=True)
                self.assertRegex(run.error, r"(?s)^E0201 .*index 8192, length 8192.*in bad\(")
                self.assertFalse(run.values)
                if choice == "force":
                    self.assertEqual(run.actions, "made0" if source == OTHER_CALL else "")
