"""A view owns its visibility result and exposure, even when drawn last."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import tempfile

import demo
from .gpu import GpuTest


class ViewGpuTest(GpuTest):
    def render(self, *, a=0, b=0, frames=1, fuse=True, reference=False, change=None, reads=0):
        path = demo.EXAMPLES / "views.vg"
        code = path.read_text(encoding="utf-8")
        if change:
            code = change(code)
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            pixels = demo.render(code, Path(tmp), "RTX", {"leftCutoff": a, "rightCutoff": b},
                                 path, frames=frames, headless=True, fuse=fuse, reference=reference)
        if reads is not None:
            self.assertRegex(log.getvalue(), rf"\bhost_reads={reads}\b")
        values = [int(s) for s in log.getvalue().splitlines() if re.fullmatch(r"-?\d+", s)]
        return pixels, values

    def test_images_are_independent(self):
        def halves(rgba):
            rows = [rgba[i:i+5760] for i in range(0, len(rgba), 5760)]
            return b"".join(r[:2880] for r in rows), b"".join(r[2880:] for r in rows)

        base, _ = self.render()
        left, right = halves(base)
        self.assertTrue(left != right)
        for cut in (-10, 10):
            a, b = halves(self.render(b=cut)[0])
            self.assertTrue(a == left)
            self.assertTrue(b != right)
        a, b = halves(self.render(a=10)[0])
        self.assertTrue(b == right)
        self.assertTrue(a != left)
        # A change to the exposure argument alone must affect only that view.
        a, b = halves(self.render(change=lambda s: s.replace("render(b, east, wb)", "render(b, east, 0)"))[0])
        self.assertTrue(a == left and b != right)
        self.assertTrue(base != self.render(frames=4)[0])

    def test_fragment_indices_obey_the_same_bounds(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.render(change=lambda s: s.replace("1.5 / (1.0 +", "seeds[energy].size / (1.0 +"))
        self.assertIn("out of bounds", error.exception.stdout)

    def test_weights_and_selection_survive_a_full_to_empty_transition(self):
        def sequence(code):
            return code.replace("rise(seconds());", """
                rightCutoff = seconds() > 0.0 ? 10 : -10;
                rise(seconds());""").replace("present(picture);", """
                print(a.length()); print(wa);
                print(b.length()); print(wb);
                present(picture);""")
        pixels, values = self.render(change=sequence, frames=2, reads=8)
        self.assertEqual(values, [68, 332, 130, 1212, 68, 332, 0, 0])
        self.assertTrue(pixels == self.render(frames=2, b=10)[0])

    def test_reorder_and_observe(self):
        def reverse(code):
            a, b = code.index("        Array<Lamp> a ="), code.index("        Array<Lamp> b =")
            r, l = code.index("        Image<vec4> right ="), code.index("        Image<vec4> left =")
            end = code.index("        Image<vec4> picture")
            return code[:a] + code[b:r] + code[a:b] + code[l:end] + code[r:l] + code[end:]

        baseline, _ = self.render(frames=3)
        self.assertTrue(baseline == self.render(frames=3, reference=True, fuse=False, change=reverse)[0])
        observed, values = self.render(frames=3, change=lambda s: s.replace(
            "present(picture);", "print(wa); present(picture);"), reads=3)
        self.assertTrue(observed == baseline)
        self.assertEqual(len(values), 3)
        self.assertGreater(min(values), 0)
