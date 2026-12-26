"""A view owns its visibility result and exposure, even when drawn last."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import tempfile

from . import tools
from .gpu import GpuTest


class ViewGpuTest(GpuTest):
    def render(self, *, a=0, b=0, frames=1, fuse=True, reference=False, change=None, reads=0,
               storage="mapped", transfers=None):
        path = tools.EXAMPLES / "views.vg"
        code = path.read_text(encoding="utf-8")
        code = code.replace("leftCutoff = 0", f"leftCutoff = {a}").replace("rightCutoff = 0", f"rightCutoff = {b}")
        if change:
            code = change(code)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            pixels = tools.render(code, Path(tmp), self.device, source_path=path, frames=frames, fuse=fuse,
                                  reference=reference, storage=storage)
        if reads is not None:
            self.assertRegex(log.getvalue(), rf"\bhost_reads={reads}\b")
        self.assertRegex(log.getvalue(), rf"\bindirect_draws={frames * 2}\b")
        if transfers is not None:
            upload, download = transfers
            # The vertices of the two meshes take 72 bytes.
            self.assertRegex(log.getvalue(), rf"\bupload_bytes={72 + upload}\b")
            self.assertRegex(log.getvalue(), rf"\bdownload_bytes={download}\b")
            # Two dispatch packets and two vertex counts per frame.
            self.assertRegex(log.getvalue(), rf"\bcontrol_upload_bytes={frames * (32 + 8)}\b")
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
        a, b = halves(self.render(change=lambda s: s.replace(
            "render(b, east, prevB, history[1])", "render(b, east, prevB, 0)"))[0])
        self.assertTrue(a == left and b != right)
        self.assertTrue(base != self.render(frames=4)[0])

    def test_fragment_indices_obey_the_same_bounds(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.render(change=lambda s: s.replace("1.5 / (1.0 +", "seeds[energy+130].size / (1.0 +"))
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
            h = code.index("        int prevA =")
            return code[:a] + code[b:h] + code[a:b] + code[h:r] + code[l:end] + code[r:l] + code[end:]

        baseline, _ = self.render(frames=3)
        self.assertTrue(baseline == self.render(frames=3, reference=True, fuse=False, change=reverse)[0])
        observed, values = self.render(frames=3, change=lambda s: s.replace(
            "present(picture);", "print(wa); present(picture);"), reads=3)
        self.assertTrue(observed == baseline)
        self.assertEqual(len(values), 3)
        self.assertGreater(min(values), 0)

    def test_exposure_history(self):
        def animate(code):
            return code.replace("rise(seconds());", """
                rightCutoff = seconds() < 0.01 ? -10 : (seconds() < 0.05 ? 10 : 0);
                rise(seconds());""")

        def inspect(code):
            return animate(code).replace("present(picture);", """
                print(wa); print(wb); print(prevA); print(prevB);
                print(history[0]); print(history[1]); present(picture);""")

        frames = 6
        reference, values = self.render(change=inspect, frames=frames, reads=6*frames)
        old = [0, 0]
        self.assertEqual(len(values), frames*6)
        self.assertEqual(values[1:18:6], [1212, 0, 0])
        for i in range(0, len(values), 6):
            self.assertEqual(values[i+2:i+4], old)
            old = [(3*x + w + 2)//4 for x, w in zip(old, values[i:i+2])]
            self.assertEqual(values[i+4:i+6], old)
        output, _ = self.render(change=animate, frames=frames)
        self.assertTrue(output == reference)
        self.assertTrue(output == self.render(change=animate, frames=frames, fuse=False, reference=True)[0])
        printed, left = self.render(change=lambda s: animate(s).replace(
            "present(picture);", "print(prevA); present(picture);"), frames=frames, reads=frames)
        self.assertEqual(left, values[2::6])
        self.assertTrue(printed == reference)
        no_history, _ = self.render(change=lambda s: animate(s).replace("int prevB = history[1];", "").replace(
            "render(b, east, prevB, history[1])", "render(b, east, wb, wb)"), frames=frames)
        self.assertTrue(no_history != reference)

    def test_cpu_calibration_during_gpu_history(self):
        def calibrate(code):
            return code.replace("while (nextFrame()) {", """
                int frame = 0;
                while (nextFrame()) {
                    ++frame;""").replace("adapt(wa, wb);", """
                if (frame == 4) history[1] = 1024;
                adapt(wa, wb);
                if (frame == 8) print(history[1]);""")

        for n in (4, 12):
            expected = [487] if n == 12 else []
            baseline, values = self.render(change=calibrate, frames=n, reads=len(expected))
            self.assertEqual(values, expected)
            for mode in ("device", "mixed", "mixed-reverse"):
                with self.subTest(storage=mode, frames=n):
                    limits = (4, 4*len(expected)) if mode == "device" else None
                    pixels, values = self.render(change=calibrate, frames=n, storage=mode,
                                                 reads=len(expected), transfers=limits)
                    self.assertEqual(values, expected)
                    self.assertTrue(pixels == baseline)
        self.render(frames=12, storage="device", transfers=(0, 0))
