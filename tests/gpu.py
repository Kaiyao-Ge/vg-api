"""Build the Vulkan demo once, then check results and scheduling counters."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import tempfile
import unittest

import demo

STORAGE = os.environ.get("VG_TEST_STORAGE", "device")  # llvmpipe has no memory of its own and needs "mapped".
# The layer of Ubuntu 24.04 reports a read after write in the depth resolve that ends a pass. Newer ones do not.
RESOLVES = {"VK_LAYER_MESSAGE_ID_FILTER": "0xe4d96472"} if "VG_OLD_LAYER" in os.environ else {}


class GpuTest(unittest.TestCase):
    device = os.environ.get("VG_TEST_VULKAN", "RTX")

    @classmethod
    def setUpClass(cls):
        demo.build()

    def assertPixel(self, pixel, expected):
        """Devices may differ by one step when they convert to sRGB."""
        self.assertEqual(len(pixel), len(expected))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(pixel, expected)), 1, (list(pixel), expected))

    def execute(self, source, storage=STORAGE, **options):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp, redirect_stdout(io.StringIO()) as log:
            image = demo.render(source, Path(tmp), self.device, storage=storage, **options)
        text = log.getvalue()
        values = [int(s) for s in text.splitlines() if re.fullmatch(r"-?\d+", s)]
        stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", text)}
        if storage == "device":
            self.assertEqual(stats["mapped_arrays"], 0)
            self.assertEqual(stats["device_arrays"], stats["arrays"])
        return image, values, stats

    def run_program(self, source, storage=STORAGE, **options):
        _, values, stats = self.execute(source, storage, **options)
        return values, stats

    def compute(self, source, *, dispatches=None, waits=None, arrays=None, fuse=True,
                indirect=None, reads=None, reference=False):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            out, log = Path(tmp), io.StringIO()
            with redirect_stdout(log):
                result = demo.render(source, out, self.device, fuse=fuse, reference=reference)
            self.assertIsNone(result)
            self.assertFalse((out / "frame.rgba").exists())
            self.assertFalse(list(out.glob("*.png")))
            for name, expected in (("dispatches", dispatches), ("host_waits", waits), ("arrays", arrays),
                                   ("indirect", indirect), ("host_reads", reads)):
                if expected is not None:
                    self.assertRegex(log.getvalue(), rf"\b{name}={expected}\b")
            return [line for line in log.getvalue().splitlines()
                    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", line)]
