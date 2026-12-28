"""Run programs with Vulkan and check results and scheduling counters."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from . import tools

DEVICE = os.environ.get("VG_TEST_VULKAN")
APPLICATIONS = tuple(os.environ.get("VG_TEST_TARGETS", "").split()) or ("native", *["vulkan"]*bool(DEVICE))
STORAGE = os.environ.get("VG_TEST_STORAGE", "device")  # llvmpipe has no separate device memory and needs "mapped".
# The layer of Ubuntu 24.04 reports a read after write in the depth resolve that ends a pass. Newer ones do not.
RESOLVES = {"VK_LAYER_MESSAGE_ID_FILTER": "0xe4d96472"} if "VG_OLD_LAYER" in os.environ else {}


class GpuTest(unittest.TestCase):
    device = os.environ.get("VG_TEST_VULKAN", "RTX")

    def assertPixel(self, pixel, expected):
        """Devices may differ by one step when they convert to sRGB."""
        self.assertEqual(len(pixel), len(expected))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(pixel, expected)), 1, (list(pixel), expected))

    def render(self, source, out, **options):
        with redirect_stdout(io.StringIO()) as log:
            image = tools.render(source, out, self.device, **options)
        self.assertIn("dispatches=", log.getvalue())
        self.assertNotRegex(log.getvalue(), "VUID-|SYNC-HAZARD|Validation Error")
        return image, log.getvalue()

    def execute(self, source, storage=STORAGE, **options):
        with tempfile.TemporaryDirectory() as tmp:
            image, text = self.render(source, Path(tmp), storage=storage, **options)
        values = [int(s) for s in text.splitlines() if re.fullmatch(r"-?\d+", s)]
        stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", text)}
        if storage == "device":
            self.assertEqual(stats["mapped_arrays"], 0)
            self.assertEqual(stats["device_arrays"], stats["arrays"])
        return image, values, stats

    def run_program(self, source, storage=STORAGE, **options):
        _, values, stats = self.execute(source, storage, **options)
        return values, stats

    def report(self, source, targets=APPLICATIONS):
        """Run a program that fails. Returns what it prints and the error, which depend on neither target nor fusion."""
        found = set()
        for target in targets:
            for fuse in (True, False):
                with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                        self.assertRaises(subprocess.CalledProcessError) as failed:
                    tools.render(source, Path(tmp), self.device if target == "vulkan" else "", target=target, fuse=fuse)
                before, error = failed.exception.stdout.split("VG E", 1)
                values = tuple(int(s) for s in before.splitlines() if re.fullmatch(r"-?\d+", s))
                found.add((values, "E" + error.replace("GPU array", "Array").strip()))
        self.assertEqual(len(found), 1, found)
        return found.pop()

    def compute(self, source, *, dispatches=None, waits=None, arrays=None, fuse=True,
                indirect=None, reads=None, reference=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result, log = self.render(source, out, fuse=fuse, reference=reference)
            self.assertIsNone(result)
            self.assertFalse((out / "frame.rgba").exists())
            self.assertFalse(list(out.glob("*.png")))
            for name, expected in (("dispatches", dispatches), ("host_waits", waits), ("arrays", arrays),
                                   ("indirect", indirect), ("host_reads", reads)):
                if expected is not None:
                    self.assertRegex(log, rf"\b{name}={expected}\b")
            return [line for line in log.splitlines()
                    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", line)]
