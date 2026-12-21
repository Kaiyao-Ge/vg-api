"""Build the Vulkan demo once, then check results and scheduling counters."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import tempfile
import unittest

import demo


class GpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo.build()

    def compute(self, source, *, dispatches=None, waits=None, arrays=None, fuse=True,
                indirect=None, reads=None, reference=False):
        with tempfile.TemporaryDirectory(dir=demo.BUILD) as tmp:
            out, log = Path(tmp), io.StringIO()
            with redirect_stdout(log):
                result = demo.render(source, out, "RTX", fuse=fuse, reference=reference)
            self.assertIsNone(result)
            self.assertFalse((out / "frame.rgba").exists())
            self.assertFalse(list(out.glob("*.png")))
            for name, expected in (("dispatches", dispatches), ("host_waits", waits), ("arrays", arrays),
                                   ("indirect", indirect), ("host_reads", reads)):
                if expected is not None:
                    self.assertRegex(log.getvalue(), rf"\b{name}={expected}\b")
            return [line for line in log.getvalue().splitlines()
                    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", line)]
