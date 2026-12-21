"""Regression coverage for alternating generated host programs."""
import demo
from .gpu import GpuTest


class HostBuildTest(GpuTest):
    def test_switching_programs_preserves_both_native_builds(self):
        a, b = [(demo.EXAMPLES / name).read_text(encoding="utf-8")
                for name in ("arrays.vg", "chain.vg")]

        def executable(source):
            return demo.host_executable(demo.lower(source)[-1])

        first = executable(a)
        stamp = first.stat().st_mtime_ns
        second = executable(b)
        self.assertNotEqual(first, second)
        self.assertTrue(second.is_file())
        self.assertEqual(executable(a), first)
        self.assertEqual(first.stat().st_mtime_ns, stamp)
        self.assertEqual(self.compute(a), ["84"])
        self.assertEqual(self.compute(b), ["129", "66"])
        self.assertEqual(self.compute(a), ["84"])
        self.assertEqual(first.stat().st_mtime_ns, stamp)
