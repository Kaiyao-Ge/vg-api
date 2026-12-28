"""Compare generated programs with the independent interpreter."""
import subprocess
import unittest
from unittest.mock import patch

from . import tools
from .cases import each
from .differential import check, generate, generate_values, mismatch, observe, shrink, variants
from .gpu import APPLICATIONS, GpuTest
from .reference import evaluate


class DifferentialTest(unittest.TestCase):
    def test_validation_errors_survive_an_expected_failure(self):
        def fail(*args):
            return subprocess.CompletedProcess([], 1, b"VUID-simulated\nVG E0201  Array index out of bounds\n")
        with patch.object(tools, "emit"), patch.object(tools, "start", fail):
            with self.assertRaisesRegex(RuntimeError, "VUID-simulated"):
                GpuTest().report("", ["vulkan"])
            with self.assertRaisesRegex(RuntimeError, "VUID-simulated"):
                observe("", "vulkan", {})

    def test_seed_replay(self):
        for seed in range(12):
            source = generate(seed)
            self.assertEqual(source, generate(seed))
            trace, error = evaluate(source)
            self.assertIsNone(error)
            self.assertGreater(len(trace), 10)

    def test_value_programs(self):
        found = []
        for seed in range(60):
            source = generate_values(seed)
            self.assertEqual(source, generate_values(seed))
            trace, error = evaluate(source)
            found.append(error)
            self.assertGreater(len(trace), 10)
        self.assertEqual(set(found), {None, "E0103", "E0202"})
        self.assertGreater(found.count(None), 30)

    def test_compare_and_reduce(self):
        self.assertTrue(mismatch(([900001], None), ([900002], None)))
        self.assertFalse(mismatch(([1.000001], None), ([1.0], None)))
        self.assertTrue(mismatch(([], "E0201"), ([91], "E0201")))
        self.assertFalse(mismatch(([91, 92], "E0202"), ([], "E0202")))
        self.assertTrue(mismatch(([91, 92], "E0202"), ([91], "E0202")))
        source = generate(12)
        reduced = shrink(source, lambda src: "trial(" in src and evaluate(src)[0])
        self.assertLess(len(reduced), len(source))
        self.assertTrue(evaluate(reduced)[0])

    @each({"seed12": (generate(12),)} | {f"values{seed}": (generate_values(seed),) for seed in (3, 7, 26)})
    def test_generated_program(self, name, source):
        for target in APPLICATIONS:
            for options in variants(target, False):
                with self.subTest(target=target, options=options):
                    check(name, source, target, options)
