"""Compare generated programs with the independent interpreter."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .cases import each
from .differential import check, generate, generate_steady, generate_values, mismatch, observe, shrink, variants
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

    def test_steady_replay(self):
        for seed in range(6):
            source = generate_steady(seed)
            self.assertEqual(source, generate_steady(seed))
            self.assertIn("steady ", source)
            trace, error = evaluate(source.replace("steady ", ""))
            self.assertEqual(error, "E0201" if seed % 3 == 2 else None)
            self.assertEqual(trace[:3], [trace[0]]*3)
            self.assertEqual(trace[9], trace[0])

    def test_steady_diagnostic_difference_is_saved(self):
        def run(source, target, options, *, diagnostic):
            values, error = evaluate(source.replace("steady ", ""))
            if diagnostic and error and "steady " in source:
                error += " wrong iteration"
            return values, error

        source = generate_steady(2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(tools, "HERE", Path(tmp)), \
                patch("tests.differential.observe", run):
            with self.assertRaisesRegex(AssertionError, "wrong iteration"):
                check("steady2", source, "native", {})
            folder = Path(tmp) / "build/differential/steady2"
            self.assertEqual((folder / "original.vg").read_text(), source)
            reduced = (folder / "reduced.vg").read_text()
            self.assertEqual(reduced.count("    trial("), 1)
            self.assertEqual(evaluate(reduced.replace("steady ", ""))[1], "E0201")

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

    @each({"seed12": (generate(12),),
           # This initializer gives W0101. The later bounds error must still match byte for byte.
           "steady_warning": (generate_steady(2).replace("Array<int> saved", "steady Array<int> saved"),)}
          | {f"values{seed}": (generate_values(seed),) for seed in (3, 7, 26)}
          | {f"steady{seed}": (generate_steady(seed),) for seed in range(4)})
    def test_generated_program(self, name, source):
        for target in APPLICATIONS:
            for options in variants(target, False):
                with self.subTest(target=target, options=options):
                    check(name, source, target, options)
