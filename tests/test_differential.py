"""Small CI slice of the full three-target experiment."""
import os
import unittest

from .differential import check, generate, mismatch, shrink, variants
from .reference import evaluate


class DifferentialTest(unittest.TestCase):
    def test_seed_replay(self):
        for seed in range(12):
            source = generate(seed)
            self.assertEqual(source, generate(seed))
            trace, error = evaluate(source)
            self.assertIsNone(error)
            self.assertGreater(len(trace), 10)

    def test_compare_and_reduce(self):
        self.assertTrue(mismatch(([900001], None), ([900002], None)))
        self.assertFalse(mismatch(([1.000001], None), ([1.0], None)))
        self.assertTrue(mismatch(([], "E0201"), ([91], "E0201")))
        source = generate(12)
        reduced = shrink(source, lambda src: "trial(" in src and evaluate(src)[0])
        self.assertLess(len(reduced), len(source))
        self.assertTrue(evaluate(reduced)[0])

    def test_generated_program(self):
        targets = ["cpu-ref"]
        if os.environ.get("VG_TEST_CUDA"):
            targets.append("cuda")
        if os.environ.get("VG_TEST_VULKAN"):
            targets.append("vulkan")
        for target in targets:
            for options in variants(target, False):
                with self.subTest(target=target, options=options):
                    check("seed12", generate(12), target, options)
