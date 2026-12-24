"""Compare generated programs with the independent interpreter."""
import unittest

from .differential import check, generate, generate_values, mismatch, shrink, variants
from .reference import evaluate
from .test_app import APPLICATIONS


class DifferentialTest(unittest.TestCase):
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

    def test_generated_program(self):
        for target in APPLICATIONS:
            for options in variants(target, False):
                with self.subTest(target=target, options=options):
                    check("seed12", generate(12), target, options)
                for seed in (3, 7, 26):
                    with self.subTest(target=target, options=options, values=seed):
                        check(f"values{seed}", generate_values(seed), target, options)
