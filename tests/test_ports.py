"""Offline smoke tests. Original projects and NumPy are optional, see tests/ports."""
from pathlib import Path
import re
import tempfile
import unittest

from . import tools
from .programs import products
from .test_app import APPLICATIONS, build, run


class PortTest(unittest.TestCase):
    def test_first_tape_and_constant_collision(self):
        first = tools.EXAMPLES/"micrograd/first/engine.vg"
        conflict = """Array<int> bins(256);
gpu void hist(){parallel for (int i:range(4)) bins[0]+=1;}
cpu void main(){hist();print(bins[0]);}"""
        for target in ("native","vulkan"):
            with self.assertRaisesRegex(ValueError, "E0103.*read-only"):
                products(first.read_text(encoding="utf8"),target=target)
            borrowed = first.read_text().replace("leaf(Tape t", "leaf(Tape& t").replace("leaf(t,", "leaf(&t,")
            products(borrowed, target=target)
            with self.assertRaisesRegex(ValueError,"E0203"):
                products(conflict,target=target)

    def test_standalone_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            for target in APPLICATIONS:
                for sample, cases in (
                    ("cuda-samples", [((),[7,3,14,32,32])]),
                    ("micrograd", [((),[18,12,.9033203125,.62652892388]),
                                   (("cubic",),[36,33,.9033203125,.62652892388])]),
                ):
                    with self.subTest(target=target, sample=sample):
                        exe = build(Path(tmp)/sample, tools.EXAMPLES/sample/"main.vg", target)
                        for args,expected in cases:
                            p = run(exe,target,*args)
                            self.assertEqual(p.returncode,0,p.stderr)
                            self.assertNotRegex(p.stdout+p.stderr,"VUID-|SYNC-HAZARD|Validation Error")
                            values = [float(s) for s in p.stdout.splitlines()
                                      if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?",s)]
                            self.assertEqual(len(values),len(expected),p.stdout)
                            for a,b in zip(values,expected):
                                self.assertAlmostEqual(a,b,delta=1e-6)
