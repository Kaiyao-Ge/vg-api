"""What print writes for each kind of number. docs/library.md shows the same values."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from . import tools
from .differential import launched
from .gpu import APPLICATIONS, DEVICE

NUMBERS = {"0.1": "0.1", "1.0": "1", "100000.0": "100000", "1234567.0": "1.23457e+06", "123456789.0": "1.23457e+08",
           "0.000012345678": "1.23457e-05", "1e-7": "1e-07", "1.0/3.0": "0.333333", "-2.5": "-2.5",
           "16777217": "16777217", "-2147483647 - 1": "-2147483648"}


class PrintTest(unittest.TestCase):
    def test_numbers(self):
        """A float has six significant digits, no trailing zeros and an exponent where it is shorter."""
        prints = " ".join(f"print({n});" for n in NUMBERS)
        source = launched('cpu void main() { print("first"); %s print("last"); }' % prints)
        for target in APPLICATIONS:
            with self.subTest(target=target):
                with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
                    tools.render(source, Path(tmp), DEVICE or "", target=target)
                lines = output.getvalue().splitlines()
                self.assertEqual(lines[lines.index("first") + 1:lines.index("last")], list(NUMBERS.values()))
