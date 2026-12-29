"""The native row scheduler without a compiler, a module or a device."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class RowTest(unittest.TestCase):
    def test_row_team(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / ("rows.exe" if os.name == "nt" else "rows")
            subprocess.run([os.environ.get("CXX", "g++" if os.name == "nt" else "c++"),
                            "-std=c++20", "-pthread", Path(__file__).with_name("rows.cpp"),
                            "-o", exe], check=True, timeout=60)
            env = os.environ.copy()
            env.pop("VG_THREADS", None)
            subprocess.run([exe], check=True, timeout=30, env=env)
            subprocess.run([exe], check=True, timeout=30, env=env | {"VG_THREADS": "1"})
