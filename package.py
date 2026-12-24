#!/usr/bin/env python3
"""Make a folder that compiles and runs VG programs without CMake or a C++ compiler."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import demo

FILES = ("vg.py", "demo.py", "vg.cmd", "vg", "spec.md", "README.md", "runtime/symbols.def", "runtime/extern.c")
FOLDERS = ("compiler", "lib", "examples", "assets", "build/llvm")
UNUSED = shutil.ignore_patterns("__pycache__", "site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo",
                                "lib2to3", "ensurepip", "venv", "tcl*", "tk*", "_tkinter*", "_test*", "*.pem")


def package(out):
    if not (demo.HERE / "build/llvm/llvmlite").is_dir():
        raise ValueError("Install llvmlite in build/llvm first. See README.md")
    for target in ("native", "vulkan"):
        demo.build(target)
    shutil.rmtree(out / "build", ignore_errors=True)
    for name in FOLDERS:
        shutil.copytree(demo.HERE / name, out / name, dirs_exist_ok=True, ignore=UNUSED)
    for path in (out / "lib").glob("*.cpp"):
        path.unlink()  # They are part of the launchers, and a newer source asks for another build.
    shutil.copytree(demo.LAUNCHERS, out / "build/launchers")
    for name in FILES:
        (out / name).parent.mkdir(exist_ok=True)
        shutil.copy2(demo.HERE / name, out / name)
    if os.name == "nt":
        python = Path(sys.base_prefix)
        for name in ("Lib", "DLLs"):
            shutil.copytree(python / name, out / "python" / name, dirs_exist_ok=True, ignore=UNUSED)
        for path in (python / "python.exe", python / "LICENSE.txt", *python.glob("*.dll")):
            shutil.copy2(path, out / "python")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=demo.HERE / "dist/vg")
    try:
        package(cli.parse_args().out.resolve())
    except (ValueError, OSError) as error:
        sys.exit(str(error))
