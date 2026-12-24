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


def tree(folder, name):
    """The files of one folder, by their names in the package."""
    paths = {path.name: path for path in folder.iterdir()}
    for child in sorted(paths.keys() - UNUSED(folder, paths)):
        if paths[child].is_dir():
            yield from tree(paths[child], f"{name}/{child}")
        else:
            yield f"{name}/{child}", paths[child]


def package(out):
    if not (demo.HERE / "build/llvm/llvmlite").is_dir():
        raise ValueError("Install llvmlite in build/llvm first. See README.md")
    if any(out.is_relative_to(folder) for folder in (demo.LAUNCHERS, *map(demo.HERE.joinpath, FOLDERS))):
        raise ValueError(f"{out} is inside a folder that belongs to the package. Choose another one")
    for target in ("native", "vulkan"):
        demo.build(target)
    files = {name: demo.HERE / name for name in FILES}
    for name in FOLDERS:
        files.update(tree(demo.HERE / name, name))
    for path in (demo.HERE / "lib").glob("*.cpp"):
        del files["lib/" + path.name]  # They are part of the launchers, and a newer source asks for another build.
    files.update(tree(demo.LAUNCHERS, "build/launchers"))
    if os.name == "nt":
        python = Path(sys.base_prefix)
        for name in ("Lib", "DLLs"):
            files.update(tree(python / name, "python/" + name))
        for path in (python / "python.exe", python / "LICENSE.txt", *python.glob("*.dll")):
            files["python/" + path.name] = path
    demo.publish(files, out, "VG package")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=demo.HERE / "dist/vg")
    try:
        package(cli.parse_args().out.resolve())
    except (ValueError, OSError) as error:
        sys.exit(str(error))
