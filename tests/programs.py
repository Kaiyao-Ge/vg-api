"""The compiler as the tests use it: a source becomes a program to look at, or the files that a launcher runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .ir import Program
from .tools import emit


def text(source, place, **options):
    with TemporaryDirectory() as folder:
        emit(source, folder, "--after", place, **options)
        return (Path(folder) / f"{place}.ir").read_bytes().decode()


def analyze(source, **options):
    """Returns the program after the pass `logical`. It is the input of every target."""
    return Program(text(source, "logical", **options))


def parse(source, **options):
    """Returns the program after the pass `plan`, with its batches."""
    return Program(text(source, "plan", **options))


def products(source, **options):
    """What a launcher runs: the plan by lines, the shaders by name, the LLVM text of the CPU functions."""
    with TemporaryDirectory() as folder:
        emit(source, folder, **options)
        files = {path.name: path.read_bytes() for path in sorted(Path(folder).iterdir())}
    return SimpleNamespace(plan=files.get("plan.txt", b"").decode().splitlines(), files=files, host=files["app.ll"].decode(),
                           shaders={name.removesuffix(".spv"): files[name] for name in files if name.endswith(".spv")})
