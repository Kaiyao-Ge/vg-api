"""The compiler as the tests use it. They see a program that was read from its text, or what the compiler makes of it."""
from itertools import pairwise
from pathlib import Path
import tempfile

import demo
from compiler import aot, codegen, frontend
from compiler.native import header, module_header
from compiler.text import read, show, write
from demo import compile_object


def analyze(source, **options):
    return read(write(frontend.analyze(source, **options)))


def parse(source, **options):
    return read(write(frontend.parse(source, **options)))


def specialize(program, *options):
    return read(write(frontend.specialize(program, *options)))


def products(program, overrides=None):
    """The plan, shaders, meshes and first values, which only the GPU needs, then the LLVM text of the CPU functions."""
    files = codegen.assets(program, overrides) if program.target == "vulkan" else ([], {}, {}, b"")
    return *files, aot.assembly(program)


def lower(source, overrides=None, **options):
    return products(parse(source, **options), overrides)


def follow(program, start, end, options):
    """What the compiler writes from this place on: the text of each place, then the products or an error."""
    found, places = {}, frontend.PLACES
    try:
        if start != "source":
            found[start + ".ir"] = show(start, program).encode()
        for start, stop in pairwise(places[places.index(start):places.index(end)+1]):
            program = frontend.compile(program, start, stop, **options)
            found[stop + ".ir"] = show(stop, program).encode()
        if end == "plan":
            with tempfile.TemporaryDirectory() as tmp:
                if program.target == "vulkan":
                    demo.write_assets(program, Path(tmp), options.get("source_path") or demo.EXAMPLE)
                found |= {path.name: path.read_bytes() for path in Path(tmp).iterdir()}
            if program.exports:
                found["vg_native.h"], found["vg_module.hpp"] = header(program).encode(), module_header(program).encode()
            # Compiling this text would take longer than everything else.
            found["app.ll"] = aot.listing(program).encode()
    except Exception as error:
        kind = "error" if isinstance(error, (OSError, ValueError)) else "crash"
        found[kind] = f"{type(error).__name__}: {error}".encode()
    return found
