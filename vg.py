"""Build, run or test VG applications."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import demo
from compiler import text
from compiler.frontend import PLACES, compile, parse, read
from compiler.ir import I32, Op
from compiler.native import header
from compiler.streams import substitute
from compiler.targets import TARGETS


def compiler(variable, *names):
    """The user's own compiler, for the user's own C and C++ files."""
    found = os.environ.get(variable) or next(filter(None, map(shutil.which, names)), None)
    if not found:
        raise ValueError(f"extern cpu functions need a compiler. Set {variable} to one that takes GCC options")
    return found


def link_library(ir, sources, folder):
    """Compile the user's extern cpu functions into one library that the launcher loads."""
    (folder / "vg_native.h").write_text(header(ir), encoding="utf8")
    objects = []
    for i, path in enumerate((demo.HERE / "runtime/extern.c", *sources)):
        c = path.suffix.lower() == ".c"
        tool = compiler("CC", "gcc", "cc", "clang") if c else compiler("CXX", "g++", "c++", "clang++")
        objects.append(folder / f"{i}.o")
        subprocess.run([tool, "-std=" + ("c11" if c else "c++20"), "-O3", "-fPIC", "-I", folder,
                        "-I", demo.HERE / "runtime", "-c", path, "-o", objects[-1]], check=True)
    static = ["-static", "-Wl,--export-all-symbols"] if os.name == "nt" else []
    # A missing definition should stop the build, not the finished program.
    required = [f"-Wl,--require-defined=vg_ext_{name}" for name, fn in ir.functions.items()
                if fn.external is not None and not fn.provided]
    library = folder / ("native.dll" if os.name == "nt" else "native.so")
    subprocess.run([compiler("CXX", "g++", "c++", "clang++"), "-shared", *static, *required, *objects, "-o", library],
                   check=True)
    return library


def products(ir, source, folder):
    """The files that a launcher loads."""
    (folder / "app.o").write_bytes(demo.compile_object(ir))
    if ir.target == "vulkan":
        demo.write_assets(ir, folder, source)


def package(ir, source, out, sources):
    """A program is a copy of the launcher beside its code, shaders and meshes."""
    exe = source.stem + demo.EXE.suffix
    launcher = demo.launcher(ir.target)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        products(ir, source, folder)
        files = {exe: launcher, **{dll.name: dll for dll in launcher.parent.glob("*.dll")}}
        files.update(("resources/" + path.name, path) for path in folder.iterdir())
        if sources:
            library = link_library(ir, sources, folder)
            files["resources/" + library.name] = library
        demo.publish(files, out, exe)
    return out / exe


def emit(source, out, after, **options):
    """Write the products of a program, or its text at one place. The source can be such a text too."""
    source, start = source.resolve(), "source"
    if source.suffix == ".ir":
        start = source.stem
        if start not in text.ENTRIES:
            raise ValueError(f"{source.name}: a program continues from {', '.join(text.ENTRIES)}")
        if after and PLACES.index(after) < PLACES.index(start):
            raise ValueError(f"{source.name}: {after} comes earlier")
        program = text.read(source.read_bytes().decode())
    else:
        program = read(source)
    program = compile(program, start, after or "plan", source_path=source, **options)
    out.mkdir(parents=True, exist_ok=True)
    if after:
        (out / f"{after}.ir").write_bytes(text.show(after, program).encode())
        return
    if program.exports:
        demo.emit_module(program, out, source)
    else:
        products(program, source, out)
    from compiler import aot  # Now llvmlite is there.
    (out / "app.ll").write_bytes(aot.listing(program).encode())


def build(source, target, out, native, dump_plan=False):
    source = source.resolve()
    ir = parse(read(source), source_path=source, target=target)
    if dump_plan:
        for i, batch in enumerate(ir.plan):
            op = batch.loops[0]
            site = op.site.label() if op.site else batch.function
            size = f" extent={op.args[1].dump()}" if ir.target == "native" else ""
            print(f"kernel={i} {op.op} {op.name} {site}{size}", *(f"{a}:{m}" for a, _, m in batch.arrays))
            for decision in batch.storage_plan():
                print(f"  {site} {decision}")
            if batch.tests:
                sizes = {Op("global", I32, name=n): length for n, length in ir.axes.items()}
                tests = (substitute(t, sizes).dump() for t in batch.tests)
                print(f"  {site} no bounds checks if", " && ".join(tests))
        if not ir.plan:
            print("host only")
        sys.stdout.flush()
    sources = [p.resolve() for p in native]
    out = out.resolve()
    for name, fn in ir.functions.items():
        if fn.external is not None and not fn.provided and not sources:
            raise ValueError(f"extern cpu {name} has no definition. Pass its C or C++ file with --native")
    return package(ir, source, out, sources)


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("run", "build"):
        cmd = commands.add_parser(command)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--target", choices=TARGETS, default="vulkan",
                         help="Where gpu functions run. A program without any runs on the CPU")
        cmd.add_argument("--dump-plan", action="store_true", help="Show dispatches, origins and array access")
        cmd.add_argument("--native", type=Path, action="append", default=[], help="Add a C or C++ source file")
        cmd.add_argument("--out", type=Path, help="Folder that this application owns")
    cmd = commands.add_parser("emit", help="Write what the compiler makes, for VG developers")
    cmd.add_argument("source", type=Path, help="A program, or its text at " + ", ".join(text.ENTRIES))
    cmd.add_argument("--target", choices=TARGETS, default="vulkan")
    cmd.add_argument("--export", dest="exports", nargs="+", default=(), help="Make a C++ module for these entries")
    cmd.add_argument("--no-fuse", dest="fuse", action="store_false",
                     help="Disable loop inference, fusion and draw grouping")
    cmd.add_argument("--reference", action="store_true", help="Use sequential VG definitions for integer sums and scans")
    cmd.add_argument("--after", choices=PLACES[1:], help="Stop there and write the program as text")
    cmd.add_argument("--out", type=Path, required=True)
    commands.add_parser("test")
    cut = argv.index("--") if "--" in argv else len(argv)
    args = cli.parse_args(argv[:cut])
    if cut < len(argv) and args.command != "run":
        cli.error("Only vg run accepts application arguments after --")
    if args.command == "test":
        if os.name == "nt":
            os.environ.setdefault("VG_TEST_VULKAN", "RTX")
            os.environ.setdefault("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            os.environ.setdefault("VK_LAYER_VALIDATE_SYNC", "1")
        return subprocess.call([sys.executable, "-B", "-m", "tests"], cwd=demo.HERE)
    if args.command == "emit":
        emit(args.source, args.out, args.after, target=args.target, exports=args.exports, fuse=args.fuse,
             reference=args.reference)
        return 0
    out = args.out or demo.HERE / "dist" / args.target / args.source.stem
    exe = build(args.source, args.target, out, args.native, args.dump_plan)
    if args.command == "run":
        code = subprocess.call([exe, *argv[cut+1:]])
        demo.explain(code)
        return code
    print(exe)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # The code page of the console may lack a character of a path.
    try:
        sys.exit(main(sys.argv[1:]))
    except subprocess.CalledProcessError:
        sys.exit(1)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
