"""Build, run or test VG applications."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import demo
from demo import update
from compiler.codegen import HOST, emit
from compiler.frontend import LIB, parse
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
    provided = (demo.HERE / "runtime/symbols.def").read_text()
    required = [f"-Wl,--require-defined=vg_ext_{name}" for name, fn in ir.functions.items()
                if fn.external is not None and f"VG(vg_ext_{name})" not in provided]
    subprocess.run([compiler("CXX", "g++", "c++", "clang++"), "-shared", *static, *required, *objects, "-o",
                    folder / ("native.dll" if os.name == "nt" else "native.so")], check=True)


def package(ir, source, out, target, sources):
    """A program is a copy of the launcher beside its code, shaders and meshes."""
    resources = out / "resources"
    exe = out / (source.stem + demo.EXE.suffix)
    launcher = demo.launcher(target)
    code = demo.compile_object(ir, bool(sources))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        demo.compile_program(ir, folder, source)
        (folder / "app.o").write_bytes(code)
        if sources:
            link_library(ir, sources, folder)
        shutil.rmtree(resources, ignore_errors=True)
        resources.mkdir(parents=True)
        for path in folder.iterdir():
            if path.suffix in (".spv", ".bin", ".txt", ".dll", ".so") or path.name == "app.o":
                shutil.copyfile(path, resources / path.name)
    for dll in launcher.parent.glob("*.dll"):
        shutil.copy2(dll, out)
    shutil.copy2(launcher, exe)
    return exe


def build(source, target, out, native, dump_plan=False, direct=False):
    source = source.resolve()
    ir = parse(source.read_text(encoding="utf8"), source_path=source, target="cpu-ref" if target == "native" else target)
    ir.direct = direct
    if dump_plan:
        for i, batch in enumerate(ir.plan):
            op = batch.loops[0]
            site = op.site.label() if op.site else batch.function
            size = ""
            if ir.target == "cpu-ref":
                from compiler.compute import dispatch_shape
                count = dispatch_shape(ir, batch)[0]
                size = " extent=" + count.dump()
            print(f"kernel={i} {op.op} {op.name} {site}{size}", *(f"{a}:{m}" for a, _, m in batch.arrays))
            for decision in batch.storage_plan():
                print(f"  {site} {decision}")
            if batch.tests:
                sizes = {Op("global", I32, name=n): length for n, length in ir.axes.items()}
                tests = (emit(substitute(t, sizes), HOST).replace("v_", "") for t in batch.tests)
                print(f"  {site} no bounds checks if", " && ".join(tests))
        if not ir.plan:
            print("host only")
        sys.stdout.flush()
    sources = [p.resolve() for p in native]
    out = out.resolve()
    if target != "cpu-ref":
        return package(ir, source, out, target, sources)
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    cache = demo.HERE / "build/apps" / target / key
    cache.mkdir(parents=True, exist_ok=True)
    uses_args = any(name in ir.functions and ir.functions[name].external is not None
                    for name in ("argumentCount", "argument"))
    for module in ("system", "input", "image"):
        path = LIB / (module + ".vg")
        if path in ir.files:
            sources.append(path.with_suffix(".cpp"))
    png = LIB / "image.cpp" in sources
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        assets = Path(tmp)
        host = demo.compile_program(ir, assets, source)
        update(cache / "app.hpp", f"""constexpr auto defaultMode = vg::Mode::Compute;
constexpr bool usesArguments = {str(uses_args).lower()};
struct Program : Host {{
  vg_context& native;
{host}
}};
""")
        update(cache / "vg_native.h", header(ir))
        demo.cmake("-S", demo.HERE / "runtime/app", "-B", cache, "-G", "Ninja",
                   "-DCMAKE_BUILD_TYPE=Release", "-DVG_TARGET=" + target,
                   "-DVG_PNG=" + ("ON" if png else "OFF"),
                   "-DVG_NATIVE_SOURCES=" + ";".join(p.as_posix() for p in sources))
        demo.cmake("--build", cache, "--target", "application")
        out.mkdir(exist_ok=True, parents=True)
        exe = out / (source.stem + demo.EXE.suffix)
        product = cache
        if os.name == "nt" and png:
            product = assets / "bin"
            demo.cmake("--install", cache, "--prefix", product)
            for dll in product.glob("*.dll"):
                shutil.copy2(dll, out)
        shutil.copy2(product / ("application" + demo.EXE.suffix), exe)
    return exe


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("run", "build"):
        cmd = commands.add_parser(command)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--target", choices=(*TARGETS, "native"), default="vulkan")
        cmd.add_argument("--dump-plan", action="store_true", help="Show dispatches, origins and array access")
        cmd.add_argument("--direct-spirv", action="store_true",
                         help="Write shaders without glslc (experimental)")
        cmd.add_argument("--native", type=Path, action="append", default=[], help="Add a C or C++ source file")
        cmd.add_argument("--out", type=Path, help="Application directory")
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
        return subprocess.call([sys.executable, "-B", "-m", "unittest", "discover", "-bv", "-s", "tests", "-t", "."],
                               cwd=demo.HERE)
    out = args.out or demo.HERE / "dist" / args.target / args.source.stem
    exe = build(args.source, args.target, out, args.native, args.dump_plan, args.direct_spirv)
    if args.command == "run":
        return subprocess.call([exe, *argv[cut+1:]])
    print(exe)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except subprocess.CalledProcessError:
        sys.exit(1)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
