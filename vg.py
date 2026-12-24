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
from compiler.codegen import HOST, emit
from compiler.frontend import LIB, parse
from compiler.ir import I32, Op
from compiler.native import header
from compiler.streams import substitute
from compiler.targets import TARGETS


def update(path, text):
    data = text.encode("utf8")
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def link_native(ir, cache, exe, sources, uses_args):
    # llvmlite is optional. The other build paths never import LLVM.
    if (demo.HERE / "build/llvm/llvmlite").is_dir():
        sys.path.insert(0, str(demo.HERE / "build/llvm"))
    try:
        from compiler.aot import compile_object
    except ModuleNotFoundError as exc:
        if exc.name != "llvmlite":
            raise
        raise ValueError("Install llvmlite with python -m pip install --target build/llvm llvmlite==0.48.0")
    runtime = demo.HERE / "build/aot/cpu-ref"
    obj = cache / "app.obj"
    obj.write_bytes(compile_object(ir, uses_args))
    demo.cmake("-S", demo.HERE / "runtime/app", "-B", runtime, "-G", "Ninja",
               "-DCMAKE_BUILD_TYPE=Release", "-DVG_TARGET=cpu-ref", "-DVG_AOT=ON")
    demo.cmake("--build", runtime, "--target", "vg_aot")
    # CMake may record the compiler as either STRING or FILEPATH.
    config = {}
    for line in (runtime/"CMakeCache.txt").read_text(encoding="utf8").splitlines():
        key, sep, value = line.partition("=")
        if sep and ":" in key and not key.startswith(("#", "//")):
            config[key.split(":", 1)[0]] = value
    compiler = config["CMAKE_CXX_COMPILER"]
    libs = [runtime/"libvg_aot.a"]
    for module in ("input", "image"):
        if LIB / (module + ".vg") in ir.files:
            sources.append(LIB / (module + ".cpp"))
    if LIB / "image.cpp" in sources:
        libs.extend(["-lpng", "-lz"])
    flags = ["-municode", "-static"] if os.name == "nt" else []
    update(cache/"vg_native.h", header(ir))
    subprocess.run([compiler, *flags, "-std=c++20", "-O3", "-I", cache, "-I", demo.HERE/"runtime",
                    obj, *sources, *libs, "-o", exe], check=True)
    if os.name == "nt" and LIB / "image.cpp" in sources:
        # MinGW can expose import libraries even under -static.
        tools = Path(compiler).parent
        for pattern in ("libpng*.dll", "zlib*.dll", "libz-*.dll"):
            for dll in tools.glob(pattern):
                shutil.copy2(dll, exe.parent)


def build(source, target, out, native, dump_plan=False, direct=False):
    source = source.resolve()
    ir = parse(source.read_text(encoding="utf8"), source_path=source, target="cpu-ref" if target == "native" else target)
    ir.direct |= direct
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
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    cache = demo.HERE / "build/apps" / target / key
    cache.mkdir(parents=True, exist_ok=True)
    mode = ("Window" if ir.interactive else "Offscreen") if ir.graphics else "Compute"
    uses_args = any(name in ir.functions and ir.functions[name].external is not None
                    for name in ("argumentCount", "argument"))
    sources = [p.resolve() for p in native]
    if target == "native":
        out = out.resolve()
        out.mkdir(exist_ok=True, parents=True)
        exe = out / (source.stem + demo.EXE.suffix)
        link_native(ir, cache, exe, sources, uses_args)
        return exe
    for module in ("system", "input", "image"):
        path = LIB / (module + ".vg")
        if path in ir.files or (module == "image" and ir.graphics):
            sources.append(path.with_suffix(".cpp"))
    png = LIB / "image.cpp" in sources
    if any(mesh.path and not (source.parent / mesh.path).exists() for mesh in ir.meshes.values()):
        demo.build()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        assets = Path(tmp)
        host = demo.compile_program(ir, assets, source)
        if host is None:
            host = """void vgInit() {}
void main() {
  if (nextFrame())
    for (size_t i=0; i<vg.batchCount; ++i) vg.launch(i, 0, {}, {}, "<static>");
}"""
        update(cache / "app.hpp", f"""constexpr auto defaultMode = vg::Mode::{mode};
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
        out = out.resolve()
        out.mkdir(exist_ok=True, parents=True)
        exe = out / (source.stem + demo.EXE.suffix)
        for path in assets.iterdir():
            if path.suffix in (".spv", ".bin", ".txt"):
                (out / "resources").mkdir(exist_ok=True)
                shutil.copyfile(path, out / "resources" / path.name)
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
                         help="Write compute shaders without glslc (experimental)")
        cmd.add_argument("--native", type=Path, action="append", default=[], help="Link a C or C++ source file")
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
