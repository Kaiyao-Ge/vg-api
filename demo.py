"""Compile and run a trusted VG program."""
import argparse
from contextlib import closing, contextmanager
import filecmp
from functools import cache
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import zlib

from compiler import codegen
from compiler.compute import host_code
from compiler.frontend import LIB, analyze, parse
from compiler.native import header, module_header
from compiler.targets import TARGETS

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("VG_BUILD_DIR", HERE / "build")).resolve() / "vg"
LAUNCHERS = BUILD.parent / "launchers"
EXAMPLES = HERE / "examples"
EXAMPLE = EXAMPLES / "courtyard.vg"
EXE = Path("vg.exe" if os.name == "nt" else "vg")
MANIFEST = "vg-files.txt"
STAGE = "vg-files.new"
if (HERE / "build/llvm/llvmlite").is_dir():
    sys.path.insert(0, str(HERE / "build/llvm"))


def lower(source, overrides=None, *, fuse=True, reference=False, target="vulkan"):
    return codegen.lower(parse(source, fuse=fuse, reference=reference, target=target), overrides)


def build_dir(target):
    return BUILD if target == "vulkan" else BUILD.parent / ("vg-" + target)


def update(path, text):
    data = text.encode("utf8")
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def move(path, new):
    """Windows keeps a program for a moment after it ended, for example to scan it."""
    for pause in (0.1, 0.4, 1):
        try:
            return os.replace(path, new)
        except PermissionError:
            time.sleep(pause)
    os.replace(path, new)


def publish(files, out, owner):
    """Copy {name: source} into a folder. Only the files that an earlier build of the same owner listed are replaced."""
    with alone(out):
        manifest = out / MANIFEST
        first, *old = manifest.read_text(encoding="utf8").splitlines() if manifest.is_file() else [None]
        stage, killed = out / STAGE, STAGE in old
        old = [name for name in old if name != STAGE]
        if (first != owner and out.is_dir() and any(out.iterdir())
                or stage.exists() and not killed
                or any((out / name).exists() for name in files.keys() - set(old))
                or any((out / name).is_dir() for name in old)
                or any(p.exists() and not p.is_dir()
                       for p in {p for name in [*old, *files] for p in (out / name).parents})):
            raise ValueError(f"{out} holds files that no earlier build of {owner} wrote. "
                             "Choose another output folder (--out of vg.py)")

        def record(names):
            manifest.write_text("\n".join([owner, *dict.fromkeys(names)]), encoding="utf8")

        names, done = sorted(files, key=lambda name: name.count("/")), []
        out.mkdir(parents=True, exist_ok=True)
        record([*old, *names, STAGE])  # A killed build leaves the list of both, and its stage to the next one.
        try:
            if killed and stage.exists():
                shutil.rmtree(stage)
            # Not a folder from tempfile: that one is private, and files keep their permissions when they move.
            stage.mkdir()
            for name in names:
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(files[name], stage / name)
            # The program comes before its resources: it cannot be replaced while it runs, and then nothing has changed.
            for name in names:
                (out / name).parent.mkdir(parents=True, exist_ok=True)
                move(stage / name, out / name)
                done.append(name)
            for name in set(old) - files.keys():
                (out / name).unlink(missing_ok=True)
            old = []
        finally:
            shutil.rmtree(stage, ignore_errors=True)
            record(old + done + [STAGE] * stage.exists())  # After a failure the list still names the old files.


def cmake(*args):
    if not (HERE / "CMakeLists.txt").is_file():
        raise ValueError("This VG package has no C++ sources. --target cpu-ref needs the VG source tree")
    result = subprocess.run(["cmake", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace")
    if result.returncode or "warning" in result.stdout.lower():
        sys.stderr.write(result.stdout)
    result.check_returncode()


@contextmanager
def alone(folder):
    """Writers of one shared folder take turns, also between processes. The system frees the lock if its process ends.

    The lock file is not in the folder, which may belong to the user. Do not nest these locks: two builds could then
    wait for each other."""
    name = hashlib.sha256(os.path.normcase(folder.resolve()).encode()).hexdigest()[:24]
    path = Path(tempfile.gettempdir()) / f"vg-{name}.lock"
    with closing(sqlite3.connect(path, timeout=3600, isolation_level=None)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        yield


def changed():
    """When the sources of the launchers were last saved. In a release this is before the launchers were built."""
    sources = [*(HERE / "runtime").rglob("*.*"), *LIB.glob("*.cpp")]
    return max((path.stat().st_mtime_ns for path in sources), default=0)


@cache
@alone(BUILD.parent)
def build(target="vulkan"):
    """Bring the runtime up to date. Only VG developers and the cpu-ref target need this."""
    folder = build_dir(target)
    folder.mkdir(parents=True, exist_ok=True)
    if target == "cpu-ref":
        cmake("-S", HERE, "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DVG_TARGET=" + target)
        return cmake("--build", folder, "--target", "vg_runtime", "vg_cli")
    stamp = changed()
    # CMake cannot reuse a folder that was configured from another source folder.
    folder = BUILD.parent / ("launcher-" + target)
    folder.mkdir(exist_ok=True)
    services = "".join(f'import "{(LIB / name).as_posix()}.vg";\n' for name in ("system", "input", "image"))
    update(folder / "vg_native.h", header(parse(services + "cpu void main() {}")))
    cmake("-S", HERE / "runtime/app", "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DVG_AOT=ON",
          "-DVG_TARGET=" + ("vulkan" if target == "vulkan" else "cpu-ref"))
    goals = ("application", "sample_assets") if target == "vulkan" else ("application",)
    cmake("--build", folder, "--target", *goals)
    files = [folder / "vg/courtyard.bin"] if target == "vulkan" else []
    if os.name == "nt":
        cmake("--install", folder, "--prefix", folder / "bin")
        files += (folder / "bin").glob("*.dll")
    LAUNCHERS.mkdir(exist_ok=True)
    # The launcher comes last and all at once: another process may start it as soon as it is there.
    for path in [*files, folder / ("application" + EXE.suffix)]:
        new = LAUNCHERS / path.name.replace("application", target)
        # Windows cannot replace a launcher while another process runs it.
        if not new.is_file() or not filecmp.cmp(path, new, shallow=False):
            os.replace(shutil.copy2(path, folder / "new"), new)
    # It is as new as the sources that CMake found, even if they gave the same program. A later one needs a new build.
    os.utime(new, ns=(stamp, stamp))


def launcher(target):
    """The prebuilt program that loads and runs compiled VG code."""
    path = LAUNCHERS / (target + EXE.suffix)
    if not path.is_file() or path.stat().st_mtime_ns < changed():
        try:
            build(target)
        except (OSError, sqlite3.Error, subprocess.CalledProcessError) as error:
            raise ValueError(f"{path} is missing or old. Building it needs CMake, Ninja, a C++20 compiler, libpng and, "
                             "for Vulkan, the SDK") from error
    return path


def compile_object(ir):
    # Whole programs for cpu-ref do without llvmlite.
    try:
        from compiler import aot
    except ModuleNotFoundError as error:
        if error.name != "llvmlite":
            raise
        raise ValueError("Install llvmlite with python -m pip install --target build/llvm llvmlite==0.48.0")
    return aot.compile_object(ir)


@cache
def host_commands():
    """How to compile and link vg_host.cpp, and a mark that changes with these commands and with the runtime."""
    mark = hashlib.sha256()
    for path in sorted((HERE / "runtime").glob("*.*")):  # A source that is saved during the build needs another one.
        mark.update(path.read_bytes())
    build("cpu-ref")
    commands = subprocess.check_output(["ninja", "-C", build_dir("cpu-ref"), "-t", "commands", "vg_host"],
                                       encoding="locale").splitlines()[-2:]
    mark.update("".join(commands).encode())
    return commands, mark.digest()


def host_executable(host, target="cpu-ref"):
    """Every different program is built once."""
    source = ('#include "host.hpp"\nstruct Program : Host {\n' + host +
              '};\nvoid runProgram(Frames& frames) { runHost<Program>(frames); }\n').encode("utf-8")
    commands, mark = host_commands()
    folder, name = build_dir(target), "vg_" + hashlib.sha256(mark + source).hexdigest()[:24]
    path = folder / "hosts" / (name + EXE.suffix)
    if not path.is_file():
        own = f"{name}_{os.getpid()}"  # Another process may build the same program.
        objects = folder / "CMakeFiles" / (own + ".dir")
        for new in (path.parent, objects):
            new.mkdir(exist_ok=True)
        (folder / (own + ".cpp")).write_bytes(source)
        for command in commands:
            # The folder of the checkout may contain this name too.
            command = re.sub(r'vg_host(?=\.dir[\\/]|(\.\w+)*([\s"]|$))', own, command)
            subprocess.run(command, shell=True, cwd=folder, check=True)
        if not path.is_file():
            os.replace(folder / path.name.replace(name, own), path)
        shutil.rmtree(objects)
        for file in folder.glob(f"*{own}*"):
            file.unlink()
    return path


def save_png(path, w, h, rgba, depth=8):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

    rows = b"".join(b"\0"+rgba[i:i+w*depth//2] for i in range(0, len(rgba), w*depth//2))
    header = struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def write_assets(ir, out, source_path, overrides=None):
    """The files that a Vulkan program loads."""
    plan, shaders, meshes, values = codegen.assets(ir, overrides)
    (out / "globals.bin").write_bytes(values)
    headers = [f"workgroup {codegen.GROUP_SIZE}"]
    with (out / "meshes.bin").open("wb") as blob:
        for name, mesh in meshes.items():
            data = mesh.data
            if isinstance(data, Path):
                path = source_path.parent / data
                if not path.is_file() and not ir.exports:
                    path = launcher("vulkan").with_name(data.name)
                data = path.read_bytes()
                ir.files.add(path.resolve())
                if not data or len(data) % (3 * mesh.stride):
                    raise ValueError(f"Mesh {name}: expected complete triangles of {mesh.vertex}")
            headers.append(f"mesh {name} {len(data)//mesh.stride} {len(data)}")
            blob.write(data)
    checks = []  # All at once.
    for name, code in shaders.items():
        spv = name + ".spv"
        (out / spv).write_bytes(code)
        if "VG_VALIDATE" in os.environ:
            checks.append(subprocess.Popen(["spirv-val", "--target-env", "vulkan1.3", spv], cwd=out))
    for failed in [check for check in checks if check.wait()]:
        raise subprocess.CalledProcessError(failed.returncode, failed.args)
    (out / "plan.txt").write_text("\n".join(headers + plan + [b.row() for b in ir.plan]) + "\n", encoding="utf-8")


def emit_module(ir, out, source_path):
    if ir.target == "vulkan":
        write_assets(ir, out, source_path)
    (out / "app.o").write_bytes(compile_object(ir))
    (out / "vg_native.h").write_text(header(ir), encoding="utf8")
    module = out / "vg_module.hpp"
    module.write_text(module_header(ir), encoding="utf8")
    def escape(p):
        return p.as_posix().replace("$", "$$").replace(" ", "\\ ").replace("#", "\\#")
    deps = " ".join(escape(p) for p in sorted(ir.files))
    (out / "module.d").write_text(f"{escape(module)}: {deps}\n", encoding="utf8")


def explain(code):
    """A VG program ends with 0, or with 1 after an error message. Any other end left no message."""
    if code not in (0, 1):
        print("The program ended abnormally with code", f"0x{code:08X}" if code > 255 else code, file=sys.stderr)


def render(source, out, device, overrides=None, source_path=EXAMPLE, *, frames=None, headless=False,
           fuse=True, reference=False, storage="mapped", target="vulkan"):
    ir = parse(source, source_path=source_path, fuse=fuse, reference=reference, target=target)
    if frames is not None and not 1 <= frames <= 2**31 - 1:
        raise ValueError("--frames expects a positive frame count")
    if any(f.external is not None for f in ir.functions.values()):
        raise ValueError("Use vg run or vg build for applications with extern cpu declarations")
    interactive = ir.interactive
    if not interactive and frames not in (None, 1):
        raise ValueError("Multiple frames require cpu void main()")
    compute = not ir.graphics
    window = interactive and not headless and not compute
    if target == "vulkan":
        write_assets(ir, out, source_path, overrides)
        (out / "app.o").write_bytes(compile_object(ir))
        command = [launcher(target), "--raw", ".", "--device", device, "--storage", storage]
        command += (["--frames", str(frames)] if frames else []) + ["--headless"] * (not window)
    else:
        command = [host_executable(host_code(ir, overrides), target), device, str(frames or 1), storage]
    run = subprocess.run(command, cwd=out, encoding="utf-8", errors="surrogateescape",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode and "VG E0" in run.stdout:
        prefix, message = run.stdout.split("VG E0", 1)
        prefix = re.sub(r"(?m)^(?:Vulkan: |\d+ (?:kernel|compute|depth|discard|color|over|add) ).*\n", "", prefix)
        print(prefix, end="", flush=True)
        print("VG E0" + message, end="", file=sys.stderr)
    else:
        print(run.stdout, end="")
    explain(run.returncode)
    run.check_returncode()
    if re.search("VUID-|SYNC-HAZARD|Validation Error", run.stdout):
        raise ValueError("Vulkan validation failed")
    if window or compute:
        return None
    raw = (out / "frame.rgba").read_bytes()
    w, h = struct.unpack_from("<II", raw)
    if len(raw) != 8 + w*h*4:
        raise ValueError("Invalid readback length")
    save_png(out / (source_path.stem + ".png"), w, h, raw[8:])
    return raw[8:]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="?", type=Path, default=EXAMPLE)
    cli.add_argument("--target", choices=TARGETS, default="vulkan",
                     help="cpu-ref needs the VG source tree")
    cli.add_argument("--device", help="Device name substring (Vulkan defaults to RTX)")
    cli.add_argument("--storage", choices=("mapped", "device", "mixed", "mixed-reverse", "auto"), default="mapped",
                     help="Array storage policy for the Vulkan runtime")
    cli.add_argument("--sun", type=float, help="Override the sample sunAngle variable in degrees")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--export", dest="exports", nargs="+", default=(), help="Build a C++ module for these entries")
    cli.add_argument("--frames", type=int, help="Stop after N frames")
    cli.add_argument("--headless", action="store_true", help="Use fixed 1/60 s steps and save the last frame")
    cli.add_argument("--dump-ir", action="store_true", help="Print typed IR, resource effects and batches, then exit")
    cli.add_argument("--dump-logical", action="store_true", help="Print shared IR before target selection")
    cli.add_argument("--no-fuse", action="store_true", help="Disable loop inference, fusion and draw grouping")
    cli.add_argument("--reference", action="store_true", help="Use sequential VG definitions for integer sums and scans")
    opts = cli.parse_args()
    if opts.out is None:
        opts.out = build_dir(opts.target) / "output"
    if opts.device is None:
        opts.device = "RTX" if opts.target == "vulkan" else ""
    # Keep the old examples' command lines working after moving them into examples/.
    if not opts.source.exists() and (opts.source.parent == Path(".") or opts.source.resolve().parent == HERE):
        sample = EXAMPLES / opts.source.name
        if sample.is_file():
            opts.source = sample
    source = opts.source.read_text(encoding="utf-8")
    if opts.dump_logical:
        print(analyze(source, source_path=opts.source, exports=opts.exports, fuse=not opts.no_fuse).dump())
        return
    if opts.dump_ir or opts.exports:
        ir = parse(source, source_path=opts.source, exports=opts.exports, target=opts.target,
                   fuse=not opts.no_fuse, reference=opts.reference)
        if opts.dump_ir:
            print(ir.dump(locations=True))
        else:
            opts.out.mkdir(parents=True, exist_ok=True)
            emit_module(ir, opts.out, opts.source)
        return
    overrides = {"sunAngle": opts.sun} if opts.sun is not None else {}
    if opts.target == "cpu-ref":
        build(opts.target)
    # Programs may run at the same time, so the output folder gets only the result.
    with tempfile.TemporaryDirectory() as tmp:
        pixels = render(source, Path(tmp), opts.device, overrides, opts.source,
                        frames=opts.frames, headless=opts.headless, fuse=not opts.no_fuse,
                        reference=opts.reference, storage=opts.storage, target=opts.target)
        if pixels is not None:
            image = opts.source.stem + ".png"
            with alone(opts.out):
                opts.out.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(tmp) / image, opts.out / image)
            print(opts.out.resolve() / image)


if __name__ == "__main__":
    # The bytes of a program pass through unchanged, whatever the code page of the console is.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="surrogateescape")
    try:
        main()
    except subprocess.CalledProcessError:
        # The failing compiler or program already printed the diagnostic.
        sys.exit(1)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
