"""Compile and run a trusted VG program."""
import argparse
from functools import cache
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import zlib

from compiler import codegen
from compiler.frontend import analyze, parse
from compiler.targets import TARGETS

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("VG_BUILD_DIR", HERE / "build")).resolve() / "vg"
EXAMPLES = HERE / "examples"
EXAMPLE = EXAMPLES / "courtyard.vg"
EXE = BUILD / ("vg.exe" if os.name == "nt" else "vg")


def lower(source, overrides=None, *, fuse=True, reference=False, target="vulkan"):
    return codegen.lower(parse(source, fuse=fuse, reference=reference, target=target), overrides)


def build_dir(target):
    return BUILD if target == "vulkan" else BUILD.parent / ("vg-" + target)


def cmake(*args):
    result = subprocess.run(["cmake", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    if result.returncode or "warning" in result.stdout.lower():
        sys.stderr.write(result.stdout)
    result.check_returncode()


@cache
def build(target="vulkan"):
    folder = build_dir(target)
    cmake("-S", HERE, "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DVG_TARGET=" + target)
    cmake("--build", folder, "--target", "vg")


@cache
def sample_assets():
    subprocess.run(["cmake", "--build", BUILD, "--target", "sample_assets"], check=True)
    return BUILD


def host_executable(host, target="vulkan"):
    """Key by generated C++ only. Ninja tracks the runtime, headers and build flags."""
    if host is None:
        return EXE
    source = ('#include "host.hpp"\nstruct Program : Host {\n' + host +
              '};\nvoid runProgram(Frames& frames) { runHost<Program>(frames); }\n').encode("utf-8")
    name = "vg_" + hashlib.sha256(source).hexdigest()[:24]
    path = build_dir(target) / "hosts" / (name + ".cpp")
    path.parent.mkdir(exist_ok=True)
    if not path.exists() or path.read_bytes() != source:
        path.write_bytes(source)
    cmake("--build", build_dir(target), "--target", name)
    return path.with_suffix(EXE.suffix)


def save_png(path, w, h, rgba):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

    rows = b"".join(b"\0"+rgba[i:i+4*w] for i in range(0, len(rgba), 4*w))
    header = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def compile_program(ir, out, source_path, overrides=None):
    plan, shaders, meshes, values, host = codegen.lower(ir, overrides)
    if ir.target != "vulkan":
        return host
    (out / "globals.bin").write_bytes(values)
    headers = [f"workgroup {codegen.GROUP_SIZE}"]
    with (out / "meshes.bin").open("wb") as blob:
        for name, mesh in meshes.items():
            data = mesh.data
            if isinstance(data, Path):
                path = source_path.parent / data
                if not path.is_file() and not ir.exports:
                    path = sample_assets() / data
                data = path.read_bytes()
                ir.files.add(path.resolve())
                if not data or len(data) % (3 * mesh.stride):
                    raise ValueError(f"Mesh {name}: expected complete triangles of {mesh.vertex}")
            headers.append(f"mesh {name} {len(data)//mesh.stride} {len(data)}")
            blob.write(data)
    for name, code in shaders.items():
        spv = name + ".spv"
        if isinstance(code, bytes):
            (out / spv).write_bytes(code)
        else:
            (out / name).write_text(code, encoding="utf-8")
            # SPIR-V 1.5 keeps GLSL discard as OpKill without requiring shaderDemoteToHelperInvocation.
            subprocess.run(["glslc", "--target-env=vulkan1.3", "--target-spv=spv1.5", name,
                            "-o", spv], cwd=out, check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], cwd=out, check=True)
    (out / "plan.txt").write_text("\n".join(headers + plan + [b.row() for b in ir.plan]) + "\n", encoding="utf-8")
    return host


def emit_module(ir, out, source_path):
    host = compile_program(ir, out, source_path)
    from compiler.native import header as native_header
    (out / "vg_native.h").write_text(native_header(ir), encoding="utf8")
    header = out / "vg_module.hpp"
    header.write_text(host, encoding="utf8")
    def escape(p):
        return p.as_posix().replace("$", "$$").replace(" ", "\\ ").replace("#", "\\#")
    deps = " ".join(escape(p) for p in sorted(ir.files))
    (out / "module.d").write_text(f"{escape(header)}: {deps}\n", encoding="utf8")


def render(source, out, device, overrides=None, source_path=EXAMPLE, *, frames=None, headless=False,
           fuse=True, reference=False, storage="mapped", target="vulkan", direct=False):
    ir = parse(source, source_path=source_path, fuse=fuse, reference=reference, target=target)
    ir.direct |= direct
    if frames is not None and not 1 <= frames <= 2**31 - 1:
        raise ValueError("--frames expects a positive frame count")
    if any(f.external is not None for f in ir.functions.values()):
        raise ValueError("Use vg run or vg build for applications with extern cpu declarations")
    interactive = ir.interactive
    if not interactive and frames not in (None, 1):
        raise ValueError("Multiple frames require cpu void main()")
    compute = not ir.graphics
    window = interactive and not headless and not compute
    exe = host_executable(compile_program(ir, out, source_path, overrides), target)
    count = frames or (0 if window else 1)
    mode = "compute" if compute else "window" if window else "png"
    run = subprocess.run([exe, device, mode, str(count), storage], cwd=out, text=True,
                         errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode and "VG E0" in run.stdout:
        prefix, message = run.stdout.split("VG E0", 1)
        prefix = re.sub(r"(?m)^(?:Vulkan: |\d+ (?:kernel|compute|depth|color) ).*\n", "", prefix)
        print(prefix, end="", flush=True)
        print("VG E0" + message, end="", file=sys.stderr)
    else:
        print(run.stdout, end="")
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
    cli.add_argument("--target", choices=TARGETS, default="vulkan")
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
    cli.add_argument("--direct-spirv", action="store_true", help="Write compute shaders without glslc (experimental)")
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
        ir.direct |= opts.direct_spirv
        if opts.dump_ir:
            print(ir.dump(locations=True))
        else:
            opts.out.mkdir(parents=True, exist_ok=True)
            emit_module(ir, opts.out, opts.source)
        return
    overrides = {"sunAngle": opts.sun} if opts.sun is not None else {}
    build(opts.target)
    opts.out.mkdir(parents=True, exist_ok=True)
    pixels = render(source, opts.out, opts.device, overrides, opts.source,
                    frames=opts.frames, headless=opts.headless, fuse=not opts.no_fuse,
                    reference=opts.reference, storage=opts.storage, target=opts.target, direct=opts.direct_spirv)
    if pixels is not None:
        print(opts.out.resolve() / (opts.source.stem + ".png"))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        # The failing compiler or program already printed the diagnostic.
        sys.exit(1)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
