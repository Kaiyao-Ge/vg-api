"""Run the compiler and the launchers of build/vg. Nothing opens a window unless a test asks for one."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

HERE = Path(__file__).resolve().parents[1]
TOOLS, EXAMPLES, LIB = HERE / "build/vg", HERE / "examples", HERE / "lib"
EXE = ".exe" if os.name == "nt" else ""
VG = TOOLS / f"vg{EXE}"


def example(name):
    """Returns the path of an example from any group."""
    return next(EXAMPLES.glob("*/" + name))


def cmake(source, folder, target, *options, env=None):
    """Build this target of a project."""
    commands = [["--build", folder, "--target", target]]
    if not folder.exists():
        commands.insert(0, ["-S", source, "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", *options])
    for command in commands:
        run = subprocess.run(["cmake", *command], env=env, encoding="utf8", errors="replace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if run.returncode or "warning" in run.stdout.lower():
            sys.stderr.write(run.stdout)
        run.check_returncode()


def build():
    """Bring build/vg up to date."""
    cmake(HERE, HERE / "build/cmake", "install")


def emit(source, out, *options, source_path=None, exports=(), fuse=True, reference=False, target="vulkan"):
    """Compile a file or a text. An error in the program raises ValueError with the message of the compiler."""
    named = isinstance(source, Path)
    command = [VG, "emit", source if named else "-", "--out", out, "--target", target, *options]
    command += ["--no-fuse"] * (not fuse) + ["--reference"] * reference
    command += ["--export", *exports] if exports else []
    run = subprocess.run(command, input=b"" if named else source.encode(), capture_output=True,
                         cwd=source_path and source_path.parent)
    message = run.stderr.decode().replace("\r\n", "\n").rstrip("\n")
    if run.returncode == 1:
        raise ValueError(message)
    if run.returncode:
        raise RuntimeError(f"The compiler ended with {run.returncode}: {message}")
    # Check all shaders in parallel.
    checks = [subprocess.Popen(["spirv-val", "--target-env", "vulkan1.3", file]) for file in Path(out).glob("*.spv")]
    if any([check.wait() for check in checks]):
        raise RuntimeError("spirv-val refuses a shader")


@contextmanager
def library(prelude=(LIB / "prelude.vg").read_text(encoding="utf8")):
    """Use a copy of the compiler without launchers and with this prelude."""
    global VG
    with TemporaryDirectory() as folder:
        own, VG = VG, Path(shutil.copy(VG, folder))
        try:
            lib = Path(shutil.copytree(LIB, Path(folder) / "lib"))
            (lib / "prelude.vg").write_text(prelude, encoding="utf8")
            yield
        finally:
            VG = own


def launcher(target):
    return TOOLS / f"launchers/{target}{EXE}"


def save_png(path, w, h, rgba, depth=8):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    row = w * depth // 2
    data = b"".join(b"\0" + rgba[i:i+row] for i in range(0, len(rgba), row))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def render(source, out, device="", *, storage="mapped", frames=None, window=False, target="vulkan", **options):
    """Compile into this folder, run there, print the output of the program and return the last picture, if any."""
    emit(source, out, target=target, **options)
    target = target if (out / "plan.txt").exists() else "native"  # The program has no GPU functions.
    command = [launcher(target), "--raw", ".", "--device", device, "--storage", storage, *["--headless"] * (not window)]
    command += ["--frames", str(frames)] if frames else []
    run = subprocess.run(command, cwd=out, encoding="utf8", errors="surrogateescape",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(run.stdout, end="")
    run.check_returncode()
    if re.search("VUID-|SYNC-HAZARD|Validation Error", run.stdout):
        raise ValueError("Vulkan validation failed")
    raw = out / "frame.rgba"
    if not raw.exists():
        return None
    data = raw.read_bytes()
    w, h = struct.unpack_from("<II", data)
    save_png(out / "frame.png", w, h, data[8:])
    return data[8:]
