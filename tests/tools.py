"""Run the compiler and the launchers of build/vg. Nothing here opens a window."""
from contextlib import contextmanager, suppress
from hashlib import sha256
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
LIBRARY = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
PROGRAM = "app" + LIBRARY
VG = TOOLS / f"vg{EXE}"


def example(name):
    """Returns the path of an example from any group."""
    return next(EXAMPLES.glob("*/" + name))


def cmake(source, folder, targets, *options, env=None):
    """Build these targets of a project."""
    commands = [["--build", folder, "--target", *targets.split()]]
    if not folder.exists():
        commands.insert(0, ["-S", source, "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", *options])
    for command in commands:
        run = subprocess.run(["cmake", *command], env=env, encoding="utf8", errors="replace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if run.returncode or "warning" in run.stdout.lower():
            sys.stderr.write(run.stdout)
        run.check_returncode()


def build():
    """Bring build/vg and the C++ programs of the tests up to date."""
    cmake(HERE, HERE / "build/cmake", "install serve tests/hosts/all")


def launcher(target):
    return TOOLS / f"launchers/{target}{EXE}"


def host(name, target):
    """Returns the path of a C++ program from tests/hosts."""
    return HERE / f"build/cmake/tests/hosts/{name}_{target}{EXE}"


# These do the work of many processes in one. Opening the device for Vulkan and loading LLVM take most of a short test.
SERVERS = {VG: TOOLS / f"serve_compiler{EXE}", launcher("vulkan"): TOOLS / f"launchers/serve_vulkan{EXE}"}
servers = {}  # By program and environment, the last used one at the end. A driver opens only so many devices at once.
ended = []  # What the servers wrote at their end.
valid = set()  # The hashes of the shaders that spirv-val accepts.


def server_key(service):
    return service, *sorted(os.environ.items())


def start(command, folder=None, text=b""):
    """Run a command in this folder with this input. Returns the process with all its output."""
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
    service = SERVERS.get(command[0])
    if not service:
        return subprocess.run(command, cwd=folder, input=text, **options)
    key = server_key(service)
    if key not in servers:
        if len(servers) == 4:
            end(next(iter(servers)))
        # Otherwise the validation layer reports an error at most ten times per process.
        env = {**os.environ, "VK_LAYER_ENABLE_MESSAGE_LIMIT": "0"}
        servers[key] = subprocess.Popen(key[:1], stdin=subprocess.PIPE, env=env, **options)
    server = servers[key] = servers.pop(key)
    texts = [os.fsencode(folder or os.getcwd()), text, *map(os.fsencode, command[1:])]
    with suppress(OSError):  # It crashed after its last command. The loop below finds its end.
        server.stdin.write(b"%d\n" % len(texts) + b"".join(b"%d\n%b" % (len(t), t) for t in texts))
        server.stdin.flush()
    output = bytearray()
    while not (last := re.search(rb"\0(\d+)\r?\n\Z", output[-16:])):
        more = server.stdout.read1()
        if not more:  # It crashed. The next command starts another one.
            del servers[key]
            return subprocess.CompletedProcess(command, server.wait(), output)
        output += more
    return subprocess.CompletedProcess(command, int(last[1]), output[:-len(last[0])])


def end(key):
    server = servers.pop(key)
    ended.append(server.communicate()[0].decode(errors="replace"))
    if server.returncode:
        ended.append(f"{server.args[0]} ended with {server.returncode}\n")


def stop():
    """End the servers. Returns what goes wrong then: the validation layer reports leaks when a device closes."""
    for key in list(servers):
        end(key)
    return "".join(ended)


def emit(source, out, *options, source_path=None, exports=(), fuse=True, reference=False, target="vulkan"):
    """Compile a file or a text. An error in the program raises ValueError with the message of the compiler."""
    named = isinstance(source, Path)
    command = [VG, "emit", source if named else "-", "--out", out, "--target", target, *options]
    command += ["--no-fuse"] * (not fuse) + ["--reference"] * reference
    command += ["--export", *exports] if exports else []
    run = start(command, source_path and source_path.parent, b"" if named else source.encode())
    message = run.stdout.decode().replace("\r\n", "\n").rstrip("\n")
    if run.returncode == 1:
        raise ValueError(message)
    if run.returncode:
        raise RuntimeError(f"The compiler ended with {run.returncode}: {message}")
    # Check all new shaders in parallel. Many programs have the same shaders of the library.
    files = {sha256(file.read_bytes()).digest(): file for file in Path(out).glob("*.spv")}
    checks = [subprocess.Popen(["spirv-val", "--target-env", "vulkan1.3", files[k]]) for k in files.keys() - valid]
    if any([check.wait() for check in checks]):
        raise RuntimeError("spirv-val refuses a shader")
    valid.update(files)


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


def save_png(path, w, h, rgba, depth=8):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    row = w * depth // 2
    data = b"".join(b"\0" + rgba[i:i+row] for i in range(0, len(rgba), row))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def render(source, out, device="", *, storage="mapped", frames=None, target="vulkan", **options):
    """Compile into this folder, run there, print the output of the program and return the last picture, if any."""
    emit(source, out, target=target, **options)
    target = target if (out / "plan.txt").exists() else "native"  # The program has no GPU functions.
    command = [launcher(target), "--raw", ".", "--device", device, "--storage", storage, "--headless"]
    command += ["--frames", str(frames)] if frames else []
    raw = out / "frame.rgba"
    raw.unlink(missing_ok=True)
    run = start(command, out)
    run.stdout = run.stdout.decode("utf8", "surrogateescape").replace("\r\n", "\n")
    print(run.stdout, end="")
    if re.search("VUID-|SYNC-HAZARD|Validation Error", run.stdout):
        raise RuntimeError(run.stdout)
    run.check_returncode()
    if not raw.exists():
        return None
    data = raw.read_bytes()
    w, h = struct.unpack_from("<II", data)
    save_png(out / "frame.png", w, h, data[8:])
    return data[8:]
