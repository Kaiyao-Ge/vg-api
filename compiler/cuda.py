"""Build CUDA kernels to PTX using nvcc or a standalone NVRTC library."""
import ctypes as c
import os
import shutil
import subprocess


def compile_ptx(source, out):
    (out / "kernels.cu").write_text(source, encoding="utf8")
    path = os.environ.get("VG_NVRTC")
    if not path and shutil.which("nvcc"):
        subprocess.run(["nvcc", "--std=c++17", "--ptx", "kernels.cu", "-o", "kernels.ptx"],
                       cwd=out, check=True)
        return
    if not path:
        raise ValueError("CUDA requires nvcc on PATH or VG_NVRTC pointing to the NVRTC library")
    lib = c.CDLL(path)
    program = c.c_void_p()

    def check(result):
        if result:
            lib.nvrtcGetErrorString.restype = c.c_char_p
            raise ValueError("NVRTC: " + lib.nvrtcGetErrorString(result).decode())

    def output(size, get):
        n = c.c_size_t()
        check(size(program, c.byref(n)))
        data = c.create_string_buffer(n.value)
        check(get(program, data))
        return data.value

    check(lib.nvrtcCreateProgram(c.byref(program), source.encode(), b"kernels.cu", 0, None, None))
    search = os.environ["PATH"]
    try:
        if os.name == "nt":
            # NVRTC searches PATH for its matching builtins DLL.
            os.environ["PATH"] = os.path.dirname(os.path.abspath(path)) + os.pathsep + search
        flags = (c.c_char_p * 1)(b"--std=c++17")
        result = lib.nvrtcCompileProgram(program, len(flags), flags)
        log = output(lib.nvrtcGetProgramLogSize, lib.nvrtcGetProgramLog)
        if log:
            print(log.decode(errors="replace"))
        check(result)
        (out / "kernels.ptx").write_bytes(output(lib.nvrtcGetPTXSize, lib.nvrtcGetPTX))
    finally:
        os.environ["PATH"] = search
        check(lib.nvrtcDestroyProgram(c.byref(program)))
