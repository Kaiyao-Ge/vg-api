"""Standalone CUDA driver + NVRTC reference. No VG or CUDA toolkit imports."""
from array import array
import ctypes as c
import json
import os
from pathlib import Path
import struct
import sys
import time


def check(result):
    if result:
        raise RuntimeError(f"CUDA error {result}")


def compile_ptx():
    if not os.getenv("VG_NVRTC"):
        raise SystemExit("Set VG_NVRTC to the NVRTC shared library to run the hand-written kernels.")
    path = Path(os.environ["VG_NVRTC"]).resolve()
    rt = c.CDLL(str(path))
    program, size = c.c_void_p(), c.c_size_t()
    src = Path(__file__).with_suffix(".cu").read_bytes()
    check(rt.nvrtcCreateProgram(c.byref(program), src, b"hand.cu", 0, None, None))
    options = os.getenv("VG_NVRTC_OPTIONS", "").encode().split()
    old = os.environ["PATH"]
    try:
        os.environ["PATH"] = str(path.parent) + os.pathsep + old
        if rt.nvrtcCompileProgram(program, len(options), (c.c_char_p * len(options))(*options)):
            check(rt.nvrtcGetProgramLogSize(program, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(rt.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode(errors="replace"))
        check(rt.nvrtcGetPTXSize(program, c.byref(size)))
        ptx = c.create_string_buffer(size.value)
        check(rt.nvrtcGetPTX(program, ptx))
        return ptx
    finally:
        os.environ["PATH"] = old
        check(rt.nvrtcDestroyProgram(c.byref(program)))


cu = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
context, module = c.c_void_p(), c.c_void_p()


def launch(name, blocks, *args):
    """Prepare argument storage outside the timed loop."""
    fn = c.c_void_p()
    check(cu.cuModuleGetFunction(c.byref(fn), module, name.encode()))
    values = [c.c_int(x) if isinstance(x, int) else x for x in args]
    params = (c.c_void_p * len(values))(*(c.addressof(x) for x in values))

    def run(keep=values):
        check(cu.cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, None, params, None))
    return run


def ramp(n, m, kind="f"):
    data = array(kind, (i*0.25 if kind == "f" else i for i in range(m)))
    return (data*(n//m+1))[:n].tobytes()


def measure(op, n, k):
    pointers = []

    def buf(count, data=None):
        ptr = c.c_uint64()
        check(cu.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(count*4)))
        pointers.append(ptr)
        if data is not None:
            check(cu.cuMemcpyHtoD_v2(ptr, data, c.c_size_t(len(data))))
        return ptr

    def prefix(src, dst, length):
        groups = (length+255)//256
        sums = buf(groups)
        yield launch("scan", groups, src, dst, sums, length)
        if groups > 1:
            carry = buf(groups)
            yield from prefix(sums, carry, groups)
            yield launch("add", groups, dst, carry, length)

    blocks = (n+255)//256
    indices = [0, 1, n//3, n//2+1, n-(2048 if n > 2048 else 2), n-1]
    kind = "f"
    if op == "axpy":
        a, out = buf(n, ramp(n, 97)), buf(n, ramp(n, 89))
        actions = [launch(op, blocks, a, out, n)]
    elif op == "stencil":
        a, b = buf(n, ramp(n, 97)), buf(n)
        swap = [launch(op, blocks, a, b, 2048, 2048), launch(op, blocks, b, a, 2048, 2048)]
        out = b if k%2 == 0 else a
    elif op == "matmul":
        a, b, out = buf(n, ramp(n, 13)), buf(n, ramp(n, 11)), buf(n)
        actions = [launch(op, blocks, a, b, out, 512, 512, n)]
    elif op == "nbody":
        data = b"".join(struct.pack("7f", i%97, i%89, i%83, 1, 0, 0, 0) for i in range(n))
        a, out = buf(7*n, data), buf(7*n)
        indices = [7*i+j for i in indices for j in (4, 5, 6)]
        actions = [launch(op, blocks, a, out, n)]
    else:
        kind = "i"
        a = buf(n, ramp(n, 256 if op == "hist" else 7, kind))
        if op == "hist":
            out, indices = buf(256), range(256)
            actions = [lambda: check(cu.cuMemsetD32Async(out, 0, c.c_size_t(256), None)),
                       launch(op, blocks, a, out, n)]
        elif op == "scan":
            out = buf(n)
            actions = list(prefix(a, out, n))
        else:
            indices, actions = [0], []
            while n > 1:
                count = (n+1023)//1024
                out = buf(count)
                actions.append(launch("isum", count, a, out, n))
                a, n = out, count
            total = c.c_int()
            actions.append(lambda: check(cu.cuMemcpyDtoH_v2(c.byref(total), out, c.c_size_t(4))))

    def step(i):
        if op == "stencil":
            swap[i%2]()
        else:
            for action in actions:
                action()

    step(0)
    check(cu.cuCtxSynchronize())
    start = time.perf_counter_ns()
    for i in range(1, k+1):
        step(i)
    check(cu.cuCtxSynchronize())
    us = (time.perf_counter_ns()-start)/1000/k
    samples = []
    for i in indices:
        value = c.create_string_buffer(4)
        check(cu.cuMemcpyDtoH_v2(value, c.c_uint64(out.value+i*4), c.c_size_t(4)))
        samples.append(struct.unpack(kind, value.raw)[0])
    for ptr in pointers:
        check(cu.cuMemFree_v2(ptr))
    return us, samples


if __name__ == "__main__":
    _, op, n, k = sys.argv
    ptx = compile_ptx()
    check(cu.cuInit(0))
    check(cu.cuCtxCreate_v2(c.byref(context), 0, 0))
    try:
        check(cu.cuModuleLoadData(c.byref(module), ptx))
        print(json.dumps(measure(op, int(n), int(k))))
        check(cu.cuModuleUnload(module))
    finally:
        check(cu.cuCtxDestroy_v2(context))
