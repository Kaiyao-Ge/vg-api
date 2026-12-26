"""Interleave prebuilt VG programs and standalone hand-written CUDA."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


# Operation, input elements, iterations per group.
CASES = {
    "small": ("axpy", 64, 10000),
    "axpy": ("axpy", 4000000, 500),
    "stencil": ("stencil", 2048**2, 200),
    "matmul": ("matmul", 512**2, 100),
    "stencil2": ("stencil2", 2048**2, 1000),
    "matmul2": ("matmul2", 512**2, 100),
    "psum": ("psum", 1000000, 200),
    "psum2": ("psum", 1048576, 200),
    "gsum": ("gsum", 1048576, 200),
    "scan": ("scan", 1048576, 100),
    "hist": ("hist", 65536, 20),
    "hist2": ("hist2", 65536, 2000),
    "nbody": ("nbody", 8192, 20),
    "temps": ("temps", 4096, 400),
    "fluid": ("fluid", 96, 120),
}
# Rows of the table of parameter and filtered inputs, run on request.
REDUCTIONS = {name: (name, 1048576, 200) for name in (
    "isum", "idot", "imax", "fsum", "fdot", "fmax", "pscan", "gscan", "kscan", "hscan")}
UPDATES = ("axpy", "stencil", "stencil2")  # The result depends on the iteration count.


def run(folder, app, *args):
    directory = "fluid" if app == "main" else app
    exe = Path(folder) / directory / (app + (".exe" if os.name == "nt" else ""))
    vulkan = Path(folder).name == "vulkan"
    device = ["--device", os.getenv("VG_TEST_VULKAN", "RTX")] if vulkan else []
    env = {k: v for k, v in os.environ.items() if k != "VG_PROFILE"}
    # Vulkan always prints its statistics. Asking for GPU times would add about 5 us to every submission.
    r = subprocess.run([exe, *device, *map(str, args)], capture_output=True, text=True,
                       env=env if vulkan else env | {"VG_PROFILE": "1"})
    if r.returncode:
        raise RuntimeError(f"{r.args}: {r.stderr} {r.stdout}")
    stats = dict(re.findall(r"(\w+)=(\d+)", r.stdout+r.stderr))
    values = [float(s) for s in r.stdout.splitlines() if re.fullmatch(r"[-+0-9.eE]+", s)]
    return stats, values


def measure(folder, op, n, k, delta=False):
    if folder == "hand":
        # Each reference run must release its driver context before VG starts.
        script = Path(__file__).with_name("hand.py")
        op = op.removesuffix("2")  # Another VG version of the same hand-written kernel.
        return json.loads(subprocess.check_output([sys.executable, "-B", script, op, str(n), str(k)]))
    if op == "fluid":
        stats, _ = run(folder, "main", "--frames", k)
        return int(stats["program_us"])/k, []
    if op == "temps":
        stats, values = run(folder, "temps")
        if values != [796]:
            raise ValueError(values)
        allocations = int(stats["array_allocations"]) if "array_allocations" in stats else None
        return int(stats["program_us"]), [int(stats["peak_pool_bytes"]), allocations]
    app = "reductions" if op in REDUCTIONS else "kernels"
    if delta:
        warm, _ = run(folder, app, op, n, 0)
    stats, values = run(folder, app, op, n, k)
    us = int(stats["program_us"])-int(warm["program_us"]) if delta else values[0]
    return us/k, values[1:]


def iterations(target, name, k):
    if target in ("cpu-ref", "native") and name not in ("temps", "fluid", "small"):
        return 1 if name in ("matmul", "matmul2", "nbody") else 4
    return k


def verify(folder, op, n, k, samples, expected):
    def total(count, m=7, power=1):
        q, r = divmod(count, m)
        return q*sum(i**power for i in range(m))+sum(i**power for i in range(r))
    if op in ("hist", "hist2"):
        ref = [n//256]*256
    elif op.endswith("scan"):
        m = 3 if op == "hscan" else 7  # The filter keeps the values below m.
        n = n//7*m+min(n%7, m)
        ref = [total(i+1, m) for i in (0, 1, n//3, n//2+1, n-2048, n-1)]
    elif op.endswith("sum"):
        ref = [total(n)]
    elif op in ("idot", "fdot"):
        ref = [total(n, power=2)]
    elif op in ("imax", "fmax"):
        ref = [6]
    else:
        key = k if op in UPDATES else op
        ref = expected.setdefault(key, samples)
        if len(samples) == (18 if op == "nbody" else 6) and all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-8) for a, b in zip(samples, ref)):
            return
        raise ValueError((folder, op, samples, ref))
    if samples != ref:
        raise ValueError((folder, op, samples, ref))


def benchmark(folders, rounds, cases, delta):
    data = {}
    for name in cases:
        op, n, k = (CASES | REDUCTIONS)[name]
        targets = [f for f in folders if f != "hand" or name not in ("temps", "fluid", *REDUCTIONS)]
        rows = data[name] = {}
        expected = {}
        snapshots = {}
        for folder in targets:
            count = iterations(Path(folder).name, name, k)
            rows[folder] = dict(k=count, us=[])
            if name == "fluid":
                save = Path(folder).resolve() / "fluid.bin"
                run(folder, "main", "--frames", k, "--save", save)
                contents = save.read_bytes()
                if snapshots.setdefault(Path(folder).name, contents) != contents:
                    raise ValueError(f"Fluid snapshot changed: {folder}")
                rows[folder]["sha256"] = hashlib.sha256(contents).hexdigest()
            if "hand" in folders and op in UPDATES and count != k and count not in expected:
                expected[count] = measure("hand", op, n, count)[1]
        for i in range(rounds):
            for folder in targets if i%2 == 0 else reversed(targets):
                row = rows[folder]
                us, samples = measure(folder, op, n, row["k"], delta)
                if name == "temps":
                    row.setdefault("pool_bytes_allocations", []).append(samples)
                elif name != "fluid":
                    verify(folder, op, n, row["k"], samples, expected)
                    row["samples"] = samples if len(samples) != 256 else [min(samples), max(samples)]
                row["us"].append(round(us, 4))
        for folder, row in rows.items():
            times = row["us"]
            print(f"{name:9} {folder} {statistics.median(times):.2f} [{min(times):.2f}, {max(times):.2f}]",
                  flush=True)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", help="hand or a directory named after a VG target")
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--delta", action="store_true", help="use paired program_us differences for VG kernels")
    cli.add_argument("--cases", nargs="+", choices=CASES | REDUCTIONS, default=list(CASES))
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error("--rounds must be positive")
    results = benchmark(args.folders, args.rounds, args.cases, args.delta)
    if args.out:
        args.out.write_text(json.dumps(results, separators=(",", ":"))+"\n", encoding="utf8")
