"""Validate whole output buffers. Optional warm, synchronized latency measurements."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from upstream import WORK


def fixtures():
    rng = np.random.default_rng(151)
    for size in (63, 64, 65, 4096, 1048576):
        x = rng.integers(-13, 14, size, dtype=np.int32)
        yield f"sum-{size}", ("sum", "partial"), x, None, [sum(map(int,x))]
    for m,k,n in ((31,33,17), (32,32,32), (256,256,256), (512,512,512)):
        def values(shape):
            if m <= 32:
                return rng.integers(-8, 9, shape).astype(np.float32)/8
            return rng.uniform(-1,1,shape).astype(np.float32)
        a, b = values((m,k)), values((k,n))
        ref = a.astype(np.float64) @ b.astype(np.float64)
        yield f"mat-{m}x{k}x{n}", ("matrix", "pair"), a, b, ref.ravel()
    keys = np.arange(255,-1,-1)
    yield "unique", ("unique", "hist"), keys, None, np.ones(256)
    random = rng.integers(0,256,65536)
    for name, x in (("one",np.full(65536,9)), ("skew",np.where(np.arange(65536)%10,7,random)),
                    ("uniform",random)):
        yield name, ("hist",), x, None, np.bincount(x,minlength=256)


def measure(args):
    suffix = ".exe" if os.name == "nt" else ""
    for name, operations, x, y, ref in fixtures():
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path = str(Path(tmp)/"input")
            x.astype("<f4").tofile(path+".a")
            shape = []
            if y is not None:
                y.astype("<f4").tofile(path+".b")
                shape = list(map(str,y.shape))
            for target in args.targets:
                native = target == "nvidia"
                exe = WORK/"nvidia" if native else WORK/target/"measure"/("measure"+suffix)
                opts = ["--device",os.environ.get("VG_TEST_VULKAN","RTX")] if target=="vulkan" else []
                ops = operations
                if native:
                    if y is not None:
                        ops = ("naive","matrix") if x.shape[0]%32==0 else ("naive",)
                    else:
                        ops = ("hist",) if name=="unique" else operations[:1]
                for op in ops:
                    reps = args.rounds if name not in ("unique","sum-63","sum-64","sum-65","mat-31x33x17") else 0
                    cmd = [exe,*opts,op,path,str(reps),*shape]
                    out = Path(path+".out")
                    if out.exists():
                        out.unlink()
                    log = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         timeout=90)
                    if log.returncode or re.search("VUID-|SYNC-HAZARD|Validation Error",log.stdout):
                        raise RuntimeError(f"{cmd}\n{log.stdout[-1600:]}")
                    got = np.fromfile(out, "<f4").astype(np.float64)
                    if got.shape != np.shape(ref):
                        raise ValueError((name,target,op,got.shape,np.shape(ref)))
                    delta = got-ref
                    peak = np.max(np.abs(delta))
                    relative = np.linalg.norm(delta)/max(1e-30,np.linalg.norm(ref))
                    if y is None or x.shape[0]<=32:
                        np.testing.assert_array_equal(got,ref,err_msg=str(cmd))
                    elif not (peak < .001 and relative < .00001):
                        raise AssertionError((cmd,peak,relative))
                    if op in ("hist","unique"):
                        assert got.sum()==x.size
                    times = [int(z) for z in log.stdout.splitlines() if re.fullmatch("[0-9]+",z)]
                    assert len(times)==reps, log.stdout
                    median, p95 = np.percentile(times,[50,95]) if times else ("","")
                    yield [name,target,op,len(got),f"{peak:.6g}",f"{relative:.6g}",median,p95,
                           " ".join(map(str,times))]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("targets",nargs="+",choices=("cpu-ref","cuda","vulkan","native","native-cuda","wsl","nvidia"))
    cli.add_argument("--rounds",type=int,default=0)
    args = cli.parse_args()
    with (WORK/("samples-"+"-".join(args.targets)+".csv")).open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","backend","method","values","max_abs","relative_l2","median_us","p95_us","samples_us"])
        for row in measure(args):
            print(*row[:-1],flush=True)
            writer.writerow(row)
            f.flush()
