"""Measure 50 training steps of the main configuration, after ten steps that are not measured.

timing.py --build NAME...          build the measuring copies of VG versions, for example vulkan/manual
timing.py [--rounds N] NAME...     run all versions in rotating order, one process per round
timing.py --stats NAME...          count the work of one step from runs with 10 and with 60 steps
timing.py --memory NAME...         the memory of the process during a longer run, sampled every second (Windows). The
                                   configuration smoke has almost no data, its values are close to an idle process.
The library also has vulkan/library+read and vulkan/library+upload, see measure/library.vg. PyTorch also has cuda+foreach
and cuda+fused, with these options of AdamW. The protocol sets both to False.
NAME is torch, cuda, llmc, target/version, or for programs on Linux linux/llmc-cuda and linux/cuda. The last one is
PyTorch with the Python named in GPT_LINUX_PYTHON.
"""
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import HERE, ROOT, WORK, inputs, linux  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
TOKENS = 16*64
STEPS = 50


def compose(version):
    """The measuring program of a version: its own code, with the main function of measure/."""
    out = WORK/"measure"/(version+".vg")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = HERE/"measure"/(version+".vg")
    if source.exists():
        return source
    folder = HERE/version
    loop = (HERE/"measure/train.vg").read_text("utf8")
    files = folder/"files.vg"
    if files.exists():
        text = f'import "{os.path.relpath(files, out.parent)}";\n'.replace("\\", "/") + loop
    else:
        # The first versions keep the loading functions next to main.
        text = (folder/"main.vg").read_text("utf8").split("cpu void main()")[0]
        text = re.sub(r'import "(.+)";', lambda m: 'import "{}";'.format(
            os.path.relpath((folder/m[1]).resolve(), out.parent).replace("\\", "/")), text)
        text += loop.replace("loadWeights", "loadParams").replace("bytes(file,0,", "bytes(file,")
    out.write_text(text, "utf8", newline="\n")
    return out


def build(name):
    target, version = name.split("/")
    p = subprocess.run([str(ROOT/"build/vg"/("vg"+EXE)), "build", str(compose(version)), "--native", str(HERE.parent/"clock.cpp"),
                        "--target", target, "--out", str(WORK/"bin"/target/(version+"-time"))], capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stderr)


def command(name, steps, config="main"):
    if name.startswith(("torch", "cuda")):
        options = [f"--{n}" for n in name.replace("torch", "").split("+") if n]
        return [sys.executable, "-I", "-B", str(HERE/"reference.py"), "time", config, str(max(1, steps//60)), *options]
    if name == "llmc":
        return [str(WORK/"bin"/("llmc"+EXE)), "time", str(WORK/"main"), "16", "1"]
    if name == "linux/llmc-cuda":
        return linux([str(WORK/"bin/llmc-cuda"), "time", str(WORK/"main"), "16"])
    if name == "linux/cuda":
        return linux([os.environ["GPT_LINUX_PYTHON"], "-I", "-B", str(HERE/"reference.py"), "time", "main", "1", "--cuda"])
    name, _, extra = name.partition("+")
    target, version = name.split("/")
    device = os.getenv("VG_TEST_VULKAN", "RTX")
    options = ["--headless", "--device", device, "--storage", "auto"] if target == "vulkan" else []
    folder = WORK/f"bin/{target}/{version}-time"
    program = folder/(version+EXE)  # exercise.py names it after train.vg.
    return [str(program if program.exists() else folder/("train"+EXE)), *options, config, str(steps), *([extra] if extra else [])]


def run(name, steps=60):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("VK_LOADER_LAYERS_ENABLE", None)
    p = subprocess.run(command(name, steps), capture_output=True, text=True, cwd=WORK.parents[1], env=env, timeout=600)
    if p.returncode:
        sys.exit(f"{name}: {p.stdout[-1500:]}{p.stderr[-1500:]}")
    numbers = [line for line in p.stdout.splitlines() if re.fullmatch(r"([-+\d.e]+|nan|-?inf|\s)+", line)]
    values = [float(x) for x in " ".join(numbers).split()[-3:]]
    if not all(map(math.isfinite, values)):
        sys.exit(f"{name}: {values}")
    stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", p.stdout+p.stderr)}
    return values[0]/1000/STEPS, values[1:], stats


def memory(name, config):
    """The largest dedicated video memory and working set of the process, in bytes."""
    p = subprocess.Popen(command(name, 6000 if config == "main" else 60000, config), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=WORK.parents[1])
    script = (f"for ($i=$n=0; $i -lt 40 -and $n -lt 10; $i++) {{ $p = Get-Process -Id {p.pid} -ErrorAction Stop; "
              f"$v = (Get-Counter '\\GPU Process Memory(pid_{p.pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue)"
              ".CounterSamples | Measure-Object CookedValue -Sum; if ($v.Sum) { $n++ }; Write-Output \"$($v.Sum) $($p.PeakWorkingSet64)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout
    p.kill()
    rows = [line.split() for line in out.splitlines() if len(line.split()) == 2]
    return max(float(r[0]) for r in rows), max(int(r[1]) for r in rows), len(rows)


def main():
    args = sys.argv[1:]
    rounds = 5
    if "--rounds" in args:
        at = args.index("--rounds")
        rounds = int(args[at+1])
        del args[at:at+2]
    names = [a for a in args if not a.startswith("--")]
    if "--build" in args:
        for name in names:
            build(name)
        return
    inputs()
    if "--memory" in args:
        for name in names:
            for config in ("smoke", "main"):
                video, working, samples = memory(name, config)
                print(f"{name:22} {config:5} video {video/2**20:8.1f} MiB  working set {working/2**20:8.1f} MiB  "
                      f"{samples} samples")
        return
    if "--stats" in args:
        for name in names:
            a, b = run(name, 10)[2], run(name, 60)[2]
            print(name, json.dumps({k: (b[k]-a[k])/STEPS for k in b if b[k] != a.get(k, 0)}))
            print("   ", {k: b[k] for k in ("peak_pool_bytes", "mapped_arrays", "device_only_memory", "array_allocations", "array_reuses") if k in b})
        return
    results = {name: [] for name in names}
    for i in range(rounds):
        for name in names[i % len(names):]+names[:i % len(names)]:
            results[name].append(run(name))
    for name, runs in results.items():
        ms = sorted(r[0] for r in runs)
        middle = statistics.median(ms)
        print(f"{name:22} {middle:9.3f} ms/step ({ms[0]:.3f} to {ms[-1]:.3f}) {TOKENS/middle*1000:12,.0f} token/s  loss and sample "
              +", ".join(sorted({f"{r[1][0]:.5f} {r[1][1]:.5f}" for r in runs})))
    out = WORK/"timing.jsonl"
    with out.open("a", encoding="utf8") as f:
        f.write(json.dumps({name: [r[:2] for r in runs] for name, runs in results.items()})+"\n")


if __name__ == "__main__":
    main()
