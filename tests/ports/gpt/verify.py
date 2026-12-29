"""Run the numeric checks of the protocol for one implementation: verify.py NAME [smoke] [main] [--long]

The reference is PyTorch on the CPU. NAME is torch, cuda, llmc, llmc-cuda or a program built with VG, written as
vulkan/manual or native/manual. The programs are in build/stage27/bin. All runs go to build/stage27/runs.
llmc-cuda overwrites its activations during a step, so only its losses, gradients and updates are compared.
--long trains the main configuration for 1,000 steps instead. The protocol limits only the learning of this run.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import CONFIGS, HERE, UNTIED, WORK, header, inputs, linux, split  # noqa: E402
import check  # noqa: E402

RUNS = WORK/"runs"
EXE = ".exe" if os.name == "nt" else ""


def command(name, mode, config, *rest):
    rest = [str(a) for a in rest]
    if name in ("torch", "cuda"):
        return [sys.executable, "-I", "-B", str(HERE/"reference.py"), mode, config, *rest, *(["--cuda"] if name == "cuda" else [])]
    if name == "llmc":
        return [str(WORK/"bin"/("llmc"+EXE)), mode, str(WORK/config), str(CONFIGS[config]["B"]), *rest]
    if name == "llmc-cuda":
        return linux([str(WORK/"bin/llmc-cuda"), mode, str(WORK/config), str(CONFIGS[config]["B"]), *rest])
    # VG reads files of floats. special() writes its batches in both types.
    device = os.getenv("VG_TEST_VULKAN", "RTX")
    options = ["--headless", "--device", device, "--storage", "auto"] if name.startswith("vulkan") else []
    return [str(WORK/f"bin/{name}-check"/("check"+EXE)), *options, mode, config,
            *(a.replace(".i32", ".f32").replace("\\", "/") for a in rest)]


def call(name, mode, config, *rest):
    folders = [Path(a) for a in rest if isinstance(a, Path) and not a.suffix]
    for f in folders:
        for sub in ("", "1", "10") if mode == "train" else ("",):
            (f/sub).mkdir(parents=True, exist_ok=True)
    p = subprocess.run(command(name, mode, config, *rest), capture_output=True, text=True, timeout=600,
                       cwd=WORK.parents[1])
    if p.returncode:
        raise RuntimeError(f"{name} {mode} {config} ended with {p.returncode}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
    return p.stdout


def torch(mode, config, *rest):
    """The reference. It runs again only if a script or an input has changed, so several checks can run at once."""
    done = next(a for a in rest if isinstance(a, Path) and not a.suffix)/(mode+".done")
    # inputs() has compared the files of the manifest.
    sources = [HERE/n for n in ("manifest.json", "prepare.py", "reference.py", "verify.py")]
    sources += [a for a in rest if isinstance(a, Path) and a.suffix]
    key = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    if not done.exists() or done.read_text() != key:
        call("torch", mode, config, *rest)
        done.write_text(key)


class Report:
    def __init__(self):
        self.failed = 0

    def line(self, ok, text):
        self.failed += not ok
        print(("ok    " if ok else "FAIL  ")+text, flush=True)

    def arrays(self, title, pairs):
        """pairs of name, reference, actual, limit"""
        rows = []
        for name, a, b, limit in pairs:
            check.compare(name, a, b, limit, rows)
        bad = [r for r in rows if r[2] > 1]
        worst = max(rows, key=lambda r: r[2])
        self.line(not bad, f"{title}: {len(rows)} arrays, {len(bad)} outside, worst {worst[2]:.3f} of the limit in {worst[0]}")
        if bad:
            print(check.table(bad))


def states(folder, c):
    return check.state(folder/"state.f32", c)


def dumps(ref, actual, c):
    for names, limit in ((check.FORWARD, "forward"), (check.BACKWARD, "gradient")) if actual.parent.name != "llmc-cuda" else ():
        for n in names:
            yield n, *(check.read(d/(n+".f32"), check.shape(n, c)) for d in (ref, actual)), limit
    a, b = (np.array([states(d, c)[0]]) for d in (ref, actual))
    yield "updates", a, b, "forward"
    a, b = (split(check.read(d/"grads.f32"), c) for d in (ref, actual))
    for n in a:
        yield "grad."+n, a[n], b[n], "gradient"
    for limit, x, y in list(zip(("theta", "m", "v"), states(ref, c)[1], states(actual, c)[1]))[1:]:
        for n in x:
            yield f"{limit}.{n}", x[n], y[n], limit


def fields(limits, expected, actual):
    for limit, a, b in zip(limits, expected, actual):
        for n in a:
            yield f"{limit}.{n}", a[n], b[n], limit


def drift(ref, actual, c):
    """Two runs that trained on their own. Every array goes to drift.txt, the protocol has no limit for them."""
    rows = []
    a, b = (states(d, c)[1][0] for d in (ref, actual))
    for row in [*dumps(ref, actual, c), *fields(["theta"], [a], [b])]:
        check.compare(*row, rows)
    (actual/"drift.txt").write_text(check.table(rows)+"\n", "utf8")
    worst = max(rows, key=lambda r: r[2])
    a, b, g, h = (np.fromfile(d/n, "<f4")[k:k+header(c, 0)[9]] for n, k in (("state.f32", 12), ("grads.f32", 0)) for d in (ref, actual))
    i = abs(a-b).argmax()
    print(f"      drift at step {actual.name}: worst {worst[2]:.3f} of the limit in {worst[0]}, largest difference of a weight "
          f"{abs(a-b)[i]:.1e} at {i}, its gradients {g[i]:.3e} and {h[i]:.3e}")


def decay(report, name, config, folder):
    """The decay of the usual weights is smaller than the limit. These are between -2 and 2 and have no gradient."""
    c = CONFIGS[config]
    P = header(c, 0)[9]
    folder.mkdir()
    np.concatenate([header(c, 0), 2*np.sin(np.arange(P)), np.zeros(2*P)]).astype("<f4").tofile(folder/"start.f32")
    np.zeros(P, "<f4").tofile(folder/"grads.f32")
    call(name, "update", config, folder/"start.f32", folder/"grads.f32", folder)
    report.arrays("decay of every weight", fields(
        ("decay", "m", "v"), check.own(c, folder/"start.f32", folder), states(folder, c)[1]))


def special(config):
    """Bytes 0 and 255 and repeated bytes. In the second batch only the later half of row 0 differs."""
    c = CONFIGS[config]
    g = np.random.default_rng(27)
    x = g.integers(0, 256, (2, c["B"], c["T"]), dtype="<i4")
    x[0, 0, :4] = [0, 255, 0, 0]
    x[0, 1, :4] = [255, 255, 255, 0]
    x[1, 0, :4] = [255, 0, 0, 255]
    y = x.copy()
    y[0, 0, c["T"]//2:] = (y[0, 0, c["T"]//2:]+1+g.integers(0, 254, c["T"]//2)) % 256
    paths = [RUNS/config/"special.i32", RUNS/config/"later.i32"]
    for path, a in zip(paths, (x, y)):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != a.astype("<i4").tobytes():
            a.astype("<i4").tofile(path)
            a.astype("<f4").tofile(path.with_suffix(".f32"))
    return paths


def differences(report, name, folder):
    """Central differences of the smoke loss in double precision against the analytic gradients."""
    import torch
    from torch.nn import functional as F
    import reference
    c = CONFIGS["smoke"]
    theta = np.fromfile(WORK/"smoke/init.f32", "<f4").astype("f8")
    run = reference.Run(c, dtype=torch.float64)
    x, y = reference.batches("smoke", "train.i32", "cpu")[0]

    def loss(a):
        reference.fill(run.model.fields(), a, c)
        with torch.no_grad():
            return F.cross_entropy(run.model(x).flatten(0, 1), y.flatten()).item()
    ref = check.read(RUNS/"smoke/torch/1/grads.f32")
    actual = check.read(folder/"grads.f32")
    index = split(np.arange(theta.size), c)
    points = [(n, int(i.flat[abs(ref[i]).argmax()])) for n, i in index.items()]
    C = c["C"]
    for k, part in enumerate("QKV"):
        i = index["qkvw"][0, k*C:(k+1)*C]
        points.append(("qkvw "+part, int(i.flat[abs(ref[i]).argmax()])))
    points += [("wte seen", int(index["wte"][97, 3])), ("wte unseen", int(index["wte"][200, 3]))]
    h, worst = 1e-5, 0
    for n, i in points:
        a, b = theta.copy(), theta.copy()
        a[i] += h
        b[i] -= h
        d = (loss(a)-loss(b))/(2*h)
        scaled = abs(actual[i]-d)/(3e-6+2e-3*abs(d))
        worst = max(worst, scaled)
        if scaled > 1 or "--all" in sys.argv:
            print(f"      {n:12} {i:6} difference {d: .8g} {name} {actual[i]: .8g}")
    report.line(worst <= 1, f"central differences: {len(points)} coordinates, worst {worst:.3f} of the limit")


def verify(report, name, config):
    c = CONFIGS[config]
    base, out = RUNS/config/"torch", RUNS/config/name
    print(f"== {name} {config}")
    shutil.rmtree(out, ignore_errors=True)
    torch("train", config, 10, base)
    if name != "torch":
        call(name, "train", config, 10, out)
    a, b = (check.read(d/"losses.f32") for d in (base, out))
    for u, limit in ((1, 3e-5), (10, 2e-3)):
        report.line(abs(a[u-1]-b[u-1]) <= limit, f"trained from the start, loss at step {u}: {b[u-1]:.7f}, reference {a[u-1]:.7f}")
        drift(base/str(u), out/str(u), c)
    if config == "main":
        a, b = (check.read(d/"val.f32") for d in (base, out))
        report.arrays("validation loss after 0 and 10 updates", [("validation", a, b, "forward")])
    decay(report, name, config, out/"decay")
    for u in (1, 10):
        start = WORK/config/"state0.f32" if u == 1 else base/"state9.f32"
        call(name, "step", config, start, out/f"same{u}")
        report.arrays(f"step {u} from the same state", dumps(base/str(u), out/f"same{u}", c))
        report.arrays(f"step {u} against its own gradients", fields(
            ("theta", "m", "v"), check.own(c, start, out/f"same{u}"), states(out/f"same{u}", c)[1]))
        call(name, "update", config, start, base/str(u)/"grads.f32", out/f"update{u}")
        report.arrays(f"update {u} with the reference gradients", fields(
            ("theta", "m", "v"), states(base/str(u), c)[1], states(out/f"update{u}", c)[1]))
        if UNTIED:
            theta = states(out/f"same{u}", c)[1][0]
            grads = split(check.read(out/f"same{u}/grads.f32"), c)
            train = np.fromfile(WORK/config/"train.i32", "<i4").reshape(-1, 2, c["B"], c["T"])
            unseen = np.setdiff1d(np.arange(256), train[(u-1) % len(train), 0])
            report.line((theta["wte"] != theta["head"]).any() and not grads["wte"][unseen].any() and grads["head"][unseen].any(),
                        "both matrices change independently")
        if name == "llmc-cuda":
            continue
        att, probs = (check.read(out/f"same{u}"/(n+".f32"), check.shape(n, c)).astype("f8") for n in ("att", "probs"))
        worst = max(abs(att.sum(-1)-1).max(), abs(probs.sum(-1)-1).max())
        future = np.count_nonzero(np.triu(att, 1))
        report.line(worst <= 1e-5 and not future, f"row sums differ from 1 by at most {worst:.1e}, {future} nonzero future weights")
    batch, later = special(config)
    start = WORK/config/"state0.f32"
    torch("step", config, start, base/"special", batch)
    call(name, "step", config, start, out/"special", batch)
    if name == "llmc-cuda":
        report.arrays("bytes 0 and 255 and repeated bytes", dumps(base/"special", out/"special", c))
        if config == "smoke":
            differences(report, name, out/"same1")
        return
    call(name, "step", config, start, out/"later", later)
    report.arrays("bytes 0 and 255 and repeated bytes", dumps(base/"special", out/"special", c))
    x, y = (check.read(out/n/"logits.f32", check.shape("logits", c)) for n in ("special", "later"))
    half = c["T"]//2
    report.arrays("a later byte leaves earlier positions and other rows unchanged",
                  [("row 0", x[0, :half], y[0, :half], "forward"), ("other rows", x[1:], y[1:], "forward")])
    report.line(abs(x[0, half:]-y[0, half:]).max() > 1e-3, "the later bytes change the later logits")
    prompt = "ab" if config == "smoke" else "ROMEO:"
    torch("generate", config, base/"state10.f32", prompt, base/"text")
    call(name, "generate", config, base/"state10.f32", prompt, out/"text")
    x, y = (check.read(d/"text/logits.f32", (32, c["V"])) for d in (base, out))
    a, b = (check.read(d/"text/bytes.f32") for d in (base, out))
    report.arrays("logits of 32 generated bytes", [("logits", x, y, "forward")])
    report.line((a == b).all(), "generated " + repr(bytes(b.astype(int).tolist()))[1:])
    if name.startswith(("vulkan", "native")):
        call(name, "batches", config, out)
        for n in ("train",) if config == "smoke" else ("train", "val"):
            a, b = np.fromfile(WORK/config/(n+".i32"), "<i4"), check.read(out/(n+"-batches.f32"))
            report.line(a.size == b.size and (a == b.astype("<i4")).all() and (b == b.astype("<i4")).all(),
                        f"{n} batches: {b.size} bytes as in {n}.i32")
        report.line((WORK/config/"init.f32").read_bytes() == (out/"init.f32").read_bytes(), "initial weights are identical")
    if config == "smoke":
        differences(report, name, out/"same1")
        torch("gelu", config, base)
        call(name, "gelu", config, out)
        a, b = (check.read(d/"gelu.f32", (2, 9)) for d in (base, out))
        report.arrays("GELU", [("value", a[0], b[0], "forward"), ("derivative", a[1], b[1], "gradient")])


def long(report, name):
    """Compare 1,000 steps with PyTorch."""
    shutil.rmtree(RUNS/"long"/name, ignore_errors=True)
    torch("train", "main", 1000, RUNS/"long"/"torch")
    if name != "torch":
        call(name, "train", "main", 1000, RUNS/"long"/name)
    a, b = (check.read(RUNS/"long"/n/"val.f32").reshape(-1, 2) for n in ("torch", name))
    for (u, x), (_, y) in zip(a, b):
        print(f"      validation loss after {u:4.0f} updates {y:.6f}, reference {x:.6f}")
    report.line(b[-1, 0] == 1000 and b[-1, 1] <= b[0, 1]-.25, "1,000 updates lower the validation loss by at least 0.25")
    a, b = (check.read(RUNS/"long"/n/"losses.f32") for n in ("torch", name))
    print(f"      largest difference of a training loss {abs(a-b).max():.1e} at step {abs(a-b).argmax()+1}")


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    report = Report()
    inputs()
    if "--long" in sys.argv:
        long(report, names[0])
    else:
        for config in names[1:] or CONFIGS:
            verify(report, names[0], config)
    print("all checks passed" if not report.failed else f"{report.failed} checks failed")
    sys.exit(report.failed > 0)


if __name__ == "__main__":
    main()
