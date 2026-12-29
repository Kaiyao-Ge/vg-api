"""The same model in PyTorch: eager FP32, autograd and AdamW. The commands are the same as in reference.c.

train CONFIG STEPS OUT        from the initial weights, with all arrays at steps 1 and 10
step CONFIG STATE OUT [BATCH] one step from a saved state, with all arrays. BATCH replaces the training batch.
update CONFIG STATE GRADS OUT the optimizer alone
generate CONFIG STATE PROMPT OUT
gelu CONFIG OUT               GELU and its derivative at the points of prepare.py
time CONFIG ROUNDS
counts CONFIG --cuda          kernels and copies of one step, and the largest memory
"""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import CONFIGS, GELU, UNTIED, WORK, header, layout, split  # noqa: E402


class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.ln1 = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3*C)
        self.attproj = nn.Linear(C, C)
        self.ln2 = nn.LayerNorm(C)
        self.fc = nn.Linear(C, 4*C)
        self.fcproj = nn.Linear(4*C, C)

    def forward(self, x, mask, keep):
        B, T, C = x.shape
        qkv = keep("qkv", self.qkv(keep("ln1", self.ln1(x))))
        q, k, v = (a.view(B, T, self.H, C//self.H).transpose(1, 2) for a in qkv.split(C, 2))
        preatt = keep("preatt", q @ k.transpose(-2, -1)/math.sqrt(C//self.H))
        att = keep("att", F.softmax(preatt.masked_fill(mask, -math.inf), -1))
        atty = keep("atty", (att @ v).transpose(1, 2).reshape(B, T, C))
        x = keep("residual2", x + keep("attproj", self.attproj(atty)))
        fch = keep("fch", self.fc(keep("ln2", self.ln2(x))))
        return keep("residual3", x + keep("fcproj", self.fcproj(keep("fch_gelu", F.gelu(fch, approximate="tanh")))))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c["V"], c["C"])
        self.wpe = nn.Embedding(c["T"], c["C"])
        self.blocks = nn.ModuleList(Block(c["C"], c["H"]) for _ in range(c["L"]))
        self.lnf = nn.LayerNorm(c["C"])
        if UNTIED:
            self.head = nn.Parameter(self.wte.weight.detach().clone())
        self.register_buffer("mask", torch.ones(c["T"], c["T"], dtype=torch.bool).triu(1))
        self.register_buffer("position", torch.arange(c["T"]))

    def forward(self, x, keep=lambda name, a: a):
        h = keep("encoded", self.wte(x) + self.wpe(self.position))
        for block in self.blocks:
            h = block(h, self.mask, keep)
        return keep("logits", F.linear(keep("lnf", self.lnf(h)), self.head if UNTIED else self.wte.weight))

    def fields(self):
        """The parameters of each field of the common file format, one tensor per layer."""
        names = dict(ln1w="ln1.weight", ln1b="ln1.bias", qkvw="qkv.weight", qkvb="qkv.bias",
                     attprojw="attproj.weight", attprojb="attproj.bias", ln2w="ln2.weight", ln2b="ln2.bias",
                     fcw="fc.weight", fcb="fc.bias", fcprojw="fcproj.weight", fcprojb="fcproj.bias")
        whole = dict(wte=self.wte.weight, wpe=self.wpe.weight, lnfw=self.lnf.weight, lnfb=self.lnf.bias)
        if UNTIED:
            whole["head"] = self.head
        return {name: [whole[name]] if name in whole else [b.get_parameter(names[name]) for b in self.blocks]
                for name, _ in layout(self.c)}


def flat(fields):
    return torch.cat([t.detach().reshape(-1) for ts in fields.values() for t in ts]).cpu().numpy()


def fill(fields, values, c):
    with torch.no_grad():
        for name, a in split(values, c).items():
            for t, part in zip(fields[name], a.reshape(len(fields[name]), *fields[name][0].shape), strict=True):
                t.copy_(torch.from_numpy(part.copy()))


class Run:
    def __init__(self, c, device="cpu", dtype=torch.float32, optimizer=None):
        self.c = c
        self.device = device
        self.model = GPT(c).to(device, dtype)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01,
                                     foreach=optimizer == "foreach", fused=optimizer == "fused", amsgrad=False)
        self.updates = 0

    def moments(self, key):
        return {name: [self.opt.state[p][key] for p in ps] for name, ps in self.model.fields().items()}

    def load(self, path):
        """Read bare initial weights, or a state with both moments."""
        a = np.fromfile(path, "<f4")
        P = header(self.c, 0)[9]
        if a.size == P:
            fill(self.model.fields(), a, self.c)
            return
        assert a[:10].tolist() == header(self.c, 0)[:10] and a.size == 12+3*P
        self.updates = int(a[10])
        fill(self.model.fields(), a[12:12+P], self.c)
        if self.updates:
            for p in self.model.parameters():
                self.opt.state[p] = dict(step=torch.tensor(float(self.updates)),
                                         exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            fill(self.moments("exp_avg"), a[12+P:12+2*P], self.c)
            fill(self.moments("exp_avg_sq"), a[12+2*P:], self.c)

    def save(self, path):
        P = [flat(self.model.fields()), flat(self.moments("exp_avg")), flat(self.moments("exp_avg_sq"))]
        np.concatenate([np.array(header(self.c, self.updates), "<f4"), *P]).astype("<f4").tofile(path)

    def update(self):
        self.opt.step()
        self.updates += 1

    def step(self, batch, out=None):
        """One training step. With out, every intermediate array is written there."""
        x, y = batch
        kept = {}

        def keep(name, a):
            if out:
                a.retain_grad()
                kept.setdefault(name, []).append(a)
            return a
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(x, keep)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        if out:
            out.mkdir(parents=True, exist_ok=True)
            flat({n: [p.grad for p in ps] for n, ps in self.model.fields().items()}).tofile(out/"grads.f32")
        self.update()
        if out:
            self.dump(kept, y, loss, out)
            self.save(out/"state.f32")
        return loss.detach()

    def dump(self, kept, y, loss, out):
        def write(name, tensors):
            torch.stack(tensors).cpu().numpy().astype("<f4").tofile(out/(name+".f32"))
        inputs = dict(ln1=[*kept["encoded"], *kept["residual3"][:-1]], ln2=kept["residual2"],
                      lnf=kept["residual3"][-1:])
        with torch.no_grad():
            for name, xs in inputs.items():
                write(name+"_mean", [x.mean(-1) for x in xs])
                write(name+"_rstd", [(x.var(-1, unbiased=False)+1e-5).rsqrt() for x in xs])
            logits = kept["logits"][0]
            write("probs", [F.softmax(logits, -1)])
            write("losses", [F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")])
            write("mean_loss", [loss])
            for name, xs in kept.items():
                write(name, [x.tril() for x in xs] if name == "preatt" else xs)
            for name in ("logits", "lnf", "residual3", "residual2", "fch", "preatt", "qkv", "encoded"):
                write("d"+name, [x.grad for x in kept[name]])


def batches(config, path, device):
    c = CONFIGS[config]
    a = np.fromfile(WORK/config/path, "<i4").reshape(-1, 2, c["B"], c["T"])
    return torch.from_numpy(a).long().to(device)


@torch.no_grad()
def validate(run, val):
    return float(np.mean([F.cross_entropy(run.model(x).flatten(0, 1), y.flatten()).item() for x, y in val]))


def generate(run, prompt, count=32):
    """Greedy choice from the last T bytes. Returns the bytes and the logits of each choice."""
    text, rows = list(prompt), []
    T = run.c["T"]
    with torch.no_grad():
        for _ in range(count):
            last = text[-T:]
            x = torch.tensor(last+[0]*(T-len(last)), device=run.device)[None]
            row = run.model(x)[0, len(last)-1].cpu().numpy()
            rows.append(row)
            text.append(int(row.argmax()))
    return bytes(text[len(prompt):]), np.stack(rows)


def main():
    args = sys.argv[1:]
    device = "cuda" if "--cuda" in args else "cpu"
    optimizer = next((n for n in ("foreach", "fused") if "--"+n in args), None)
    args = [a for a in args if not a.startswith("--")]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    mode, config = args[:2]
    c = CONFIGS[config]
    run = Run(c, device, optimizer=optimizer)
    data = batches(config, "train.i32", "cpu" if mode in ("time", "counts") else device)
    if mode in ("time", "counts"):
        data = data[:1].to(device)
    if mode == "train":
        steps, out = int(args[2]), Path(args[3])
        out.mkdir(parents=True, exist_ok=True)
        run.load(WORK/config/"init.f32")
        val = batches(config, "val.i32", device) if config == "main" else None
        points = []

        def point(u):
            if val is not None and u in (0, 10, 100, 500, 1000):
                points.extend([u, validate(run, val)])
        losses = []
        point(0)
        for u in range(1, steps+1):
            losses.append(run.step(data[(u-1) % len(data)], out/str(u) if u in (1, 10) else None))
            if u <= 10 or u == steps:
                run.save(out/f"state{u}.f32")
            point(u)
        torch.stack(losses).cpu().numpy().tofile(out/"losses.f32")
        np.array(points, "<f4").tofile(out/"val.f32")
        print("loss", losses[0].item(), losses[-1].item(), "validation", points)
        if config == "smoke":
            x, y = data[0]
            logits = run.model(x)
            print("after", F.cross_entropy(logits.flatten(0, 1), y.flatten()).item(),
                  "correct", int((logits.argmax(-1) == y).sum()))
    elif mode == "step":
        run.load(args[2])
        batch = batches(config, Path(args[4]).resolve(), device)[0] if len(args) > 4 else data[run.updates % len(data)]
        run.step(batch, Path(args[3]))
    elif mode == "gelu":
        x = torch.tensor(GELU, requires_grad=True, device=device)
        y = F.gelu(x, approximate="tanh")
        y.sum().backward()
        torch.stack([y.detach(), x.grad]).cpu().numpy().tofile(Path(args[2])/"gelu.f32")
    elif mode == "update":
        run.load(args[2])
        for p in run.model.parameters():
            p.grad = torch.zeros_like(p)
        fill({n: [p.grad for p in ps] for n, ps in run.model.fields().items()}, np.fromfile(args[3], "<f4"), c)
        run.update()
        Path(args[4]).mkdir(parents=True, exist_ok=True)
        run.save(Path(args[4])/"state.f32")
    elif mode == "generate":
        run.load(args[2])
        text, rows = generate(run, args[3].encode())
        Path(args[4]).mkdir(parents=True, exist_ok=True)
        rows.tofile(Path(args[4])/"logits.f32")
        np.array(list(text), "<f4").tofile(Path(args[4])/"bytes.f32")
        print(text)
    elif mode == "time":
        for _ in range(int(args[2])):
            run = Run(c, device, optimizer=optimizer)
            run.load(WORK/config/"init.f32")
            losses = []
            for u in range(60):
                if u == 10:
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                losses.append(run.step(data[0]))
            if device == "cuda":
                torch.cuda.synchronize()
            us = (time.perf_counter_ns()-start)//1000
            parts = run.model.fields(), run.moments("exp_avg"), run.moments("exp_avg_sq")
            print(us, losses[-1].item(), sum(ts[0].flatten()[0].item() for part in parts for ts in part.values()))
    elif mode == "counts":
        # The work on the GPU in one step, after ten others, and the largest memory of all steps
        run.load(WORK/config/"init.f32")
        for _ in range(10):
            run.step(data[0])
        with torch.profiler.profile() as profile:
            run.step(data[0])
            torch.cuda.synchronize()
        names = [e.name for e in profile.events() if e.device_type.name == "CUDA"]
        copies = sum(n.startswith(("Memcpy", "Memset")) for n in names)
        print("kernels", len(names)-copies, "copies and fills", copies)
        print("largest memory of the tensors", torch.cuda.max_memory_allocated(), "reserved", torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
