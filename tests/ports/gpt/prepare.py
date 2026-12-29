"""Write the inputs that every implementation shares. The originals and all results stay in build/stage27.

prepare.py --fetch   download missing originals first
prepare.py --lock    write manifest.json instead of checking against it

GPT_EXERCISE=layers or GPT_EXERCISE=untied selects the changed model of a maintenance exercise for this script,
reference.py and verify.py. Its files are in build/stage27/exercise.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXERCISE = os.environ.get("GPT_EXERCISE", "")
UP = ROOT/"build/stage27/upstream"
# The VG programs read build/stage27 below the current folder.
WORK = ROOT/"build/stage27"/(f"exercise/{EXERCISE}/build/stage27" if EXERCISE else "")
LLMC = "f1e2ace651495b74ae22d45d1723443fd00ecd3a"
CHAR_RNN = "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e"
RAW = "https://raw.githubusercontent.com/karpathy/"
CONFIGS = {
    "smoke": dict(B=2, T=4, C=8, H=1, L=1, V=256),
    "main": dict(B=16, T=64, C=64, H=4, L=3 if EXERCISE == "layers" else 2, V=256),
}
UNTIED = EXERCISE == "untied"
MAGIC = [27001, 1]
GELU = [0, .001, -.001, 1, -1, 5, -5, 10, -10.]


def layout(c):
    """The parameter fields in file order: field first, then layer."""
    C, L = c["C"], c["L"]
    return [("wte", (c["V"], C)), ("wpe", (c["T"], C)),
            ("ln1w", (L, C)), ("ln1b", (L, C)), ("qkvw", (L, 3*C, C)), ("qkvb", (L, 3*C)),
            ("attprojw", (L, C, C)), ("attprojb", (L, C)), ("ln2w", (L, C)), ("ln2b", (L, C)),
            ("fcw", (L, 4*C, C)), ("fcb", (L, 4*C)), ("fcprojw", (L, C, 4*C)), ("fcprojb", (L, C)),
            ("lnfw", (C,)), ("lnfb", (C,)), *([("head", (c["V"], C))] if UNTIED else [])]


def split(flat, c):
    """Cut one array of all parameters into named fields."""
    fields, at = {}, 0
    for name, shape in layout(c):
        n = math.prod(shape)
        fields[name] = flat[at:at+n].reshape(shape)
        at += n
    assert at == flat.size
    return fields


def header(c, updates):
    P = sum(math.prod(shape) for _, shape in layout(c))
    return [*MAGIC, c["B"], c["T"], c["C"], c["H"], c["L"], c["V"], c["V"], P, updates, updates]


def initial(c):
    import torch
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(42)
    fields = {name: torch.zeros(shape) for name, shape in layout(c)}
    for name in ("ln1w", "ln2w", "lnfw"):
        fields[name].fill_(1)
    fields["wte"].normal_(0, .02, generator=g)
    fields["wpe"].normal_(0, .02, generator=g)
    for l in range(c["L"]):
        for name in ("qkvw", "attprojw", "fcw", "fcprojw"):
            std = .02/math.sqrt(2*c["L"]) if "proj" in name else .02
            fields[name][l] = torch.empty(fields[name][l].shape).normal_(0, std, generator=g)
    if UNTIED:
        fields["head"].copy_(fields["wte"])
    return np.concatenate([fields[name].numpy().ravel() for name, _ in layout(c)])


def batches(text, count, c):
    """The first count batches of a segment, as [count, 2, B, T]."""
    B, T = c["B"], c["T"]
    rows = (len(text)-1)//(B*T)*B
    starts = (np.arange(count*B) % rows)*T
    x = text[starts[:, None]+np.arange(T+1)]
    return np.stack([x[:, :-1], x[:, 1:]], 1).reshape(count, B, 2, T).swapaxes(1, 2).astype("<i4")


def linux(command):
    """A command for a program built on Linux. On Windows it runs in WSL."""
    if os.name != "nt":
        return command
    return ["wsl", "--", *(re.sub(r"^([A-Za-z]):", lambda m: "/mnt/"+m[1].lower(), a).replace("\\", "/") for a in command)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    """Stop if an input differs from manifest.json."""
    manifest = json.loads((HERE/"manifest.json").read_text("utf8"))
    text = {"upstream/input.txt": dict(sha256=manifest["upstream"]["input.txt"])}
    for name, file in (manifest["exercises"][EXERCISE] if EXERCISE else manifest["files"] | text).items():
        if digest(WORK/name) != file["sha256"]:
            sys.exit(f"{name} differs from manifest.json. Run prepare.py.")


def fetch(upstream):
    for name, sha in upstream.items():
        path = UP/name
        if not path.exists():
            if "--fetch" not in sys.argv:
                sys.exit(f"Missing {path}. Run again with --fetch.")
            url = RAW + (f"llm.c/{LLMC}/{name[6:]}" if name.startswith("llm.c/") else
                         f"char-rnn/{CHAR_RNN}/data/tinyshakespeare/{name}")
            with urllib.request.urlopen(url, timeout=60) as f:
                data = f.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if digest(path) != sha:
            sys.exit(f"Unexpected content: {path}")


def main():
    lock = HERE/"manifest.json"
    manifest = json.loads(lock.read_text("utf8"))
    fetch(manifest["upstream"])
    text = (UP/"input.txt").read_bytes().replace(b"\r\n", b"\n")
    cut = 9*len(text)//10
    corpus = np.frombuffer(text, np.uint8)
    rows = np.frombuffer(b"ababababab", np.uint8)
    files = {}
    (WORK/"bin").mkdir(parents=True, exist_ok=True)

    def write(name, data):
        path = WORK/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.tobytes())
        files[name] = dict(type=data.dtype.str, shape=list(data.shape), bytes=data.nbytes, sha256=digest(path))

    for name, c in CONFIGS.items():
        theta = initial(c)
        head = np.zeros(256, "<i4")
        head[:8] = [20240326, 3, c["T"], c["V"], c["L"], c["H"], c["C"], c["V"]]
        write(f"{name}/init.f32", theta.astype("<f4"))
        # The same weights as a state of the protocol, before the first update.
        write(f"{name}/state0.f32", np.concatenate([header(c, 0), theta, 0*theta, 0*theta]).astype("<f4"))
        write(f"{name}/init.bin", np.concatenate([head.view("<f4"), theta]).astype("<f4"))
        if name == "smoke":
            x = np.stack([rows[0:5], rows[1:6]])
            write("smoke/input.txt", np.frombuffer(b"ababa\nbabab\n", np.uint8))
            write("smoke/train.i32", np.stack([x[:, :-1], x[:, 1:]])[None].astype("<i4"))
        else:
            write("main/train.i32", batches(corpus[:cut], 1000, c))
            write("main/val.i32", batches(corpus[cut:], 16, c))
    if EXERCISE:
        write("upstream/input.txt", corpus)
        if "--lock" in sys.argv:
            manifest.setdefault("exercises", {})[EXERCISE] = files
            lock.write_text(json.dumps(manifest, indent=1)+"\n", "utf8", newline="\n")
        elif manifest["exercises"][EXERCISE] != files:
            sys.exit("The generated files differ from manifest.json.")
    elif "--lock" in sys.argv:
        import torch
        manifest.update(
            protocol=MAGIC, llm_c=LLMC, char_rnn=CHAR_RNN, configs=CONFIGS, seed=42, split=cut,
            corpus=dict(bytes=len(text), sha256=hashlib.sha256(text).hexdigest()),
            rule="row b of batch k starts at ((k mod M)*B+b)*T, M=(n-1)//(B*T), update u uses k=u-1",
            command="prepare.py --fetch", python=platform.python_version(), torch=torch.__version__,
            numpy=np.__version__, files=files)
        lock.write_text(json.dumps(manifest, indent=1)+"\n", "utf8", newline="\n")
    elif manifest["files"] != files:
        sys.exit("The generated files differ from manifest.json.")
    print(len(files), "files match manifest.json")


if __name__ == "__main__":
    main()
