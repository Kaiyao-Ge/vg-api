"""Check the standalone program of a version. Every command is a process of its own: standalone.py NAME [--long]

NAME is vulkan/library, native/manual and so on. The program is build/stage27/bin/NAME/main. Python only starts it and
compares files. --long also trains the main configuration for 1,000 steps.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import ROOT, WORK, digest, inputs  # noqa: E402
from verify import Report  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""


class Program:
    def __init__(self, name):
        self.name = name
        self.path = WORK/"bin"/name/("main"+EXE)
        device = os.getenv("VG_TEST_VULKAN", "RTX")
        self.options = ["--headless", "--device", device, "--storage", "auto"] if name.startswith("vulkan") else []

    def run(self, *args):
        """Return the exit code, the printed lines and all output."""
        p = subprocess.run([str(self.path), *self.options, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
        lines = [line for line in p.stdout.splitlines() if not re.match(r"\d+ kernel |Vulkan: |VG native|\w+=", line)]
        return p.returncode, lines, p.stdout+p.stderr

    def ok(self, *args):
        code, lines, output = self.run(*args)
        if code:
            sys.exit(f"{self.name} {' '.join(map(str, args))}\n{output[-1500:]}")
        return lines


def generated(program, config, state, prompt, count):
    return bytes(int(x) for x in program.ok("generate", config, state, prompt, count))


def main():
    name = sys.argv[1]
    program, report = Program(name), Report()
    out = WORK/"standalone"/name
    inputs()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    texts = dict(smoke=WORK/"smoke/input.txt", main=WORK/"upstream/input.txt")
    print(f"== {name}")

    # Learning, and a state that a new process reads
    s = out/"smoke256.f32"
    program.ok("train", "smoke", 256, texts["smoke"], s, WORK/"smoke/init.f32")
    before = digest(s)
    loss = float(program.ok("validate", "smoke", texts["smoke"], s)[-1])
    report.line(loss <= 5.5841255/2, f"smoke: loss {loss} after 256 updates, 5.58413 at the start")
    right = sum(generated(program, "smoke", s, row[:t], 1) == row[t].encode() for row in ("ababa", "babab") for t in range(1, 5))
    report.line(right == 8, f"smoke: {right} of 8 bytes of the text are right")
    text = generated(program, "smoke", s, "ab", 32)
    report.line(text == b"ab"*16, f"smoke: the trained model continues ab with {text}")
    report.line(digest(s) == before, "validation and generation leave the state file unchanged")

    # Stop after step 7 and go on in a new process
    for config in texts:
        init = WORK/config/"init.f32"
        whole, part, rest = (out/f"{config}-{n}.f32" for n in ("10", "7", "7-10"))
        program.ok("train", config, 10, texts[config], whole, init)
        program.ok("train", config, 7, texts[config], part, init)
        saved = digest(part)
        program.ok("resume", config, 7, texts[config], part, out/"copy.f32")
        report.line(digest(out/"copy.f32") == saved, f"{config}: loading and saving gives the same state")
        program.ok("resume", config, 10, texts[config], part, rest)
        head = np.fromfile(part, "<f4", 12).tolist()
        report.line(head[10:] == [7, 7], f"{config}: header {[int(x) for x in head]}")
        report.line(digest(rest) == digest(whole), f"{config}: 7 steps, a new process and 3 steps give the bytes of 10 steps")
        reference = WORK/"runs"/config/name/"state10.f32"
        report.line(digest(whole) == digest(reference), f"{config}: the same bytes as the program that was compared with PyTorch")

    # Greedy text from the weights of PyTorch after step 10
    for config, prompt in (("smoke", "ab"), ("main", "ROMEO:")):
        text = generated(program, config, WORK/"runs"/config/"torch/state10.f32", prompt, 32)
        expected = np.fromfile(WORK/"runs"/config/"torch/text/bytes.f32", "<f4").astype(int).tolist()
        report.line(list(text) == expected, f"{config}: the 32 bytes after {prompt} are those of PyTorch")

    # Wrong input
    good = out/"main-7.f32"
    before = digest(good)
    a = np.fromfile(good, "<f4")
    P = int(a[9])

    def damaged(name, a):
        a.astype("<f4").tofile(out/name)
        return out/name
    b, c, d, e, f = (a.copy() for _ in range(5))
    b[10] = 6.5
    c[12+2*P+5] = -1e-9
    d[12+5] = np.nan
    e[11] = 8
    f[5] = 8
    (out/"short.txt").write_text("To be, or not to be", "utf8")
    (out/"bytes.f32").write_bytes(good.read_bytes()[:-2])
    cases = [
        ("a text that is too short", "short.txt", good, "shorter than one batch"),
        ("a state that is cut off", texts["main"], damaged("cut.f32", a[:-1000]), "incomplete|cut off"),
        ("a state that ends inside a number", texts["main"], out/"bytes.f32", "E0301"),
        ("a state with data behind its end", texts["main"], damaged("long.f32", np.append(a, 0)), "incomplete|cut off"),
        ("weights without the state of the optimizer", texts["main"], damaged("bare.f32", a[:12+P]), "incomplete|cut off"),
        ("the state of another configuration", texts["main"], out/"smoke-7.f32", "configuration"),
        ("a state of the same size with 8 heads", texts["main"], damaged("heads.f32", f), "configuration"),
        ("a number of updates that is not whole", texts["main"], damaged("half.f32", b), "configuration"),
        ("different numbers of updates and batches", texts["main"], damaged("order.f32", e), "configuration"),
        ("a negative mean of the squares", texts["main"], damaged("negative.f32", c), "damaged|negative"),
        ("a weight that is not a number", texts["main"], damaged("nan.f32", d), "E0301"),
        ("a missing file", texts["main"], out/"missing.f32", "E0301"),
    ]
    for title, text, state, message in cases:
        text = out/text if isinstance(text, str) else text
        code, _, output = program.run("resume", "main", 10, text, state, out/"never.f32")
        first = next((line for line in output.splitlines() if "E0" in line), "")
        report.line(code != 0 and re.search(message, output) is not None and not (out/"never.f32").exists(),
                    f"refused {title}: {first.replace(str(out), '').strip()}")
    program.ok("resume", "main", 10, texts["main"], good, out/"again.f32")
    report.line(digest(good) == before and digest(out/"again.f32") == digest(out/"main-10.f32"),
                "the good state is unchanged and still continues to the same bytes")

    if "--long" in sys.argv:
        lines = program.ok("train", "main", 1000, texts["main"], out/"main1000.f32", WORK/"main/init.f32")
        print("\n".join(lines[-23:]))
        loss = [float(program.ok("validate", "main", texts["main"], s)[-1])
                for s in (WORK/"main/state0.f32", out/"main1000.f32")]
        report.line(loss[1] <= loss[0]-.25, f"main: validation loss {loss[0]} at the start, {loss[1]} after 1,000 updates")
        text = generated(program, "main", out/"main1000.f32", "ROMEO:", 200)
        print("ROMEO:"+text.decode("ascii", "backslashreplace"))
    print("all checks passed" if not report.failed else f"{report.failed} checks failed")
    sys.exit(report.failed > 0)


if __name__ == "__main__":
    main()
