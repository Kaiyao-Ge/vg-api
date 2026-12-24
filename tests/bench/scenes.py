"""Alternate the VG scenes with the hand-written Vulkan programs. Compare the GPU times, then the pictures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import demo  # noqa: E402
from tests.test_scenes import FRAMES, REFERENCES, SCENES, blocks  # noqa: E402

TIMES = "gpu", "gpu p95", "frame", "frame p95"
OUT = demo.BUILD.parent / "scenes"


def compile_scene(name):
    path, folder = demo.EXAMPLES / name / "main.vg", OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    ir = demo.parse(path.read_text(encoding="utf8"), source_path=path)
    demo.compile_program(ir, folder, path)
    (folder / "app.o").write_bytes(demo.compile_object(ir))


def run(command, folder):
    result = subprocess.run(command, cwd=folder, capture_output=True, text=True, env=os.environ | {"VG_PROFILE": "1"})
    if result.returncode:
        raise SystemExit(f"{command}\n{result.stdout}{result.stderr}")
    return result.stdout


def vg(name, frames, cli):
    """Four times in milliseconds and the last picture."""
    text = run([demo.launcher("vulkan"), "--raw", ".", "--device", cli.device, "--storage", "auto", "--headless",
                "--frames", str(frames)], OUT / name)
    times = [int(re.search(rf"\b{key}=(\d+)", text)[1]) / 1000
             for key in ("gpu_us", "gpu_p95_us", "frame_us", "frame_p95_us")]
    return times, (OUT / name / "frame.rgba").read_bytes()[8:]


def hand(name, frames, cli, *options):
    text = run([cli.hand.resolve() / name, "--device", cli.device, "--frames", str(frames), "--out", "hand.rgba",
                *options], OUT / name)
    times = [float(x) for x in re.findall(r"(?m)^(?:gpu|frame) +([\d.]+) ms, p95 ([\d.]+)", text) for x in x]
    return times, (OUT / name / "hand.rgba").read_bytes()


def waiting(name, frames, cli):
    """The hand-written program finishes each frame before the next, as VG does to check the indices."""
    return hand(name, frames, cli, "--wait")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("hand", type=Path, help="Folder of the hand-written programs")
    cli.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    cli.add_argument("--device", default="RTX")
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--frames", type=int, default=300)
    cli.add_argument("--references", action="store_true", help="Only write the reference pictures of the tests")
    cli = cli.parse_args()
    for name in cli.scenes:
        (OUT / name).mkdir(parents=True, exist_ok=True)
        if cli.references:
            for frames in FRAMES:
                demo.save_png(REFERENCES / f"{name}-{frames}.png", 80, 45, blocks(hand(name, frames, cli)[1]))
            continue
        compile_scene(name)
        rows = {vg: [], hand: [], waiting: []}
        for i in range(cli.rounds):
            for program in list(rows)[::-1 if i % 2 else 1]:
                rows[program].append(program(name, cli.frames, cli)[0])
        for title, *times in zip(TIMES, *(zip(*row) for row in rows.values())):
            a, b, c = map(statistics.median, times)
            print(f"{name:9} {title:10} {a:.3f} ms, by hand {b:.3f} = {a/b:.2f}, with --wait {c:.3f} = {a/c:.2f}",
                  flush=True)
        for frames in 1, 2, 10, 30, 60, 120:
            with ThreadPoolExecutor() as pool:
                pictures = pool.map(lambda program: program(name, frames, cli)[1], (vg, hand))
            a, b = (np.frombuffer(picture, np.uint8).reshape(-1, 4).astype(int) for picture in pictures)
            off = abs(a - b).max(1)
            print(f"{name:9} picture {frames:3}: largest difference {off.max()}, {(off > 1).sum()} pixels above 1, "
                  f"{(off > 8).sum()} above 8", flush=True)


if __name__ == "__main__":
    main()
