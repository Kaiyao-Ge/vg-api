"""Run the small cases of this folder. The line "// expect:" of a case names its error, or everything it prints.
The line "// writers:" names the arrays whose writes the compiled program checks at run time.

run.py [NAME...] [--target vulkan|native]
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def run(case, target):
    """Return the expected text and what happened."""
    expected = " ".join(re.findall(r"^// expect: (.*)$", case.read_text("utf8"), re.M))
    device = os.getenv("VG_TEST_VULKAN", "RTX")
    options = ["--headless", "--device", device, "--storage", "auto"] if target == "vulkan" else []
    p = subprocess.run([str(ROOT/"build/vg/vg"), "run", str(case), "--target", target,
                        "--out", str(ROOT/"build/stage27/repro"/target/case.stem), *(["--", *options] if options else [])],
                       capture_output=True, text=True, cwd=ROOT)
    if re.match(r"E\d{4} ", expected):
        code, text = expected.split(" ", 1)
        return expected, p.returncode != 0 and code in p.stderr and text in p.stderr, p.stdout+p.stderr
    printed = [line for line in p.stdout.splitlines()
               if not re.match(r"\d+ kernel |Vulkan: |VG native|\w+=|D:", line) and not line.endswith(".exe")]
    return expected, p.returncode == 0 and " ".join(printed) == expected, p.stdout+p.stderr


def writers(case):
    """The arrays with a run-time check of the writes, or None if the case does not name them."""
    m = re.search(r"^// writers:(.*)$", case.read_text("utf8"), re.M)
    if not m:
        return None
    p = subprocess.run([str(ROOT/"build/vg/vg"), "check", str(case), "--plan"], capture_output=True, text=True, cwd=ROOT)
    found = {c["array"] for e in json.loads(p.stdout)["entries"] for k in e["plan"] for c in k["checks"] if c["kind"] == "writers"}
    return m[1].split(), sorted(found)


def main():
    args = sys.argv[1:]
    targets = ["vulkan", "native"]
    if "--target" in args:
        at = args.index("--target")
        targets = [args[at+1]]
        del args[at:at+2]
    failed = 0
    for case in sorted(HERE.glob("*.vg")):
        if args and case.stem not in args:
            continue
        checked = writers(case)
        if checked:
            same = sorted(checked[0]) == checked[1]
            failed += not same
            print(f"{'ok  ' if same else 'FAIL'} plan    {case.stem:28} checked writes: {' '.join(checked[1]) or 'none'}")
        for target in targets:
            expected, ok, output = run(case, target)
            print(f"{'ok  ' if ok else 'FAIL'} {target:7} {case.stem:28} {expected}")
            if not ok:
                failed += 1
                print(output)
    sys.exit(failed != 0)


if __name__ == "__main__":
    main()
