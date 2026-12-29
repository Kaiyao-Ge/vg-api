"""Seal a version of the VG program, or check the sealed ones.

snapshot.py FOLDER "NOTE"   write FOLDER/snapshot.json, which must not exist yet
snapshot.py                 compare every sealed version with its hashes
"""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(path):
    # Git may check out other line ends.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    if len(sys.argv) > 2:
        folder = HERE/sys.argv[1]
        lock = folder/"snapshot.json"
        if lock.exists():
            sys.exit(f"{lock} is already sealed")
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        imports = {(p.parent/i).resolve() for p in files if p.suffix == ".vg"
                   for i in re.findall(r'^import "(.+)";', p.read_text("utf8"), re.M)}
        outside = sorted(p for p in imports if folder not in p.parents)
        inputs = json.loads((HERE/"manifest.json").read_text("utf8"))
        lock.write_text(json.dumps(dict(
            sealed=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), note=sys.argv[2],
            vg=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            files={p.relative_to(folder).as_posix(): digest(p) for p in files},
            outside={p.relative_to(ROOT).as_posix(): digest(p) for p in outside},
            build=[f"vg build tests/ports/gpt/{sys.argv[1]}/main.vg --target {t} --out build/stage27/bin/{t}/{sys.argv[1]}"
                   for t in ("vulkan", "native")],
            run=["main.exe --headless --device RTX smoke 10 build/stage27/smoke/input.txt build/stage27/smoke/init.f32",
                 "main.exe --headless --device RTX main 10 build/stage27/upstream/input.txt build/stage27/main/init.f32"],
            inputs={"build/stage27/upstream/input.txt": inputs["upstream"]["input.txt"],
                    **{"build/stage27/"+n: inputs["files"][n]["sha256"]
                       for n in ("main/init.f32", "smoke/init.f32", "smoke/input.txt")}},
        ), indent=1)+"\n", "utf8", newline="\n")
    for lock in sorted(HERE.glob("*/snapshot.json")):
        s = json.loads(lock.read_text("utf8"))
        changed = [n for base, names in ((lock.parent, s["files"]), (ROOT, s["outside"]))
                   for n, sha in names.items() if not (base/n).exists() or digest(base/n) != sha]
        extra = [p.name for p in lock.parent.rglob("*") if p.is_file() and p != lock
                 and p.relative_to(lock.parent).as_posix() not in s["files"]]
        print(lock.parent.name, "sealed", s["sealed"], "changed:", changed or "nothing", "added:", extra or "nothing")
        if changed or extra:
            sys.exit(1)


if __name__ == "__main__":
    main()
