"""Build a changed copy of a version: exercise.py CHANGE manual|library [--copy|--diff]

CHANGE is one of the two maintenance exercises, layers (a third layer) and untied (output weights of their own), or for the
library with the same results products (transposed weights) or optimized (also a faster attention). The copy is in
build/stage27/exercise. The change is a patch in maintenance/. --copy only copies, to write a patch. --diff writes the
patch from the changed copy.
Check an exercise with GPT_EXERCISE=layers verify.py vulkan/manual, and the faster layers with verify.py vulkan/optimized.
"""
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import HERE, ROOT  # noqa: E402

FILES = {
    "manual": [HERE/"manual"/n for n in ("gpt.vg", "files.vg", "main.vg", "check.vg")]+[HERE/"measure/train.vg"],
    "library": [ROOT/"examples/compute/gpt"/n for n in ("layers.vg", "gpt.vg", "data.vg", "main.vg")]
               + [HERE/"library/check.vg", HERE/"measure/library.vg"],
}


def copied(version):
    """The text of each file, with imports that fit the folder of the copy."""
    for path in FILES[version]:
        text = path.read_text("utf8")
        if path.name == "train.vg":
            text = 'import "files.vg";\n'+text
        text = re.sub(r'import "(?:\.\./)+(lib/.+)";', r'import "../../../../../\1";', text)
        text = re.sub(r'import "(?:\.\./)+examples/compute/gpt/(.+)";', r'import "\1";', text)
        yield path.name if path.name != "library.vg" else "train.vg", text


def main():
    exercise, version = sys.argv[1:3]
    folder = ROOT/"build/stage27/exercise"/exercise/version
    patch = HERE/"maintenance"/f"{version}-{exercise}.patch"
    if "--diff" in sys.argv:
        old = folder.with_name(version+"-before")
        old.mkdir(exist_ok=True)
        for name, text in copied(version):
            (old/name).write_text(text, "utf8", newline="\n")
        p = subprocess.run(["git", "diff", "--no-index", "--no-color", "-U1", old.name, folder.name],
                           cwd=folder.parent, capture_output=True, text=True, encoding="utf8")
        text = p.stdout.replace(old.name+"/", "").replace(f"b/{folder.name}/", "b/").replace(f"a/{folder.name}/", "a/")
        patch.parent.mkdir(exist_ok=True)
        patch.write_text(text, "utf8", newline="\n")
        print(text)
        return
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in copied(version):
        (folder/name).write_text(text, "utf8", newline="\n")
    if "--copy" in sys.argv:
        return
    subprocess.run(["git", "apply", f"--directory={folder.relative_to(ROOT).as_posix()}", str(patch)], cwd=ROOT, check=True)
    faster = exercise in ("products", "optimized")
    out = ROOT/"build/stage27/bin" if faster else folder.parent/"build/stage27/bin"
    result = exercise if faster else version
    for target in ("vulkan", "native"):
        for program, name in (("main", result), ("check", result+"-check"), ("train", result+"-time")):
            clock = ["--native", str(HERE.parent/"clock.cpp")] if program == "train" else []
            p = subprocess.run([str(ROOT/"build/vg/vg"), "build", str(folder/(program+".vg")), *clock,
                                "--target", target, "--out", str(out/target/name)], capture_output=True, text=True)
            if p.returncode:
                sys.exit(p.stderr)
    print("built", out)


if __name__ == "__main__":
    main()
