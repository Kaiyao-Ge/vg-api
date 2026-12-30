"""Regenerate the tutorial pictures with build/vg. Set VG_TEST_VULKAN to select a device."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parents[2]
VG = HERE / "build/vg" / ("vg.exe" if os.name == "nt" else "vg")


def main():
    options = ["--device", name] if (name := os.getenv("VG_TEST_VULKAN")) else []
    text = (HERE / "docs/tutorial.md").read_text(encoding="utf8")
    for section in text.split("\n## ")[1:]:
        if "present(" not in section:
            continue
        program = re.search(r"```cpp\n(.*?)\n```", section, re.S)
        frames = re.search(r"--headless --frames (\d+)", section)
        picture = re.search(r"\(\.\./assets/(tutorial-[-\w]+\.png)\)", section)
        if not (program and frames and picture):
            raise ValueError(f"Expected a program, frame count and picture in {section.splitlines()[0]}")
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "demo.vg").write_text(program[1] + "\n", encoding="utf8")
            subprocess.run([VG, "run", "demo.vg", "--out", "out", "--", "--headless", "--frames", frames[1],
                            *options], cwd=folder, check=True)
            shutil.copyfile(Path(folder, "preview.png"), HERE / "assets" / picture[1])


if __name__ == "__main__":
    main()
