"""The links and programs of the documentation and the program versions in docs/process.md. Every public function and
struct name of lib/ needs a heading in docs/library.md."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from . import tools
from .cases import each
from .test_app import DEVICE

sys.path.insert(0, str(tools.HERE / "docs/site"))
import process  # noqa: E402

PAGES = [tools.HERE / "README.md", *(path for folder in ("docs", "examples", "tests")
                                     for path in sorted((tools.HERE / folder).rglob("*.md")))]
FENCED = re.compile(r"^```.*?^```$", re.S | re.M)
# The programs, each with the output in the text block directly after it, if any.
PROGRAMS = {f"{path.stem} {k}": (program[1], program[2]) for path in PAGES for k, program in enumerate(
    re.finditer(r"^```cpp\n(.*?)^```$(?:\s*^```text\n(.*?)^```$)?", path.read_text(encoding="utf8"), re.S | re.M), 1)
    if "cpu void main()" in program[1] and "extern cpu" not in program[1]}


def anchors(path):
    """Returns the anchors that a link into this page can use: those of GitHub for headings, and the <a id> tags."""
    text = FENCED.sub("", path.read_text(encoding="utf8"))
    titles = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles} | \
        set(re.findall(r'<a id="([^"]+)"', text))


class DocsTest(unittest.TestCase):
    def test_links(self):
        for path in PAGES:
            for link in re.findall(r"\]\(([^)\s]+)\)", FENCED.sub("", path.read_text(encoding="utf8"))):
                file, _, anchor = link.partition("#")
                if "://" in link:
                    continue
                with self.subTest(page=path.name, link=link):
                    target = path.parent / file if file else path
                    self.assertTrue(target.exists())
                    if anchor:
                        self.assertIn(anchor, anchors(target))

    def test_library_reference_is_complete(self):
        titles = re.findall(r"^### (.+)$", (tools.HERE / "docs/library.md").read_text(encoding="utf8"), re.M)
        documented = {name for title in titles for name in title.split(", ")}
        source = "".join(path.read_text(encoding="utf8") for path in tools.LIB.glob("*.vg"))
        declared = set(re.findall(r"^(?:extern )?[cg]pu [\w<>]+ (\w+)\(|^struct (\w+)", source, re.M))
        self.assertFalse({a or b for a, b in declared if not a.startswith("vg")} - documented)

    def test_versions_show_their_steps(self):
        if not DEVICE:
            self.skipTest("Set VG_TEST_VULKAN to a device")
        for name, program, _, versions in process.examples():
            for label, (source, shown) in versions:
                with self.subTest(example=name, version=label):
                    self.assertIn('<li tabindex="0"', process.version(program, source, shown))

    @each(PROGRAMS)
    def test_program(self, entry, source, prints):
        graphics = "present(" in source
        if graphics and not DEVICE:
            self.skipTest("Set VG_TEST_VULKAN to a device")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "demo.vg")
            file.write_text(source, encoding="utf8")
            options = ["--", "--device", DEVICE, "--headless", "--frames", "2"] if graphics else ["--target", "native"]
            run = subprocess.run([tools.VG, "run", file, "--out", Path(folder, "out"), *options], cwd=folder,
                                 capture_output=True, encoding="utf8", timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            if prints:
                self.assertEqual(run.stdout.splitlines()[:-1], prints.splitlines())
