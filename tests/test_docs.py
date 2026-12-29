"""The links and programs of the documentation and the program versions in docs/process.md. A page has the same
headings, programs and measurements in both languages. Every public function and struct name of lib/ needs a heading in
docs/library.md."""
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
import build as site_build  # noqa: E402
import process  # noqa: E402

SITE_PAGES = [path for folder in ("docs", "examples", "tests") for path in sorted((tools.HERE / folder).rglob("*.md"))]
PAGES = [tools.HERE / "README.md", tools.HERE / "README.zh-CN.md", *SITE_PAGES]
CHINESE = [path for path in PAGES if path.name.endswith(".zh-CN.md")]
FENCED = re.compile(r"^```.*?^```$", re.S | re.M)


def english(path):
    return path.with_name(path.name.replace(".zh-CN", ""))


# The programs, each with the output in the text block directly after it, if any. A page has the same programs in both
# languages, so the Chinese ones count only without an English page.
PROGRAMS = {f"{path.relative_to(tools.HERE).as_posix().replace('/', '_')} {k}": (program[1], program[2])
            for path in PAGES
            if path not in CHINESE or not english(path).exists() for k, program in enumerate(
    re.finditer(r"^```cpp\n(.*?)^```$(?:\s*^```text\n(.*?)^```$)?", path.read_text(encoding="utf8"), re.S | re.M), 1)
    if "cpu void main()" in program[1] and "extern cpu" not in program[1]}


def anchors(path):
    """Returns the anchors that a link into this page can use: those of GitHub for headings, and the <a id> tags."""
    text = FENCED.sub("", path.read_text(encoding="utf8"))
    titles = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles} | \
        set(re.findall(r'<a id="([^"]+)"', text))


def common(path):
    """Returns what both languages of a page have in common: the levels of the headings, the code without comments and
    without the diagram, and the numbers with a decimal point."""
    text = path.read_text(encoding="utf8")
    code = [re.sub(r"\s*(//|#).*", "", block) for block in FENCED.findall(text) if "──" not in block]
    return re.findall(r"^#+ ", FENCED.sub("", text), re.M), code, sorted(re.findall(r"\d+\.\d+", text))


class DocsTest(unittest.TestCase):
    def test_site_pages(self):
        self.assertEqual(set(SITE_PAGES), set(site_build.documents()))
        # This link resolves inside the checkout but would fail in the uploaded artifact.
        self.assertFalse(site_build.site_file(site_build.SITE / "zh-CN/../../../README.zh-CN.md"))

    def test_site_subpages(self):
        pages = site_build.documents()
        for language, (folder, _, _) in site_build.LANGUAGES.items():
            with self.subTest(language=language):
                children = []
                for parent in site_build.SUBPAGES:
                    text = site_build.page_text(parent, language, pages)
                    children.extend(re.findall(r'@subpage (\w+) "', text))
                # Each project and benchmark guide belongs under one parent, even when linked several times.
                expected = [page.stem for source, page in pages.items() if page.parent == folder
                            and source.parent not in (tools.HERE / "docs", tools.EXAMPLES)]
                self.assertCountEqual(children, expected)

    def test_languages(self):
        for path in CHINESE:
            if english(path).exists():
                with self.subTest(page=path.relative_to(tools.HERE)):
                    self.assertEqual(common(path), common(english(path)))

    def test_links(self):
        for path in PAGES:
            text = FENCED.sub("", path.read_text(encoding="utf8"))
            for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'<img [^>]*src="([^"]+)"', text):
                file, _, anchor = link.partition("#")
                if file.startswith(site_build.REPOSITORY):
                    target = tools.HERE / file.removeprefix(site_build.REPOSITORY)
                elif "://" in link:
                    continue
                else:
                    target = path.parent / file if file else path
                with self.subTest(page=path.relative_to(tools.HERE), link=link):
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
        for language in site_build.LANGUAGES:
            pages = {}
            for program, entry, versions in process.examples(language):
                name = program.relative_to(tools.EXAMPLES).as_posix()
                pages[name] = []
                for label, *made in versions:
                    with self.subTest(example=name, version=label, language=language):
                        html = process.version(program, entry, *made, language)
                        pages[name].append(html)
                        steps = re.findall(r'<li tabindex="0" data-line="(\d+)"', html)
                        lines = re.findall(r'<span class="row[^"]*" data-line="(\d+)"', html)
                        self.assertTrue(steps)
                        self.assertLessEqual(set(steps), set(lines))
                        self.assertNotIn(tools.HERE.as_posix(), html)
            room = pages["graphics/room/main.vg"]
            self.assertEqual([html.count('class="pass"') for html in room], [2, 3])
            auto, off = (html.split("<details>") for html in pages["graphics/tide/faces.vg"])
            words = process.WORDS[language]
            self.assertIn(words["region"].format("commit"), auto[0])
            self.assertIn(words["filter"].format("commit"), auto[0])
            self.assertNotIn("reuse if unchanged", auto[0])
            self.assertIn("commit conditional region", auto[1])
            self.assertIn("commit conditional full", auto[1])
            self.assertIn(words["off"], off[0])
            self.assertNotIn("reuse if unchanged", off[1])

    def test_steps_only_link_visible_draws(self):
        program, entry, versions = next(item for item in process.examples() if item[0].parent.name == "room")
        _, source, shown, reuse = versions[0]
        draws = [row for hunk in shown for row in hunk if "instances(" in row[2]]
        html = process.version(program, entry, source, [[draws[1]]], reuse)
        self.assertEqual(re.findall(r'<li tabindex="0" data-line="(\d+)"', html), [str(draws[1][0])])
        anonymous = {"id": 0, "fast": None, "loops": [{"site": None}]}
        self.assertEqual(list(process.steps([anonymous], process.WORDS[""], set(), reuse)), [])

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
