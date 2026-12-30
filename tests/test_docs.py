"""Check both editions against each other, the compiler and the library. Run the documented programs and compare the
plans of the versions in docs/process.md."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote

from . import tools
from .cases import each
from .test_app import DEVICE

sys.path.insert(0, str(tools.HERE / "docs/site"))
import build as site_build  # noqa: E402
import process  # noqa: E402

DOCS = tools.HERE / "docs"


def site_pages():
    yield from DOCS.glob("*.md")
    for root in (tools.EXAMPLES, tools.HERE / "tests"):
        for folder, dirs, files in root.walk():
            dirs[:] = [d for d in dirs if d not in ("build", "dist", "node_modules")]
            yield from (folder / name for name in files if name.endswith(".md"))


SITE_PAGES = sorted(site_pages())
PAGES = [tools.HERE / "README.md", tools.HERE / "README.zh-CN.md", *SITE_PAGES]
ENGLISH = [path for path in PAGES if not path.name.endswith(".zh-CN.md")]
FENCED = re.compile(r"^```.*?^```$", re.S | re.M)
PROGRAM = re.compile(r"^```(?:cpp|vg)\n(.*?)^```$(?:\s*^```text\n(.*?)^```$)?", re.S | re.M)

# Run each program once. A text block directly after it gives the expected output.
PROGRAMS = {f"{path.relative_to(tools.HERE).as_posix().replace('/', '_')} {k}": (program[1], program[2])
            for path in ENGLISH for k, program in enumerate(PROGRAM.finditer(path.read_text(encoding="utf8")), 1)
            if re.search(r"\bcpu\s+void\s+main\s*\(\s*\)", program[1]) and "extern cpu" not in program[1]}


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


def types(result, parameters):
    """Ignore parameter names, retaining the order, direction and writable borrows."""
    return [result, *(re.sub(r"\w+$", "", arg.strip()).strip() for arg in parameters.split(",") if arg.strip())]


def matches(declared, documented):
    """The reference uses F for a lifted float operation and V for the vector overloads. VG infers auto types."""
    aliases = {"F": ("float",), "V": ("vec2", "vec3", "vec4")}
    for src, doc in zip(declared, documented):
        if src in ("auto", "auto&"):
            if src.endswith("&") != doc.endswith("&"):
                return False
        elif src not in aliases.get(doc, (doc,)):
            return False
    return len(declared) == len(documented)


class DocsTest(unittest.TestCase):
    def test_site_pages(self):
        pages = site_build.documents()
        self.assertCountEqual(pages, SITE_PAGES)
        self.assertCountEqual(pages.values(), set(pages.values()))
        self.assertEqual(pages[DOCS / "index.md"], "")
        for path, route in pages.items():
            if path in ENGLISH:
                self.assertEqual(pages[path.with_suffix(".zh-CN.md")], f"zh/{route}".rstrip("/"), path)

    def test_languages(self):
        for path in PAGES:
            other = path.with_suffix(".zh-CN.md") if path in ENGLISH else path.with_name(path.name.replace(".zh-CN", ""))
            with self.subTest(page=path.relative_to(tools.HERE)):
                self.assertTrue(other.is_file(), other)
                self.assertTrue(f"]({other.name})" in path.read_text(encoding="utf8"), f"Missing link to {other.name}")
                if path in ENGLISH:
                    self.assertEqual(common(path), common(other))

    def test_links(self):
        for path in PAGES:
            text = FENCED.sub("", path.read_text(encoding="utf8"))
            for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'<img [^>]*src="([^"]+)"', text):
                file, _, anchor = unquote(link).partition("#")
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

    def test_cli(self):
        driver = (tools.HERE / "compiler/vg.cpp").read_text(encoding="utf8")
        launcher = (tools.HERE / "runtime/app/launcher.cpp").read_text(encoding="utf8")
        commands = re.findall(r"^ +vg ([\w-]+)", driver, re.M)
        options = dict(re.findall(r'option\("(--[\w-]+)", "([^"]+)"\)', driver))
        self.assertCountEqual(re.findall(r"^ +(--[\w-]+)", driver, re.M), options)
        program = re.findall(r'arg == "(--[\w-]+)"', launcher)
        for language in site_build.LANGUAGES:
            with self.subTest(language=language):
                text = (DOCS / f"cli{language}.md").read_text(encoding="utf8")
                self.assertCountEqual(re.findall(r"^\| `vg ([\w-]+)", text, re.M), commands)
                rows = re.findall(r"^\| `(--[\w-]+)[^`]*` \| ([^|\n]+) \|", text, re.M)
                self.assertCountEqual([flag for flag, _ in rows], [*options, *program])
                for flag, column in rows:
                    if flag in options:
                        applies = re.findall(r"`(\w+)`", column)
                        if column in ("All commands", "全部"):
                            applies = [c for c in commands if not c.startswith("--")]
                        self.assertCountEqual(applies, options[flag].split(), flag)

    def test_diagnostics(self):
        codes = {code for folder in ("compiler", "runtime", "lib") for path in (tools.HERE / folder).rglob("*")
                 if path.suffix in (".cpp", ".hpp", ".h", ".c", ".mm")
                 for code in re.findall(r"\bE\d{4}\b", path.read_text(encoding="utf8"))}
        for language in site_build.LANGUAGES:
            with self.subTest(language=language):
                text = (DOCS / f"errors{language}.md").read_text(encoding="utf8")
                self.assertCountEqual(re.findall(r"^### (E\d{4}) ", text, re.M), codes)

    def test_library_reference_is_complete(self):
        source = "\n".join(path.read_text(encoding="utf8") for path in tools.LIB.glob("*.vg"))
        signature = r"(?:([\w<>]+) )?(\w+[+*/-]?)\(([^()`]*)\)"
        declared = re.findall(r"^(?:extern )?[cg]pu " + signature, source, re.M)
        for language in site_build.LANGUAGES:
            text = (DOCS / f"library{language}.md").read_text(encoding="utf8")
            headings = {name for title in re.findall(r"^### (.+)$", text, re.M) for name in title.split(", ")}
            self.assertLessEqual(set(re.findall(r"^struct (\w+)", source, re.M)), headings)
            shown = {}
            for result, name, args in re.findall("`" + signature + "`", text):
                shown.setdefault(name, []).append(types(result, args))
            for result, name, args in declared:
                if name.startswith("vg"):
                    continue
                with self.subTest(language=language, declaration=f"{result} {name}({args})"):
                    self.assertIn(name, headings)
                    expected = types(result, args)
                    self.assertTrue(any(matches(expected, doc) for doc in shown.get(name, [])), shown.get(name))

    def test_versions_show_their_steps(self):
        for language in site_build.LANGUAGES:
            pages = {}
            for program, entry, versions in process.examples(language):
                name = program.relative_to(tools.EXAMPLES).as_posix()
                self.assertEqual(len(versions), 2, name)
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
        graphics = re.search(r"\bpresent\s*\(", source)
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
