"""Cross-language navigation through the installed language server, without a build."""
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from .test_lsp import Client, cursor, point
from .tools import EXAMPLES, LIB, VG


def position(path, name, source=None):
    if source is None:
        source = path.read_text(encoding="utf-8-sig")
    lines = source.removeprefix("\ufeff").splitlines()
    row, line = next((i, line) for i, line in enumerate(lines) if name in line)
    return cursor(path, row, len(line[:line.index(name)].encode("utf-16-le")) // 2)


def ask(c, method, at, include=True):
    extra = dict(context=dict(includeDeclaration=include)) if method == "references" else {}
    return c.request("textDocument/" + method, **at, **extra)


def hover(c, at):
    return ask(c, "hover", at)["contents"]["value"]


class ImplementationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "main.vg"
        self.native = self.root / "本地 #%.cpp"
        self.declaration = 'extern cpu void work(int x);\n'
        self.caller = 'cpu void main(){ work(1); }'
        self.definition = 'extern "C" int32_t vg_ext_work(vg_context*, int32_t x) { return 0; }'

    def checkLocation(self, result, at, name):
        item, = result
        self.assertEqual(item["uri"], at["textDocument"]["uri"])
        start = at["position"]
        self.assertEqual(item["range"], dict(start=start, end=point(start["line"], start["character"] + len(name))))

    def test_thermal_both_directions(self):
        folder = EXAMPLES / "simulation/thermal"
        viewer, decl, body = folder / "viewer.vg", LIB / "image.vg", LIB / "image.cpp"
        call = position(viewer, "previewPath")
        vg, cpp = position(decl, "previewPath"), position(body, "vg_lib_previewPath")
        with Client(folder, entries=["viewer.vg", "main.vg"]) as c:
            self.assertTrue(c.capabilities["implementationProvider"])
            self.assertIn(body.as_uri(), c.capabilities["experimental"]["vgSources"])
            c.open(viewer)
            self.checkLocation(ask(c, "definition", call), vg, "previewPath")
            for at in (call, vg):
                self.checkLocation(ask(c, "implementation", at), cpp, "vg_lib_previewPath")
                text = hover(c, at)
                self.assertIn("vg_lib_previewPath(vg_context* ctx, const char* v_path);", text)
                self.assertIn(f"{body.as_posix()}:{cpp['position']['line'] + 1}", text)
            self.checkLocation(ask(c, "definition", cpp), vg, "previewPath")
            for at in (call, vg, cpp):
                refs = ask(c, "references", at)
                self.assertEqual({i["uri"] for i in refs}, {p.as_uri() for p in (viewer, decl, body)})
                self.assertEqual(len(refs), 3)
                self.checkLocation(ask(c, "references", at, False), call, "previewPath")

    def test_library_on_its_own_and_prelude_cost(self):
        for i in range(50):
            (self.root / f"{i}.vg").write_text("cpu void main(){}")
        math, image, cpp = LIB / "math.vg", LIB / "image.vg", LIB / "image.cpp"
        with Client(self.root) as c:
            c.open(cpp)
            at = position(cpp, "vg_lib_previewPath")
            target = position(image, "previewPath")
            self.checkLocation(ask(c, "definition", at), target, "previewPath")
            self.assertEqual(c.request("vg/stats")["entries"], [])
            c.open(image)
            self.checkLocation(ask(c, "implementation", target), at, "vg_lib_previewPath")
            call = position(image, "pngSize(path, shape)")
            self.checkLocation(ask(c, "implementation", call), position(cpp, "vg_lib_pngSize"), "vg_lib_pngSize")
            c.open(math)
            self.assertEqual(c.diagnostics(math, 1), [])
            math_at = position(math, "sin(")
            self.assertIn("extern gpu", hover(c, math_at))
            self.assertEqual(ask(c, "implementation", math_at), [])
            entries = c.request("vg/stats")["entries"]
            self.assertEqual(len(entries), 2)
            self.assertTrue(all(e["standalone"] and not e["checks"] for e in entries))

    def test_all_service_declarations(self):
        with Client(self.root, entry=(LIB.parent / "runtime/app/services.vg").as_uri()) as c:
            c.open(LIB / "image.vg")
            for file in LIB.glob("*.vg"):
                for row, line in enumerate(file.read_text(encoding="utf8").splitlines()):
                    match = re.match(r"extern cpu \w+ (\w+)\(", line)
                    if not match:
                        continue
                    at = cursor(file, row, match.start(1))
                    with self.subTest(name=match[1]):
                        impl, = ask(c, "implementation", at)
                        symbol = "vg_lib_" + match[1]
                        self.checkLocation([impl], position(file.with_suffix(".cpp"), symbol + "("), symbol)

    def test_user_shadow_and_incremental_positions(self):
        text = (f'import "{(LIB / "image.vg").as_posix()}";\n'
                'extern cpu void previewPath(string path);\ncpu void main(){previewPath("x");}')
        body = 'extern "C" int32_t vg_ext_previewPath(vg_context*, const char*) {return 0;}'
        with Client(self.root, entry="main.vg", native=[self.native.name]) as c:
            c.open(self.native, body)
            c.open(self.source, text)
            for v, prefix in enumerate(("", "\n\n", ""), 1):
                if v > 1:
                    c.change(self.source, v, prefix + text)
                at = cursor(self.source, 2 + prefix.count("\n"), 16)
                self.checkLocation(ask(c, "definition", at), position(self.source, "previewPath", prefix + text),
                                   "previewPath")
                self.checkLocation(ask(c, "implementation", at), position(self.native, "vg_ext_previewPath", body),
                                   "vg_ext_previewPath")
                self.assertIn("vg_ext_previewPath", hover(c, at))
                self.assertIn("vg_lib_previewPath", hover(c, position(LIB / "image.vg", "previewPath")))
            own = text.replace("extern cpu void previewPath(string path);", "cpu void previewPath(string path) {}")
            c.change(self.source, 4, own)
            self.assertEqual(ask(c, "implementation", at), [])
            self.assertNotIn("vg_ext_previewPath", hover(c, at))

    def test_overlay_versions_watchers_and_duplicates(self):
        duplicate = self.root / "other.cpp"
        self.source.write_text(self.declaration + self.caller, encoding="utf-8-sig")
        self.native.write_text(self.definition)
        call = cursor(self.source, 1, self.caller.index("work"))
        decl = position(self.source, "work")
        disk = position(self.native, "vg_ext_work")
        with Client(self.root, entry="main.vg", native=[self.native.as_uri(), duplicate.name]) as c:
            c.open(self.native)
            self.checkLocation(ask(c, "definition", disk), decl, "work")
            entry, = c.request("vg/stats")["entries"]
            self.assertFalse(entry["active"])
            self.assertEqual(entry["checks"], 0)
            c.open(self.source)
            self.checkLocation(ask(c, "implementation", call), disk, "vg_ext_work")
            before = c.request("vg/stats")
            overlay = '\ufeff// 😀\r\n/* ✨😀 */ ' + self.definition
            c.change(self.native, 3, overlay)
            c.change(self.native, 2, "")
            at = position(self.native, "vg_ext_work", overlay)
            self.checkLocation(ask(c, "implementation", decl), at, "vg_ext_work")
            self.checkLocation(ask(c, "definition", at), decl, "work")
            start = at["position"]
            c.change(self.native, 4, "ignored", range=dict(start=start, end=point(1, start["character"] + 11)))
            self.assertEqual(ask(c, "implementation", call), [])
            self.assertIn("unavailable", hover(c, call))
            c.send("textDocument/didClose", textDocument=at["textDocument"])
            self.checkLocation(ask(c, "implementation", call), disk, "vg_ext_work")
            duplicate.write_text(self.definition)
            c.send("workspace/didChangeWatchedFiles", changes=[dict(uri=duplicate.as_uri(), type=1)])
            self.assertEqual(ask(c, "implementation", call), [])
            self.assertIn("Ambiguous", hover(c, call))
            self.assertEqual(ask(c, "definition", disk), [])
            self.assertEqual(len(ask(c, "references", call)), 2)
            c.open(duplicate, "")
            self.checkLocation(ask(c, "implementation", call), disk, "vg_ext_work")
            after = c.request("vg/stats")
            self.assertEqual(before["revision"], after["revision"])
            self.assertEqual(before["entries"][0]["updates"], after["entries"][0]["updates"])

    def test_entry_overrides_and_reconfiguration(self):
        other = self.root / "other.cpp"
        other.write_text(self.definition)
        self.native.write_text(self.definition)
        at = cursor(self.source, 1, self.caller.index("work"))
        with Client(self.root, native=[other.name], entries=[dict(entry="main.vg", native=[self.native.name])]) as c:
            c.open(self.source, self.declaration + self.caller)
            self.checkLocation(ask(c, "implementation", at), position(self.native, "vg_ext_work"), "vg_ext_work")
            self.assertEqual(ask(c, "definition", position(other, "vg_ext_work")), [])
            c.send("workspace/didChangeConfiguration", settings=dict(entry="main.vg", native=[other.name]))
            self.checkLocation(ask(c, "implementation", at), position(other, "vg_ext_work"), "vg_ext_work")
            c.send("workspace/didChangeConfiguration", settings=dict(entry="main.vg"))
            self.assertEqual(ask(c, "implementation", at), [])
            self.assertIn("unavailable", hover(c, at))

    def test_installed_library_paths_independent_of_module_names(self):
        home = self.root / "VG #"
        lib = home / "lib"
        shutil.copytree(LIB, lib, ignore=shutil.ignore_patterns("*.cpp"))
        exe = home / VG.name
        shutil.copy2(VG, exe)
        image = lib / "image.vg"
        at = position(image, "previewPath")
        with patch("tests.test_lsp.VG", exe), Client(self.root) as c:
            c.open(image)
            self.assertEqual(ask(c, "implementation", at), [])
            self.assertIn("unavailable", hover(c, at))
            impl = lib / "different.cpp"
            c.open(impl, (LIB / "image.cpp").read_text(encoding="utf8"))
            definition, = ask(c, "implementation", at)
            self.assertEqual(definition["uri"], impl.as_uri())
