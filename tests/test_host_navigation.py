"""Cross-language queries through the real server, without building a module or compiling a host."""
from pathlib import Path
import tempfile
import unittest

from .test_lsp import Client, cursor, point
from .tools import EXAMPLES, HERE


def at(path, needle, text=None):
    if text is None:
        text = path.read_text(encoding="utf8")
    prefix = text.removeprefix("\ufeff").split(needle, 1)
    assert len(prefix) == 2
    lines = prefix[0].split("\n")
    return cursor(path, len(lines)-1, len(lines[-1].encode("utf-16-le"))//2)


def locations(client, method, position, declarations=False):
    extra = dict(context=dict(includeDeclaration=declarations)) if method == "references" else {}
    return client.request("textDocument/" + method, **position, **extra)


def location(path, name, text=None, prefix=""):
    start = at(path, prefix+name, text)["position"]
    start["character"] += len(prefix.encode("utf-16-le"))//2
    return dict(uri=path.as_uri(), range=dict(start=start, end=point(start["line"], start["character"]+len(name))))


class HostNavigationTest(unittest.TestCase):
    def test_cpp_does_not_discover_programs(self):
        root = HERE / "tests/hosts/bridge"
        host, app = root / "main.cpp", root / "app.vg"
        options = dict(exports=["change"], native=[host.name], hosts=[host.name])
        with Client(root, **options) as c:
            self.assertNotIn(host.as_uri(), c.capabilities["experimental"]["vgSources"])
            c.open(host)
            self.assertEqual(locations(c, "definition", at(host, "change")), [])
            self.assertEqual(c.request("vg/stats")["entries"], [])
        with Client(root, entry=app.name, **options) as c:
            self.assertIn(host.as_uri(), c.capabilities["experimental"]["vgSources"])
            c.open(host)
            self.assertEqual(locations(c, "definition", at(host, "change")), [location(app, "change")])
            self.assertEqual(locations(c, "definition", at(host, "vg_ext_scale")), [location(app, "scale")])

    def test_thermal_cpp_first(self):
        root = EXAMPLES / "simulation/thermal"
        host, plate = root / "main.cpp", root / "plate.vg"
        options = dict(entry="plate.vg", target="native", exports=["measure", "advance"], hosts=["main.cpp"])
        draw = dict(options, target="vulkan", exports=[*options["exports"], "display"])
        with Client(root, entries=[options]) as c:
            self.assertIn(host.as_uri(), c.capabilities["experimental"]["vgSources"])
            c.open(host)
            for name in options["exports"]:
                self.assertEqual(locations(c, "definition", at(host, name)), [location(plate, name)])
            for token in ("display(field", "display(field, w", "values(field", "nextFrame"):
                self.assertEqual(locations(c, "definition", at(host, token)), [])
            c.send("workspace/didChangeConfiguration", settings={"vg": {"entries": [options, draw]}})
            self.assertEqual(locations(c, "definition", at(host, "display(field, w")), [location(plate, "display")])
            c.open(plate)
            self.assertEqual(locations(c, "references", at(plate, "measure")), [location(host, "measure")])
            self.assertFalse(any(n["params"].get("uri") == host.as_uri() for n in c.notifications))

    def test_real_bridge_both_directions(self):
        root = HERE / "tests/hosts/bridge"
        host, app = root / "main.cpp", root / "app.vg"
        entry = dict(entry=app.name, exports=["change"], native=[host.name], hosts=[host.name])
        with Client(root, entries=[entry]) as c:
            c.open(host)
            self.assertEqual(locations(c, "definition", at(host, "change")), [location(app, "change")])
            self.assertEqual(locations(c, "definition", at(host, "vg_ext_scale")), [location(app, "scale")])
            c.open(app)
            self.assertEqual(locations(c, "implementation", at(app, "scale(data")), [location(host, "vg_ext_scale")])
            refs = locations(c, "references", at(app, "change"))
            self.assertEqual(refs, locations(c, "references", at(host, "change")))
            self.assertEqual(len(refs), 2)
            self.assertEqual({r["range"]["start"]["line"] for r in refs},
                             {i for i, line in enumerate(host.read_text().splitlines()) if "m.change" in line})
            self.assertIn(location(host, "vg_ext_scale"), locations(c, "references", at(app, "scale"), True))

    def test_receiver_scope_and_unsaved_edits(self):
        root = EXAMPLES / "simulation/thermal"
        host, plate = root / "主机 #%.cpp", root / "plate.vg"
        entry = dict(entry=plate.name, exports=["measure"], hosts=[host.name])
        source = r'''void f(vg::Module& m) { m.measure(a, w, y); }
void g(Other& m) { m.measure(a,w,y); }
void run() {
    vg::run(options, [&](auto& sim) {
        other.measure(); owner.sim.measure(); ptr->sim.measure();
        { Other sim; sim.measure(); }
        for (auto& sim : things) { sim.measure(); }
        auto nested = [&](auto& sim) { sim.measure(); };
        auto capture = [sim=other] { sim.measure(); };
        auto raw = u8R"tag(" sim.measure(); ")tag";
        // sim.measure();
        /* sim.measure(); */ const char* text = "\"sim.measure()";
        /* 🦋 */ sim.measure(a, w, y);
    });
    sim.measure();
    other::run(options, [](auto& sim) { sim.measure(); });
}'''.replace("\n", "\r\n")
        with Client(root, entries=[entry]) as c:
            c.open(plate)
            c.open(host, source)
            expected = location(host, "measure", source)
            last = location(host, "measure", source, "🦋 */ sim.")
            self.assertCountEqual(locations(c, "references", at(plate, "measure")), [expected, last])
            before = c.request("vg/stats")["entries"][0]["updates"]
            start = last["range"]["start"]
            c.change(host, 3, "other", range=dict(start=point(start["line"], start["character"]-4),
                                                end=point(start["line"], start["character"]-1)))
            c.change(host, 2, source)
            self.assertEqual(locations(c, "references", at(plate, "measure")), [expected])
            c.change(host, 4, source)
            self.assertCountEqual(locations(c, "references", at(plate, "measure")), [expected, last])
            c.send("textDocument/didClose", textDocument=dict(uri=host.as_uri()))
            self.assertEqual(locations(c, "references", at(plate, "measure")), [])
            self.assertEqual(c.request("vg/stats")["entries"][0]["updates"], before)

    def test_receiver_body_boundaries(self):
        root = HERE / "tests/hosts/bridge"
        host, app = root / "main.cpp", root / "app.vg"
        with Client(root, entry=app.name, exports=["change"], hosts=[host.name]) as c:
            c.open(app)
            c.open(host, "")
            for version, nested in enumerate((
                "Other x; { Other m(x); m.change(); }",
                "for (auto& m : things) m.change();",
                "if (auto m = get()) m.change(); else m.change();",
                "auto fn = [](auto& m) mutable { m.change(); };",
                "auto fn = [](auto& m) noexcept { m.change(); };",
                "auto fn = [](auto& m) -> int { m.change(); return 0; };",
                "auto fn = [m{other}] { m.change(); };",
            ), 2):
                with self.subTest(nested=nested):
                    source = "void f(vg::Module& m) { " + nested + "\n /* outer */ m.change(a, 2); }"
                    c.change(host, version, source)
                    self.assertEqual(locations(c, "definition", at(host, "change", source)), [])
                    self.assertEqual(locations(c, "references", at(app, "change")),
                                     [location(host, "change", source, "/* outer */ m.")])
            source = """void f(vg::Module& m) noexcept { m.change(a, 2); }
void g() { vg::run(opt, [&](auto& m) mutable noexcept -> void { m.change(a, 3); }); }"""
            c.change(host, version+1, source)
            refs = locations(c, "references", at(app, "change"))
            self.assertEqual([r["range"]["start"]["line"] for r in refs], [0, 1])

    def test_only_real_c_definitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            app, cpp, raw = root / "app.vg", root / "impl.cpp", root / "impl.c"
            app.write_text("extern cpu void work();\ncpu void main() { work(); }")
            signature = 'int32_t vg_ext_work(vg_context* ctx)'
            define = signature + ' { return 0; }'
            decoys = f'''// extern "C" {define}
/* extern "C" {define} */
const char *s = R"tag(" extern "C" {define} ")tag";
#define EXAMPLE extern "C" {define}
#if FEATURE
extern "C" {define}
#endif
extern "C" {signature};
extern "C" int32_t vg_ext_work(int v) {{ return v; }}
void f() {{ if (vg_ext_work(ctx)) {{ }} }}
static {define}
{define}
'''
            entry = dict(entry=app.name, native=[cpp.name, raw.name])
            with Client(root, entries=[entry]) as c:
                c.open(app)
                c.open(cpp, decoys)
                pos = at(app, "work")
                self.assertEqual(locations(c, "implementation", pos), [])
                c.change(cpp, 2, 'extern "C" ' + define[:-1])
                self.assertEqual(locations(c, "implementation", pos), [])
                source = '\ufeff/* 🚩 */ extern "C" { ' + define + ' }'
                c.change(cpp, 3, source)
                self.assertEqual(locations(c, "implementation", pos), [location(cpp, "vg_ext_work", source)])
                raw.write_text(define.replace("vg_context", "struct vg_context"))
                c.send("workspace/didChangeWatchedFiles", changes=[dict(uri=raw.as_uri(), type=1)])
                self.assertEqual(locations(c, "implementation", pos), [])
                self.assertEqual(locations(c, "definition", at(raw, "vg_ext_work")), [])
                c.send("textDocument/didClose", textDocument=dict(uri=cpp.as_uri()))
                self.assertEqual(locations(c, "implementation", pos), [location(raw, "vg_ext_work")])
                c.open(raw, "static " + define)
                source = '#include "vg_native.h"\n' + define
                c.open(cpp, source)
                self.assertEqual(locations(c, "definition", at(cpp, "vg_ext_work", source)), [location(app, "work")])
                self.assertEqual(locations(c, "implementation", pos), [location(cpp, "vg_ext_work", source)])
