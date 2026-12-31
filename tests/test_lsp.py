"""Exercise the installed server through real, byte-counted LSP messages."""
import json
from pathlib import Path
import queue
import subprocess
import tempfile
from threading import Thread
import time
import unittest

from .tools import VG


class Client:
    def __init__(self, root, **options):
        self.root, self.options = Path(root), options
        self.inbox, self.notifications = queue.Queue(), []
        self.number = 0

    def __enter__(self):
        self.process = subprocess.Popen([VG, "lsp"], cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()
        try:
            init = self.request("initialize", rootUri=self.root.as_uri(), capabilities={}, initializationOptions=self.options)
            self.capabilities = init["capabilities"]
            self.send("initialized")
            return self
        except BaseException:
            self.close()
            raise

    def read(self):
        stream = self.process.stdout
        try:
            while header := stream.readline():
                assert header.startswith(b"Content-Length: ") and header.endswith(b"\r\n"), header
                assert stream.readline() == b"\r\n"
                self.inbox.put(json.loads(stream.read(int(header.split()[1]))))
        except Exception as error:
            self.inbox.put(error)
        finally:
            self.inbox.put(EOFError("vg lsp exited"))

    def close(self):
        self.process.stdin.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(5)
        self.reader.join(5)
        self.process.stdout.close()

    def __exit__(self, error, *_):
        try:
            if not error:
                self.request("shutdown")
                self.send("exit")
                assert self.process.wait(10) == 0
        finally:
            self.close()

    def send(self, method, id=None, **params):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if id is not None:
            if method == "$/cancelRequest":
                params["id"] = id
            else:
                msg["id"] = id
        body = json.dumps(msg, ensure_ascii=self.number % 2 == 0).encode()
        self.process.stdin.write(b"Content-Length: %d\r\n\r\n%b" % (len(body), body))
        self.process.stdin.flush()

    def receive(self):
        message = self.inbox.get(timeout=30)
        if isinstance(message, Exception):
            raise message
        assert message["jsonrpc"] == "2.0"
        return message

    def request(self, method, **params):
        self.number += 1
        self.send(method, id=self.number, **params)
        while "method" in (message := self.receive()):
            self.notifications.append(message)
        assert message.get("id") == self.number and "result" in message, message
        return message["result"]

    def open(self, path, text=None, version=1):
        if text is None:
            text = path.read_text(encoding="utf8")
        self.send("textDocument/didOpen", textDocument=dict(uri=path.as_uri(), version=version, languageId="vg", text=text))

    def change(self, path, version, text, **extra):
        self.send("textDocument/didChange", textDocument=dict(uri=path.as_uri(), version=version),
                  contentChanges=[dict(text=text, **extra)])

    def diagnostics(self, path, version):
        while True:
            message = self.notifications.pop(0) if self.notifications else self.receive()
            if message.get("method") == "textDocument/publishDiagnostics":
                params = message["params"]
                if params["uri"] == path.as_uri() and params.get("version") == version:
                    return params["diagnostics"]


def point(line, column):
    return dict(line=line, character=column)


def cursor(path, line, column):
    return dict(textDocument=dict(uri=path.as_uri()), position=point(line, column))


class LspTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.main = self.root / "main.vg"

    def test_positions_versions_and_edits(self):
        path = self.root / "未保存 #%.vg"
        prefix = '\t/* 🤔中 */ print('
        offset = len(prefix.encode("utf-16-le")) // 2
        source = 'cpu int twice(int x) { return x*2; }\r\ncpu void main() {\r\n' + prefix + 'twice(1));\r\n}'
        with Client(self.root) as c:
            self.assertEqual(c.capabilities["positionEncoding"], "utf-16")
            c.open(path, source)
            at = cursor(path, 2, offset + 1)
            hover = c.request("textDocument/hover", **at)
            self.assertIn("twice", hover["contents"]["value"])
            self.assertEqual(hover["range"], dict(start=point(2, offset), end=point(2, offset + 5)))
            definition, = c.request("textDocument/definition", **at)
            self.assertEqual(definition["uri"], path.as_uri())
            self.assertEqual(definition["range"]["start"], point(0, 8))
            for include in (False, True):
                refs = c.request("textDocument/references", **at, context=dict(includeDeclaration=include))
                self.assertEqual(len(refs), 1 + int(include))
            items = c.request("textDocument/completion", **at)
            self.assertIn("twice", [item["label"] for item in items])
            c.change(path, 3, "other", range=dict(start=point(2, offset), end=point(2, offset + 8)))
            c.change(path, 2, source)
            error, = c.diagnostics(path, 3)
            self.assertEqual(error["range"], hover["range"])
            self.assertIn("other", error["message"])
            c.change(path, 4, source)
            self.assertEqual(c.diagnostics(path, 4), [])
            self.assertFalse(path.exists())

    def test_shared_contexts_and_incremental_work(self):
        shared = self.root / "shared.vg"
        shared.write_text("cpu int get() { return answer(); }")
        viewer = self.root / "viewer.vg"
        for i, path in enumerate((self.main, viewer)):
            path.write_text('import "shared.vg";\ncpu int answer() { return %d; }\ncpu void main(){ print(get()); }' % i)
        with Client(self.root) as c:
            c.open(shared)
            at = cursor(shared, 0, 24)
            definitions = c.request("textDocument/definition", **at)
            self.assertEqual({row["uri"] for row in definitions}, {path.as_uri() for path in (self.main, viewer)})
            hover = c.request("textDocument/hover", **at)
            for path in (self.main, viewer):
                self.assertIn(path.name, hover["contents"]["value"])
            c.change(shared, 2, "cpu int get() { return missing(); }")
            diagnostics = c.diagnostics(shared, 2)
            self.assertEqual({Path(d["data"]["entry"]).name for d in diagnostics}, {"main.vg", "viewer.vg"})
            c.change(shared, 3, "cpu int get() { return answer() + 1; }")
            self.assertEqual(c.diagnostics(shared, 3), [])
            entries = c.request("vg/stats")["entries"]
            self.assertEqual(len(entries), 2)
            for e in entries:
                self.assertEqual((e["files"], e["declarations"], e["functions"]), (1, 0, 1))
            c.send("workspace/didChangeConfiguration", settings={"vg": {"entry": "main.vg"}})
            single, = c.request("textDocument/definition", **at)
            self.assertEqual(single["uri"], self.main.as_uri())

    def test_disk_overlay_close_and_reopen(self):
        self.main.write_text('import "other.vg"; cpu void main(){ print(answer()); }')
        other = self.root / "other.vg"
        with Client(self.root, entry="main.vg") as c:
            c.open(self.main)
            self.assertIn("other.vg", c.diagnostics(self.main, 1)[0]["message"])
            other.write_text("cpu int answer(){ return 42; }")
            c.send("workspace/didChangeWatchedFiles", changes=[dict(uri=other.as_uri(), type=1)])
            self.assertEqual(c.diagnostics(self.main, 1), [])
            c.open(other, "cpu int answer(){ return missing; }")
            self.assertIn("missing", c.diagnostics(other, 1)[0]["message"])
            c.send("workspace/didChangeWatchedFiles", changes=[dict(uri=other.as_uri(), type=2)])
            at = cursor(other, 0, 26)
            self.assertIsNone(c.request("textDocument/hover", **at))
            c.send("textDocument/didClose", textDocument=at["textDocument"])
            self.assertEqual(c.diagnostics(other, None), [])
            c.open(other)
            self.assertEqual(c.diagnostics(other, 1), [])
            self.assertIn("42", other.read_text())

    def test_background_check_uses_the_selected_exports_and_target(self):
        from .tools import example
        plate = example("thermal/plate.vg")
        selected = ["measure", "advance"]
        graphics = selected + ["display"]
        entries = [dict(entry=plate.as_posix(), target=target, exports=exports)
                   for target, exports in [("native", selected), ("native", graphics), ("vulkan", graphics)]]
        with Client(self.root, entries=entries) as c:
            c.open(plate)
            c.send("textDocument/didSave", textDocument=dict(uri=plate.as_uri()))
            self.assertEqual(c.diagnostics(plate, 1), [])
            problem, = c.diagnostics(plate, 1)
            self.assertEqual(problem["data"]["target"], "native")
            self.assertEqual(problem["data"]["exports"], graphics)
            self.assertIn("graphics", problem["message"])
            self.assertEqual([e["checks"] for e in c.request("vg/stats")["entries"]], [1, 1, 1])
            c.send("workspace/didChangeConfiguration", settings={"vg": entries[0]})
            self.assertEqual(c.diagnostics(plate, 1), [])

    def test_steady_warnings_in_an_import_clear_after_edit(self):
        from .test_check import NEVER
        self.main.write_text('import "shared.vg"; cpu void main(){ step(); }')
        shared = self.root / "shared.vg"
        source = NEVER.replace("main()", "step()")
        shared.write_text(source)
        with Client(self.root, entry=self.main.name) as c:
            c.open(shared)
            c.send("textDocument/didSave", textDocument=dict(uri=shared.as_uri()))
            self.assertEqual(c.diagnostics(shared, 1), [])
            warnings = c.diagnostics(shared, 1)
            self.assertCountEqual([d["range"] for d in warnings],
                                  [dict(start=point(line, col), end=point(line, col + 1))
                                   for line, col in ((1, 11), (2, 11), (9, 19))])
            for d in warnings:
                self.assertEqual((d["severity"], d["code"]), (2, "W0101"))
                self.assertTrue(d["message"])
            c.change(shared, 2, source.replace("steady ", ""))
            c.send("textDocument/didSave", textDocument=dict(uri=shared.as_uri()))
            self.assertEqual(c.diagnostics(shared, 2), [])
            self.assertEqual(c.diagnostics(shared, 2), [])

    def test_burst_and_cancellation(self):
        with Client(self.root, entry="main.vg") as c:
            c.open(self.main, "cpu void main() {}")
            for v in range(2, 61):
                c.change(self.main, v, "cpu void main() { print(%d); }" % v)
            entry, = c.request("vg/stats")["entries"]
            self.assertLess(entry["updates"], 60)
            self.assertEqual(entry["checks"], 0)
            # Cancellation can race a completed request. Queue several requests before the one we cancel.
            at = cursor(self.main, 0, 10)
            for n in range(10):
                c.send("textDocument/completion", id=f"item{n}", **at)
            c.send("$/cancelRequest", id="item9")
            replies = {}
            while len(replies) < 10:
                response = c.receive()
                if "id" in response:
                    replies[response["id"]] = response
            self.assertEqual(replies["item9"]["error"]["code"], -32800)
            self.assertTrue(c.request("vg/stats")["entries"][0]["active"])

    def test_new_entry_and_unsaved_overlay(self):
        with Client(self.root) as c:
            c.open(self.main, "cpu int f() { return 42; }")
            self.assertTrue(c.request("vg/stats")["entries"][0]["standalone"])
            c.change(self.main, 2, "cpu void main() { print(42); }")
            self.assertFalse(c.request("vg/stats")["entries"][0]["standalone"])
            c.send("textDocument/didSave", textDocument=dict(uri=self.main.as_uri()))
            c.change(self.main, 3, "cpu void main() { print(missing); }")
            self.assertIn("missing", c.diagnostics(self.main, 3)[0]["message"])
            c.send("textDocument/didSave", textDocument=dict(uri=self.main.as_uri()))
            for _ in range(2):
                self.assertIn("missing", c.diagnostics(self.main, 3)[0]["message"])
            self.assertFalse(self.main.exists())

    def test_automatic_entry_recovery_after_lexical_error(self):
        shared = self.root / "shared.vg"
        good = "cpu void step(){ callback(); }"
        for name in ("a.vg", "b.vg"):
            (self.root / name).write_text('import "shared.vg"; cpu void main(){step();} cpu void callback(){}')
        with Client(self.root) as c:
            c.open(shared, "/*")
            self.assertTrue(c.diagnostics(shared, 1))
            c.change(shared, 2, good)
            entries = c.request("vg/stats")["entries"]
            self.assertEqual({Path(e["entry"]).name for e in entries}, {"a.vg", "b.vg"})
            self.assertFalse(c.diagnostics(shared, 2))
            c.send("textDocument/didSave", textDocument=dict(uri=shared.as_uri()))
            for _ in range(2):
                self.assertFalse(c.diagnostics(shared, 2))
            hits = c.request("textDocument/definition", **cursor(shared, 0, good.index("callback")))
            self.assertEqual(len(hits), 2)
        with Client(self.root) as c:
            c.open(self.main, "/*")
            self.assertTrue(c.diagnostics(self.main, 1))
            c.change(self.main, 2, "cpu void step(){}")
            active, = [e for e in c.request("vg/stats")["entries"] if e["active"]]
            self.assertTrue(active["standalone"])
            self.assertFalse(c.diagnostics(self.main, 2))

    def test_latest_saved_snapshot_matches_a_fresh_check(self):
        # The graphics error is detected only in the full check. Each save also checks the
        # contents of unsaved imports. A previous check must never reinstall a stale result.
        self.main.write_text('import "shared.vg"; cpu void main(){ draw(); }')
        shared = self.root / "shared.vg"
        sources = ["cpu void draw(){ Image<vec4> c(4,4); clear(c, vec4(1)); }",
                   "cpu void draw(){ print(42); }",
                   "cpu void draw(){ print(missing); }"]
        expected = []
        for source in sources:
            shared.write_text(source)
            run = subprocess.run([VG, "check", self.main, "--target", "native", "--json"], capture_output=True)
            expected.append(json.loads(run.stdout)["entries"][0]["diagnostics"])
        self.assertEqual(expected[0][0]["code"], "E0102")
        with Client(self.root, entry=self.main.name, target="native") as c:
            c.open(self.main)
            c.open(shared)
            version = 1
            for index in (0, 1, 2, 1):
                for choice in (1, 0, index):
                    version += 1
                    c.change(shared, version, sources[choice])
                    previous = c.request("vg/stats")["entries"][0]["checks"]
                    c.send("textDocument/didSave", textDocument=dict(uri=self.main.as_uri()))
                until = time.monotonic() + 10
                while c.request("vg/stats")["entries"][0]["checks"] == previous:
                    self.assertLess(time.monotonic(), until)
                    time.sleep(0.01)
                reports = [msg["params"] for msg in c.notifications if msg["params"]["uri"] == shared.as_uri()]
                versions = [r["version"] for r in reports]
                self.assertEqual(versions, sorted(versions))
                self.assertEqual(versions[-1], version)
                actual = reports[-1]["diagnostics"]
                self.assertEqual([(d["code"], d["message"]) for d in actual],
                                 [(d["code"], d["message"]) for d in expected[index]])
                c.notifications.clear()
