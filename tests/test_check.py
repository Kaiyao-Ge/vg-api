"""The compiler's read-only path, including directory entry discovery and the static plan."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from . import tools

THERMAL = tools.EXAMPLES / "simulation/thermal"
NEVER = """int counter = 0;
steady int a = 0;
steady int b = 0;
cpu int noisy(int k) { counter = counter + 1; return k * 2; }
cpu int quiet(int k) { return k * 3; }
cpu void main() {
    for (int t = 0; t < 3; ++t) {
        a = noisy(1);
        b = quiet(1) * 2;
        steady int c = quiet(2);
        print(a + b + c);
    }
}
"""


class CheckTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path

    def report(self, *args, ok=True, vg=tools.VG):
        p = subprocess.run([vg, "check", *args, "--json"], capture_output=True, encoding="utf8", timeout=30)
        self.assertEqual(p.returncode, 0 if ok else 1, p.stdout + p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["version"], 1)
        self.assertIs(data["ok"], ok)
        return data["entries"]

    def test_directory_and_module_entries(self):
        entries = self.report(THERMAL, THERMAL / "viewer.vg")
        self.assertEqual([Path(e["source"]).name for e in entries], ["main.vg", "viewer.vg"])
        for e in entries:
            self.assertIn((THERMAL / "simulation.vg").as_posix(), e["files"])
            self.assertNotIn("plan", e)
        module = THERMAL / "plate.vg", "--export", "measure", "advance"
        self.report(*module, "--target", "native")
        self.report(*module, "display", "--target", "vulkan")
        bad, = self.report(*module, "display", "--target", "native", ok=False)
        self.assertEqual(bad["diagnostics"][0]["code"], "E0102")

    def test_detect_programs_by_tokens(self):
        self.put("comments.vg", '/* cpu void main() {} */ cpu string dummy() { return "parallel for"; }')
        self.put("nested.vg", "gpu void f() { parallel for (int i : range(1)) {} }")
        self.put("build/temp.vg", "cpu void main() { unknown(); }")
        app = self.put("dir/x.vg", "cpu /* main */ void\n main () {}")
        loop = self.put("scene.vg", (tools.EXAMPLES / "graphics/sail.vg").read_bytes())
        entries = self.report(self.root)
        self.assertEqual([Path(e["source"]) for e in entries], [app, loop])
        broken = self.put("broken.vg", 'cpu void main() { print("unfinished); }')
        first, *_ = self.report(self.root, ok=False)
        self.assertEqual(Path(first["diagnostics"][0]["path"]), broken)

    def test_invalid_inputs(self):
        self.put("helpers.vg", "cpu int value() { return 1; }")
        self.assertIn("No VG entry", self.report(self.root, ok=False)[0]["diagnostics"][0]["message"])
        self.report(self.root, "--export", "value", ok=False)
        self.report(self.root / "absent.vg", ok=False)
        self.report(self.put("bad.vg", b"// \xff"), ok=False)
        for options in [[], [self.root, "--out", self.root], [self.root, "--target", "cpu"]]:
            p = subprocess.run([tools.VG, "check", *options], capture_output=True)
            self.assertEqual(p.returncode, 1)
            self.assertIn(b"Run vg alone for help", p.stderr)

    def test_steady_diagnostics_without_plan(self):
        source = self.put("never.vg", NEVER)
        entry, = self.report(source)
        warnings = entry["diagnostics"]
        self.assertNotIn("steady", entry)
        self.assertEqual([(d["line"], d["column"], d["endColumn"]) for d in warnings],
                         [(2, 12, 13), (3, 12, 13), (10, 20, 21)])
        for d, name in zip(warnings, "abc"):
            self.assertEqual((d["severity"], d["code"], Path(d["path"])), ("warning", "W0101", source))
            self.assertIn("steady " + name, d["message"])
        self.assertRegex(warnings[0]["message"], r"noisy .*line 8.*counter")
        self.assertRegex(warnings[1]["message"], r"direct.*never.vg:9:.*main")
        self.assertIn("initializer", warnings[2]["message"])
        plan, = self.report(source, "--plan")
        self.assertEqual(plan["diagnostics"], warnings)
        self.assertEqual([s["warning"] for s in plan["steady"]], [d["message"] for d in warnings])
        broken = self.put("error.vg", "cpu void main() { unknown(); }")
        good, bad = self.report(source, broken, ok=False)
        self.assertEqual(good["diagnostics"], warnings)
        self.assertEqual(bad["diagnostics"][0]["severity"], "error")

    def test_steady_builtin_and_expression(self):
        source = self.put("time.vg", """cpu void main() {
    steady int total = 1 + 2;
    steady float now = 0.0;
    now = seconds();
}
""")
        entry, = self.report(source)
        total, now = entry["diagnostics"]
        self.assertRegex(total["message"], r"total .*main\(\)")
        self.assertRegex(now["message"], r"now .*reusable function call.*time.vg:4:.*main")

    def test_steady_one_eligible_assignment_suppresses_warning(self):
        source = self.put("mixed.vg", """int counter = 0;
cpu int noisy(int k) { ++counter; return k; }
cpu int quiet(int k) { return k * 3; }
cpu void main() {
    steady int a = 0;
    a = noisy(1);
    a = quiet(1);
}
""")
        entry, = self.report(source, "--plan")
        self.assertEqual(entry["diagnostics"], [])
        item, = entry["steady"]
        self.assertNotIn("warning", item)
        self.assertCountEqual([c["reason"] for c in item["calls"]], ["global write", ""])

    def test_steady_warning_does_not_stop_compilation(self):
        source = self.put("never.vg", NEVER)
        module = self.put("api.vg", NEVER.replace("main()", "demo()"))
        for command in ("check", "build", "run", "emit", "module"):
            with self.subTest(command=command):
                args = [module, "--export", "demo"] if command == "module" else [source]
                if command != "check":
                    args += ["--out", self.root / command]
                p = subprocess.run([tools.VG, command, *args], cwd=self.root, capture_output=True,
                                   encoding="utf8", timeout=60)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertEqual(p.stderr.count("W0101"), 3, p.stderr)
                for pos in (":2:12", ":3:12", ":10:20"):
                    self.assertIn(args[0].name + pos, p.stderr)
                self.assertNotIn("W0101", p.stdout)
                if command == "check":
                    self.assertIn("OK", p.stdout)
                if command == "run":
                    self.assertEqual(p.stdout.splitlines().count("14"), 3)

    def test_real_import_location_and_sibling_bindings(self):
        line = '\t/* 𐐀 */ return value;'
        a = self.put("组/a.vg", f'cpu int get() {{\r\n{line}\r\n}}')
        self.put("组/b.vg", 'import "a.vg";')
        app = self.put("app.vg", 'import "组/a.vg"; import "组/b.vg"; cpu void main() { print(get()); }')
        other = self.put("other.vg", 'import "组/a.vg"; int value = 3; cpu void main() { print(get()); }')
        bad, good = self.report(app, other, app, ok=False)
        self.assertEqual(good["diagnostics"], [])
        self.assertEqual(bad["files"].count(a.as_posix()), 1)
        d, = bad["diagnostics"]
        self.assertEqual((d["path"], d["function"], d["code"]), (a.as_posix(), "get", "E0101"))
        start = line.index("value") + 1
        self.assertEqual((d["line"], d["column"], d["endColumn"]), (2, start, start + len("value")))
        built = subprocess.run([tools.VG, "build", app, "--out", self.root / "out"], capture_output=True, encoding="utf8")
        checked = subprocess.run([tools.VG, "check", app], capture_output=True, encoding="utf8")
        self.assertIn(d["message"], built.stderr)
        self.assertEqual(checked.stderr.split("\n", 1)[1], built.stderr)

    def test_dependencies_on_failed_imports(self):
        source = self.put("a.vg", 'import "b.vg"; cpu void main() {}')
        b = self.put("b.vg", '\nimport "missing.vg";')
        bad, = self.report(source, ok=False)
        d, = bad["diagnostics"]
        self.assertIn((self.root / "missing.vg").as_posix(), bad["files"])
        self.assertEqual((d["path"], d["line"], d["column"], d["endColumn"]), (b.as_posix(), 2, 1, 7))
        self.put("b.vg", 'import "a.vg";')
        self.assertIn("Cyclic import", self.report(source, ok=False)[0]["diagnostics"][0]["message"])

    def test_no_llvm_or_launcher(self):
        vg = self.root / tools.VG.name
        shutil.copy2(tools.VG, vg)
        shutil.copytree(tools.LIB, self.root / "lib")
        app = self.put("app.vg", "extern cpu int answer(); cpu void main() { print(answer()); }")
        before = sorted(self.root.rglob("*"))
        host, gpu = self.report(app, THERMAL / "viewer.vg", "--plan", vg=vg)
        self.assertEqual((host["target"], host["plan"]), ("native", []))
        self.assertTrue(gpu["plan"])
        self.assertEqual(sorted(self.root.rglob("*")), before)

    def test_schedule_plan(self):
        from .test_schedule import NEIGHBORS, PITCH
        path = self.put("neighbors.vg", NEIGHBORS)
        native, reduction = self.report(path, self.put("pitch.vg", PITCH), "--target", "native", "--plan")
        batch = native["plan"][0]
        schedule = batch["schedule"]
        self.assertEqual(schedule["strategy"], "interior")
        self.assertTrue(schedule["swapped"])
        self.assertTrue(schedule["guards"])
        self.assertEqual(reduction["plan"][0]["schedule"]["strategy"], "reduction4")
        shown = subprocess.check_output([tools.VG, "build", path, "--out", self.root / "out",
                                         "--target", "native", "--dump-plan"], encoding="utf8")
        self.assertIn(f"schedule interior candidate, axes swapped, guards={len(schedule['guards'])}", shown)

        vulkan, = self.report(path, "--target", "vulkan", "--plan")
        batch = vulkan["plan"][0]
        self.assertIsNone(batch["schedule"])
        self.assertEqual(vulkan["plan"][batch["fast"]]["schedule"], {"strategy": "shader", "swapped": True})

    def test_versions_and_checks(self):
        from .test_versions import SCATTER
        shift = """Array<int> values(4);
gpu void shift(int n) {
    parallel for (int i:range(N)) values[i]=i==0 ? 10 : values[i-1]+3;
}
cpu void main() { shift(4); print(values[0]); }"""
        for n, policy in [("4", "overwrite"), ("2", "preserve"), ("n", "conditional")]:
            path = self.put("shift.vg", shift.replace("N", n))
            result, = self.report(path, "--plan")
            batch = result["plan"][0]
            self.assertEqual(batch["versions"], [{"input": "values", "output": "vgNext_values", "policy": policy}])
            self.assertEqual(batch["loops"][0]["site"]["path"], path.as_posix())
            self.assertIn("write", {a["access"] for a in batch["arrays"]})
        self.assertTrue(result["plan"][batch["fast"]]["tests"])
        native, = self.report(path, "--target", "native", "--plan")
        schedule = native["plan"][0]["schedule"]
        self.assertEqual(schedule["strategy"], "original")
        self.assertIn("2D", schedule["reason"])
        shown = subprocess.check_output([tools.VG, "build", path, "--out", self.root / "out",
                                         "--target", "native", "--dump-plan"], encoding="utf8")
        self.assertIn("schedule original, " + schedule["reason"], shown)
        result, = self.report(self.put("scatter.vg", SCATTER), "--plan")
        self.assertTrue(any(c["kind"] == "writers" and c["array"] == "b" for c in result["plan"][0]["checks"]))
