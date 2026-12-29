"""The C declarations consumed by the launchers, user implementations and hosts."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from . import tools


class AbiTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.out = self.root / "generated"

    def put(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf8")
        return path

    def vg(self, *args, ok=True, **env):
        p = subprocess.run([tools.VG, *args], env=os.environ | env, timeout=60,
                           capture_output=True, encoding="utf8", errors="replace")
        self.assertEqual(p.returncode, 0 if ok else 1, p.stdout + p.stderr)
        return p

    def test_service_prototypes_and_registration(self):
        self.vg("emit", tools.HERE / "runtime/app/services.vg", "--abi", "--out", self.out)
        self.assertEqual({p.name for p in self.out.iterdir()}, {"vg_native.h", "vg_native.def"})
        header = (self.out / "vg_native.h").read_text()
        self.assertIn("int32_t vg_lib_previewPath(vg_context* ctx, const char* v_path);", header)
        self.assertIn("int32_t vg_lib_replaceFloats(vg_context* ctx, const char* v_path, "
                      "const float* v_values, int32_t n_values);", header)
        actual = re.findall(r"int32_t (vg_lib_\w+)\(", header)
        implemented = [s for p in tools.LIB.glob("*.cpp") for s in
                       re.findall(r"int32_t (vg_lib_\w+)\(", p.read_text(encoding="utf8"))]
        self.assertEqual(len(set(actual)), 30)
        self.assertCountEqual(actual, implemented)
        self.assertEqual((self.out / "vg_native.def").read_text().splitlines(), [f"VG_NATIVE({s})" for s in actual])

    def test_changed_service_declaration_rejects_real_implementation(self):
        with tools.library():  # A private copy without LLVM or the launchers.
            source = tools.VG.parent / "lib/input.vg"
            source.write_text(source.read_text().replace("keyDown(int code)", "keyDown(float code)"))
            self.vg("emit", source, "--abi", "--out", self.out)
        p = subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-fsyntax-only",
                            "-I", self.out, "-I", tools.HERE / "runtime", tools.LIB / "input.cpp"],
                           capture_output=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"vg_lib_keyDown", p.stderr)

    def test_imports_and_reachable_module(self):
        self.put("api.vg", f'import "{(tools.LIB / "input.vg").as_posix()}";\n'
                 "extern cpu float read(in Array<int,2> x, out Array<float> y);")
        src = self.put("caller.vg", 'import "api.vg"; extern cpu int keyDown(); cpu int run(){ return keyDown(); }')
        self.vg("emit", src, "--abi", "--out", self.out)
        header = (self.out / "vg_native.h").read_text()
        self.assertIn("vg_lib_keyDown(", header)
        self.assertIn("vg_ext_keyDown(", header)
        self.assertIn("vg_ext_read(vg_context* ctx, const int32_t* v_x, int32_t n0_x, int32_t n1_x, "
                      "float* v_y, int32_t n_y, float* result);", header)
        module = self.root / "module"
        self.vg("module", src, "--target", "native", "--export", "run", "--out", module)
        for file in ("vg_native.h", "vg_module.hpp"):
            text = (module / file).read_text()
            self.assertIn("vg_ext_keyDown", text)
            self.assertNotIn("vg_lib_keyDown", text)
            self.assertNotIn("vg_ext_read", text)

    def test_abi_validates_declarations_without_writing_on_failure(self):
        src = self.put("api.vg", "extern cpu int same(); extern cpu void same();")
        cmd = "emit", src, "--abi", "--out", self.out
        self.assertIn("Duplicate declaration", self.vg(*cmd, ok=False).stderr)
        for flags in (("--after", "typed"), ("--export", "same")):
            self.assertIn("--abi cannot", self.vg(*cmd, *flags, ok=False).stderr)
        self.assertFalse(self.out.exists())

    def test_checks_are_explicit_and_do_not_link(self):
        src = self.put("app.vg", "extern cpu int value(); cpu void main(){ print(value()); }")
        other = self.put("other.c", "int unrelated;")
        with tools.library():
            self.vg("check", src, CC="missing-cc", CXX="missing-cxx")
            self.vg("check", src, "--native", other, CXX="missing-cxx")
            self.vg("check", src, "--native", other, CC="missing-cc", ok=False)
        build = "build", src, "--out", self.out, "--native"
        self.assertIn("vg_ext_value", self.vg(*build, other, ok=False).stderr)
        impl = "int32_t vg_ext_value(vg_context* c, int32_t* r) { *r = 42; return 0; }"
        first, second = self.put("first.c", impl), self.put("second.cpp", 'extern "C" ' + impl)
        self.vg("check", src, "--native", first, "--native", second)
        self.assertIn("vg_ext_value", self.vg(*build, first, "--native", second, ok=False).stderr)
        self.assertFalse(self.out.exists())
        self.vg(*build, first)

    def test_omitted_include_still_checks_c_and_cpp_signatures(self):
        src = self.put("app.vg", "extern cpu void page(); cpu void main(){ page(); }")
        for name, body in [("bad.c", "int vg_ext_page(void* ctx) { return 0; }"),
                           ("bad.cpp", 'extern "C" int vg_ext_page(vg_context*, float) { return 0; }')]:
            with self.subTest(name=name):
                native = self.put(name, body)
                result = self.vg("check", src, "--plan", "--native", native, ok=False)
                self.assertIn("vg_ext_page", result.stderr)
                entry, = json.loads(result.stdout)["entries"]
                self.assertIsNone(entry["target"])
                self.assertNotIn("plan", entry)
                self.assertEqual(Path(entry["diagnostics"][0]["path"]), native)
                result = self.vg("build", src, "--native", native, "--out", self.out, ok=False)
                self.assertIn("vg_ext_page", result.stderr)
                self.assertFalse(self.out.exists())

    def test_unused_import_is_checked_but_needs_no_definition(self):
        self.put("unused.vg", "extern cpu void unused(int code);")
        src = self.put("app.vg", 'import "unused.vg"; cpu void main(){}')
        other = self.put("other.c", "int unrelated;")
        self.vg("build", src, "--native", other, "--out", self.out)
        other.write_text("int32_t vg_ext_unused(vg_context* c, float code) { return 0; }")
        for command in ("check", "build"):
            flags = ["--out", self.out] if command == "build" else []
            result = self.vg(command, src, "--native", other, *flags, ok=False)
            self.assertIn("vg_ext_unused", result.stderr)
