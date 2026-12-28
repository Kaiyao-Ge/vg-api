"""Window size, time stamps and, with VG_TEST_WINDOW=1, a visible window that this test resizes."""
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from . import tools
from .differential import launched
from .test_app import APPLICATIONS, DEVICE, build, run

SIZE = launched(f"""
import "{(tools.LIB / "input.vg").as_posix()}";
cpu void main() {{ print(windowWidth()); print(windowHeight()); print(mouseX()); }}
""")
WINDOW = f"""
import "{(tools.LIB / "input.vg").as_posix()}";
struct Corner {{ vec2 p; }};
Mesh<Corner> screen = {{ {{vec2(-1,-1)}}, {{vec2(3,-1)}}, {{vec2(-1,3)}} }};
gpu vec4 place(Corner c) {{ return vec4(c.p, 0.5, 1); }}
gpu void paint(Image<vec4> last, Image<vec4>& color, Depth& z) {{
    parallel for (auto f : rasterize(screen, place, target(color, z)))
        f.emit(vec3(0.5, 0, 0) + 0.5*last[int(f.pixel.y),int(f.pixel.x)].rgb);
}}
cpu void main() {{
    int w = 0;
    int h = 0;
    Image<vec4> history(1,1);
    while (nextFrame()) {{
        if (windowWidth() != w || windowHeight() != h) {{
            w = windowWidth();
            h = windowHeight();
            print(w);
            print(h);
            Image<vec4> empty(h,w);
            history = empty;
        }}
        Image<vec4> color(h,w);
        Depth z(h,w);
        paint(history, &color, &z);
        history = color;
        present(color);
    }}
    if (nextFrame()) print(1);
}}
"""


def numbers(text):
    return [int(x) for x in text.splitlines() if re.fullmatch(r"-?\d+", x)]


class SizeTest(unittest.TestCase):
    def program(self, folder, target, text):
        source = Path(folder) / "app.vg"
        source.write_text(text, encoding="utf8")
        return build(Path(folder), source, target)

    def test_size_without_a_window(self):
        for target in APPLICATIONS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                exe = self.program(folder, target, SIZE)
                self.assertEqual(numbers(run(exe, target).stdout), [1440, 1080, -1])
                self.assertEqual(numbers(run(exe, target, "--size", "640x360").stdout), [640, 360, -1])
                for bad in ("640", "0x5", "5x5x", "-1x4"):
                    self.assertIn("Expected --size WIDTHxHEIGHT", run(exe, target, "--size", bad).stderr)

    @unittest.skipUnless("vulkan" in APPLICATIONS, "requires a GPU")
    def test_time_stamps(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "vulkan", WINDOW)
            options = "--headless", "--frames", "100"
            self.assertNotIn("gpu_us", run(exe, "vulkan", *options).stdout)
            with patch.dict(os.environ, VG_PROFILE="1"):
                text = run(exe, "vulkan", *options).stdout
            work, late, whole, last = (int(re.search(rf"\b{name}=(\d+)", text)[1])
                                       for name in ("gpu_us", "gpu_p95_us", "frame_us", "frame_p95_us"))
            self.assertTrue(0 < work <= late <= last and work <= whole <= last, text)

    @unittest.skipUnless(sys.platform == "darwin" and DEVICE and "VG_TEST_WINDOW" in os.environ, "opens a window")
    def test_appkit_window(self):
        source = WINDOW.replace("cpu void main() {", "extern cpu void events(int i); cpu void main() { int i=0;")
        source = source.replace("present(color);", """present(color);
            if (i>0) print(keyDown(16));
            if (i==2) print(mouseX());
            events(i); ++i;""")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            tools.emit(source, out)
            tools.emit(source, out, "--abi")
            subprocess.run(["clang++", "-fobjc-arc", "-dynamiclib", "-I", out, "-framework", "AppKit",
                            tools.HERE / "tests/hosts/instances/events.mm", "-x", "c", tools.HERE / "runtime/extern.c",
                            "-o", out / "native.dylib"], check=True)
            result = subprocess.run([tools.launcher("vulkan"), "--raw", out, "--device", DEVICE,
                                     "--size", "500x400", "--frames", "6"], cwd=out, text=True, timeout=20,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertNotRegex(result.stdout, "VUID-|SYNC-HAZARD|Validation Error")
            # AppKit can keep a background process (e.g. an SSH session) from claiming keyboard focus.
            focused = int(re.search(r"focused=([01])", result.stdout)[1])
            self.assertEqual(numbers(result.stdout), [500, 400, 600, 300, focused, 300, 600, 0, -1, 0])
            self.assertIn("frames=4, presented=4", result.stdout)

    @unittest.skipUnless(os.name == "nt" and DEVICE and "VG_TEST_WINDOW" in os.environ, "opens a window")
    def test_visible_window(self):
        user = ctypes.windll.user32
        with tempfile.TemporaryDirectory() as folder:
            exe = self.program(folder, "vulkan", WINDOW)
            app = subprocess.Popen([exe, "--device", DEVICE, "--size", "500x400"], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
            handle, owner = None, ctypes.c_ulong()
            for _ in range(100):
                while handle := user.FindWindowExW(None, handle, "VGWindow", None):
                    user.GetWindowThreadProcessId(handle, ctypes.byref(owner))
                    if owner.value == app.pid and user.IsWindowVisible(handle):
                        break
                if handle:
                    break
                time.sleep(.1)
            self.assertTrue(handle)
            time.sleep(.5)
            still = 0x0002 | 0x0004 | 0x0010  # Keep the position, the order and the focus.
            for size in ((900, 300), (300, 700)):
                user.SetWindowPos(handle, None, 0, 0, *size, still)
                time.sleep(.3)
            user.ShowWindow(handle, 7)  # Minimise, then show, both without focus.
            time.sleep(.3)
            user.ShowWindow(handle, 4)
            time.sleep(.3)
            user.PostMessageW(handle, 0x0010, 0, 0)  # WM_CLOSE
            text, _ = app.communicate(timeout=20)
            self.assertEqual(app.returncode, 0, text)
            self.assertNotRegex(text, "VUID-|SYNC-HAZARD|Validation Error")
            sizes = numbers(text)
            self.assertEqual(sizes[:2], [500, 400])
            self.assertEqual(len(sizes), 6, text)
            self.assertGreater(sizes[2], sizes[3])
            self.assertLess(sizes[4], sizes[5])
