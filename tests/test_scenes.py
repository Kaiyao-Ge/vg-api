"""The example scenes look like the hand-written Vulkan programs and need no extra passes, copies or read-backs."""
import os
from pathlib import Path
from unittest.mock import patch
import zlib

import demo
from .gpu import RESOLVES, GpuTest

# Written by tests/bench/scenes.py from the pictures of the hand-written programs.
REFERENCES = Path(__file__).with_name("scenes")
FRAMES = 5, 30
SCENES = {"room": 2, "flow": 3, "deferred": 4, "sparks": 4}  # Passes per frame.
# The largest difference of a block in levels of 256. The hand-written programs differ between two GPUs by 2, 1, 7
# and 5, and on llvmpipe by 10, 1, 8 and 34. The mistakes this test is for give at least 7, 9, 16 and 10.
LIMITS = {"room": 4, "flow": 4, "deferred": 10, "sparks": 7}
SOFTWARE_LIMITS = LIMITS | {"room": 13, "sparks": 40}


def blocks(rgba):
    """The mean color of each 16 x 16 pixels in a picture of 1280 x 720."""
    out = bytearray(b"\xff" * (80*45*4))
    for i in range(80*45):
        block = b"".join(rgba[at:at+64] for at in range(4*(1280*16*(i//80) + 16*(i % 80)), len(rgba), 4*1280)[:16])
        for c in range(3):
            out[4*i+c] = round(sum(block[c::4]) / 256)
    return bytes(out)


def reference(path):
    """The pixels of a file by demo.save_png, whose rows start with a zero."""
    data = path.read_bytes()
    raw = zlib.decompressobj().decompress(data[data.index(b"IDAT")+4:])
    return b"".join(raw[321*y+1:][:320] for y in range(45))


class SceneTest(GpuTest):
    def scene(self, name):
        path, counts = demo.EXAMPLES / name / "main.vg", []
        limit = (SOFTWARE_LIMITS if "llvmpipe" in self.device else LIMITS)[name]
        for frames in FRAMES:
            image, _, stats = self.execute(path.read_text(encoding="utf8"), "auto", source_path=path, frames=frames,
                                           headless=True)
            expected = reference(REFERENCES / f"{name}-{frames}.png")
            off, at = max((abs(a - b), i//4) for i, (a, b) in enumerate(zip(blocks(image), expected, strict=True)))
            self.assertLessEqual(off, limit, f"{name}, frame {frames}, block {at % 80},{at//80}")
            counts.append(stats)
        first, last = counts
        more = {key: last[key] - first[key] for key in ("passes", "image_copies", "copies", "downloads", "host_reads")}
        n = FRAMES[1] - FRAMES[0]
        self.assertEqual(more, {"passes": n*SCENES[name], "image_copies": n, "copies": 0, "downloads": 0,
                                "host_reads": 0})

    @patch.dict(os.environ, RESOLVES)
    def test_room(self):
        self.scene("room")

    def test_flow(self):
        self.scene("flow")

    def test_deferred(self):
        self.scene("deferred")

    def test_sparks(self):
        self.scene("sparks")
