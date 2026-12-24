"""The example scenes render headless, without extra passes or image copies."""
import demo
from .gpu import GpuTest


class SceneTest(GpuTest):
    def scene(self, name, passes):
        path = demo.EXAMPLES / name / "main.vg"
        image, _, stats = self.execute(path.read_text(encoding="utf8"), "auto", source_path=path, frames=3,
                                       headless=True)
        self.assertGreater(len({bytes(image[i:i + 4]) for i in range(0, len(image), 404)}), 200)
        self.assertEqual(stats["passes"], 3*passes)
        return stats

    def test_room(self):
        self.scene("room", 2)

    def test_flow(self):
        self.assertEqual(self.scene("flow", 3)["copies"], 0)

    def test_deferred(self):
        self.assertEqual(self.scene("deferred", 4)["copies"], 0)

    def test_sparks(self):
        self.scene("sparks", 4)
