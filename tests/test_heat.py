"""Compare the actual example to a 2D integer reference with a cold exterior."""
import math

from . import tools
from .gpu import GpuTest


def temperatures(frames, feedback=None):
    def spot(x, y, r):
        d = r + x*x + y*y
        return (65536*r//d)*r//d

    w, h = 161, 121
    grid = [[spot(x-39,y-39,550) + spot(x-113,y-76,730) + spot(x-67,y-90,170)
             for x in range(w)] for y in range(h)]
    power = 750000
    for frame in range(frames):
        for step in range(6):
            wall = [0] * (w+2)
            p = [wall] + [[0] + row + [0] for row in grid] + [wall]
            grid = [[(4*p[y][x] + p[y][x-1] + p[y][x+1] + p[y-1][x] + p[y+1][x]) // 8
                     for x in range(1,w+1)] for y in range(1,h+1)]
            if step == 0:
                t = 0.024 * frame
                y, v = int(54.3 - 31*math.sin(1.5*t)), int(65.3 + 35*math.sin(t))
                other = 550000
                if feedback is not None:
                    radius = 80 - abs(frame % 96 - 48)
                    row = grid[(y+v)//2][80-radius:81+radius]
                    mean = sum(row) // len(row)
                    demand = min(1200000, max(120000, 760000 + 22*(30000-mean)))
                    power = (3*power + demand) // 4
                    other = power*3//4
                    feedback.append((len(row), mean, power))
                grid[y][int(80.3 - 51*math.cos(t))] = power
                grid[v][int(80.3 + 43*math.cos(1.5*t))] = other
    return [v for row in grid for v in row]


class HeatTest(GpuTest):
    def test_feedback(self):
        path = tools.example("feedback.vg")
        source = path.read_text(encoding="utf8")
        options = dict(source_path=path, frames=6)
        trace = []
        expected = temperatures(options["frames"], trace)
        self.assertGreater(len({power for _, _, power in trace}), 1)
        image, _, stats = self.execute(source, **options)
        points = sum(width for width, _, _ in trace)
        self.assertEqual((stats["downloads"], stats["download_bytes"]), (len(trace), 4*points))
        self.assertEqual(stats["upload_bytes"], 24 + 8*len(trace))  # The mesh takes 24 bytes.
        automatic, _, stats = self.execute(source, "auto", **options)
        self.assertTrue(image and image == automatic)
        self.assertEqual((stats["host_reads"], stats["download_bytes"]), (points, 0))
        self.assertEqual(stats["device_arrays"], 2 * stats["device_only_memory"])
        probe = source.replace("present(picture);", "print(mean); print(power); present(picture);")
        probe = probe.rsplit("}", 1)[0] + "for (int i=0; i<a.length(); ++i) print(a[i/161,i-i/161*161]); }"
        observed, values, _ = self.execute(probe, "mapped", **options)
        self.assertTrue(image == observed)
        self.assertEqual(values[:2*len(trace)], [x for _, m, p in trace for x in (m, p)])
        self.assertEqual(values[2*len(trace):], expected)

    def test_moving_sources(self):
        path = tools.example("heat.vg")
        source = path.read_text(encoding="utf-8")
        frames = 3

        options = dict(source_path=path, frames=frames)
        image, _, stats = self.execute(source, **options)
        self.assertEqual((stats["upload_bytes"], stats["download_bytes"], stats["host_reads"]),
                         (24 + 8*frames, 0, 0))

        # Only this run observes the field. It must not change the displayed result.
        probe = source.rsplit("}", 1)[0] + "for (int i=0; i<a.length(); ++i) print(a[i/161,i-i/161*161]); }"
        observed, values, _ = self.execute(probe, "mapped", **options)
        self.assertTrue(image and image == observed)
        expected = temperatures(frames)
        self.assertEqual(len(values), len(expected))
        for i, (a, b) in enumerate(zip(values, expected)):
            self.assertEqual(a, b, f"cell ({i%161}, {i//161})")
