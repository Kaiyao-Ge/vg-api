"""Exercise real picking, stroke history, fragment collisions, waves and replay."""
from pathlib import Path
import os
import struct
import tempfile
import unittest
from unittest.mock import patch

from . import tools
from .gpu import APPLICATIONS, GpuTest
from .test_app import build, run


TIDE = tools.example("tide") / "main.vg"


@unittest.skipUnless("vulkan" in APPLICATIONS, "requires Vulkan")
class TideTest(GpuTest):
    def test_box_entry_simultaneous_with_an_internal_crossing(self):
        values, _ = self.run_program("""
            import "edit.vg";
            cpu void main() {
                world[3,3,0] = 2;
                world[0,3,3] = 2;
                world[3,63,3] = 2;
                vec3 dir = normalize(vec3(1,-1,0));
                pointAt(vec3(-1,5,3.5),dir);
                print(pick[0]); print(pick[1]); print(pick[2]);
                commit(5,0,1);
                print(world[3,4,0]); print(historyState[1]);
                pointAt(vec3(5,3.5,-1),normalize(vec3(-1,0,1)));
                print(pick[0]); print(pick[1]); print(pick[2]);
                pointAt(vec3(3.5,65,5),normalize(vec3(0,-1,-1)));
                print(pick[0]); print(pick[1]); print(pick[2]);
                pointAt(vec3(0,4,3.5),dir);
                print(pick[0]); print(pick[1]); print(pick[2]);
            }
        """, source_path=TIDE)
        self.assertEqual(values, [24960,0,-1,0,0, 387,4,-1, 32643,3,-1, 24960,3,25088])

    def test_bounce_height_edges_keep_the_same_z(self):
        values, _ = self.run_program("""
            import "view.vg";
            Array<int> observed(8);
            gpu void spikes(Image<vec4>& prev) {
                parallel for (int y, int x : range(2048,64)) {
                    bool lit = x==32 && (y==17 || y==31*64+17 || y==16*64+17);
                    prev[y,x] = vec4(float(lit),0,0,0);
                }
            }
            gpu void measure(Image<vec4> field) {
                parallel for (int i : range(1)) {
                    observed[0] = int(round(100*field[17,32].x));
                    observed[1] = int(round(100*field[31*64+17,32].x));
                    observed[2] = int(round(100*field[15*64+17,32].x));
                    observed[3] = int(round(100*field[17*64+17,32].x));
                    observed[4] = int(round(100*field[16*64+16,32].x));
                    observed[5] = int(round(100*field[16*64+17,31].x));
                    observed[6] = int(round(100*field[16*64+17,32].x));
                    observed[7] = int(round(100*field[15*64+16,32].x));
                }
            }
            cpu void main() {
                Image<vec4> seeds(2048,64);
                Image<vec4> prev(2048,64);
                Image<vec4> next(2048,64);
                clear(seeds,vec4(0,0,0,1));
                spikes(&prev);
                diffuseLight(seeds,prev,&next);
                measure(next);
                for (int i=0; i<8; ++i) print(observed[i]);
            }
        """, source_path=TIDE)
        self.assertEqual(values, [15,15,15,15,15,15,0,0])

    def test_corner_pick_camera_cell_and_brush_undo(self):
        values, stats = self.run_program("""
            import "edit.vg";
            cpu void main() {
                world[3,3,3] = 2;
                pointAt(vec3(0.5),normalize(vec3(1)));
                print(pick[0]); print(pick[1]); print(pick[2]);
                commit(1,0,0);
                pointAt(vec3(3.5,3.5,4.5),vec3(0,0,-1));
                commit(1,0,0);
                pointAt(vec3(3.5),vec3(0,0,-1));
                commit(1,0,0);
                print(historyState[1]);
                pointAt(vec3(3.5,3.5,7),vec3(0,0,-1));
                commit(8,1,17);
                print(historyState[1]);
                print(journal[4].tick);
                for (int y=2; y<=4; ++y) for (int x=2; x<=4; ++x) print(world[4,y,x]);
                commit(-1,0,18);
                for (int y=2; y<=4; ++y) for (int x=2; x<=4; ++x) print(world[4,y,x]);
                print(historyState[1]);
            }
        """, source_path=TIDE)
        self.assertEqual(values, [24963, 0, 16642, 0, 1, 17] + [8]*9 + [0]*10)
        self.assertEqual(stats["control_download_bytes"], 0)

    def test_fall_from_roof_only_disturbs_water_after_impact(self):
        values, _ = self.run_program("""
            import "water.vg";
            cpu void main() {
                clear(waves,0);
                resetWater();
                buildWorld();
                pointAt(vec3(63.5,20,90.5),vec3(0,1,0));
                commit(0,1,701);
                releaseStones(701);
                updateShore();
                print(cursor[0]);
                print(world[90,52,63]);
                for (int i=1; i<=180; ++i) {
                    fall(701+i);
                    propagate();
                    if (i==120) print(int(1000000*velocity[362,254]));
                }
                for (int j=0; j<36; ++j) print(impactStep[j]);
                print(int(1000000*velocity[362,254]));
                commit(-1,0,881);
                updateShore();
                print(world[90,52,63]);
                print(int(1000000*velocity[362,254]));
            }
        """, source_path=TIDE)
        self.assertEqual(values[:3], [36, 0, 0])
        self.assertTrue(all(845 < t < 880 for t in values[3:39]))
        self.assertNotEqual(values[39], 0)
        self.assertNotEqual(values[40], 0)
        self.assertEqual(values[39], values[41])

    def test_real_views_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = build(root, TIDE, "vulkan")
            tape = root / "frames.f32"
            png = root / "shot.png"

            def capture(*args, hits=None):
                with patch.dict(os.environ, VG_PROFILE="1"):
                    result = run(exe, "vulkan", "--headless", "--preview", png, *args, timeout=60)
                log = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, log)
                self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
                self.assertIn("control_download_bytes=0", log)
                self.assertRegex(log, r"\bindirect_draws=[1-9]")
                if hits is not None:
                    for name in ("surfaceIds", "light"):
                        self.assertIn(f"vg_steady name={name} requests=2 hits={hits} misses={2-hits}", log)
                pixels = png.read_bytes()
                png.unlink()
                self.assertEqual(struct.unpack_from(">II", pixels, 16), (192, 108))
                return pixels

            art = capture("--shot", "2", "--size", "192x108", "--frames", "2", "--record", tape, hits=1)
            capture("--bench", "4", "--size", "192x108", "--frames", "2", hits=0)
            self.assertTrue(art == capture("--replay", tape))
            self.assertTrue(art != capture("--replay", tape, "--view", "1"))
            self.assertEqual(tape.stat().st_size, 2*22*4)
            # Shards move during these steps. They have no terrain face ID.
            ids = capture("--replay", tape, "--view", "8", "--frames", "1")
            later = capture("--shot", "2", "--size", "192x108", "--view", "8", "--frames", "82", "--from", "81")
            self.assertTrue(ids == later)
