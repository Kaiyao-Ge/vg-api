# Tidal Ruins

[简体中文](README.zh-CN.md)

![The broken sun wheel and its reflection in the flooded ruins](../../../assets/tide.png)

Open a skylight over the flooded ruins. The new shaft of sunlight reaches the altar as soon as you remove the cap. Ripples appear later, when the first fragments hit the pool.

## Play

Tidal Ruins was added after `v0.2.0`. [Build VG from the current source](../../../docs/install.md#compiling-from-source) with Vulkan support. Run the PowerShell commands in the repository root. On Unix, invoke `./vg` instead.

```powershell
.\vg run examples/graphics/tide/main.vg
```

| Input | Action |
| --- | --- |
| WASD, Q / E, Shift | Fly horizontally, descend / ascend, move faster |
| Arrow keys or hold F and move the mouse | Turn |
| V | Switch between the lit scene and exposed voxel faces |
| Left / right mouse button | Remove a block / place one against the selected face. Hold to repeat. |
| 1 through 9 | Select rock, ashlar, limestone, bronze, moss, amber, crystal, foliage or basalt |
| B, Z, R | Toggle the 3×3 brush, undo one stroke, reset the scene and camera |
| Space, N, P | Pause or resume. While paused, advance one simulation step with N or save both views with P. |

Try switching to voxels, looking up and cutting through the pale square inside the bronze border. Release F before clicking. Return to the lit view and follow the fragments down. The camera flies through walls. Picking ignores the water, so you can change submerged steps too. Undo restores the blocks and leaves existing waves in motion. P writes `tide-<frame>-0.png` and `tide-<frame>-1.png` without selection marks in the working directory.

## Render and replay

```powershell
.\vg run examples/graphics/tide/main.vg -- --headless --shot 0 --size 1920x1080 --preview tide.png
.\vg run examples/graphics/tide/main.vg -- --headless --shot 0 --view 1 --preview blocks.png
.\vg run examples/graphics/tide/main.vg -- --headless --demo --from 899 --frames 900 --preview after.png
```

`--size` sets the internal render resolution. Each dimension accepts 64 through 8192 pixels and the default is 1920×1080. The window scales the image to fit. Headless mode writes the last presented frame to `--preview`, defaulting to `preview.png`.

`--frames` counts from frame zero, including frames skipped by `--from`. The third command processes input and simulation for frames 0 through 898 and draws only frame 899. Live camera control requires starting at frame zero. By default a shot lasts one frame, a benchmark lasts 1,200 frames and the demo lasts 1,440 frames. The demo advances one simulation step of 1/60 s per frame after the first. It switches to voxels at frame 300, opens the skylight at 702 and returns to full shading at 780.

- `--shot 0…3` selects the main composition, arch foot, newly opened skylight or waterline. The skylight shot sends a removal command on its first frame.
- `--view` locks the view. Use 0 for full shading, 1 for voxels, 2 for gray geometry, 3 for no fog or 4 for flat water. Modes 5 through 8 show direct light on gray material, shadow visibility, inverted sun depth and face colors. Mode 8 encodes the low, middle and high bytes of the terrain face number plus one in RGB. For exact comparisons, read the `f32` image `tag` inside `surfaces` in [view.vg](view.vg). The preview contains only the displayed colors.
- `--bench 0…4` selects a stationary camera, camera tour, occasional removal and undo, repeated edits at separate sites, or repeated misses. Choose just one of `--bench`, `--demo`, `--shot` and `--replay`.

```powershell
.\vg run examples/graphics/tide/main.vg -- --record walk.bin
.\vg run examples/graphics/tide/main.vg -- --headless --replay walk.bin --preview walk.png
```

The recording stores camera poses, command rays, view choices and simulation step counts. Recording hides selection marks. Recording and replay support up to 1,000,000 frames per file. Replay reconstructs the scene from those inputs and defaults to the recorded resolution. It needs the same world generator and simulation code.

## How a frame works

1. [main.vg](main.vg) and [camera.vg](camera.vg) sample input, cast from the last presented camera and schedule up to eight simulation steps per interactive frame. [edit.vg](edit.vg) traverses the grid on the GPU and keeps 256 undoable strokes.
2. [world.vg](world.vg) builds a single 128×64×128 grid in Z, Y, X order. [faces.vg](faces.vg) filters six candidate faces per cell. [view.vg](view.vg) draws the same outward-facing quads in both views. Neighbor occupancy at each corner supplies ambient occlusion. Fixed mesh indices are checked once during initialization.
3. [lighting.vg](lighting.vg) computes stone, metal and crystal colors, roughness, normals, emission and face IDs. It reconstructs positions from depth. The compiler omits the separate face ID images in both views unless the program reads them. A fixed 3072×3072 orthographic shadow map covers the world. [bounce.vg](bounce.vg) spreads sunlight and emissive color through a coarse 64×32×64 grid. These caches refresh on the next lit draw after an edit. Thin walls can leak some indirect color.
4. [water.vg](water.vg) tracks 4096 fragments and sums impacts into a damped 512×512 wave field. [air.vg](air.vg) redraws above-water geometry at half width and height with reversed winding. Wave slopes and small procedural ripples distort that reflection on a flat plane. The water shader runs only above the pool. It mixes reflection with depth-dependent transmission and approximates caustics procedurally.
5. The fog pass samples sun depth 72 times per half-resolution ray and upsamples by distance. Reflected paths start at the water plane. [particles.vg](particles.vg) draws debris and sunlit dust. [post.vg](post.vg) adds six bloom levels, tone maps once and smooths high-contrast edges. Voxel mode skips the mirror, fog, dust and post-processing.

## Inspecting the face list

```powershell
.\vg check examples/graphics/tide/main.vg --plan --json
```

Look for `extract` in the Vulkan plan. The main loop requests the face list every frame. With reuse enabled, an unchanged world keeps the previous list and count. If a click misses, `commit` writes no cells and the GPU can issue zero work for `extract`. A successful edit changes visibility only in and around the edited cells. The first loop can therefore update a box of candidates (`conditional region`). The filter still scans and compacts the whole list after a write (`conditional full`) because removing one face can shift all later entries. Resetting the world requires a full rebuild.
