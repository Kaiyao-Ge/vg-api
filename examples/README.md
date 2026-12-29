# Examples

[中文](README.zh-CN.md) · [Complete projects](#complete-projects) · [Compute](#compute-examples) · [Graphics](#graphics-examples) · [Simulation](#simulation-examples) · [Tutorial](../docs/tutorial.md)

[Install VG](../docs/install.md) and run these commands in the unpacked `vg` folder or the root of a source build. The commands use PowerShell. On Linux and macOS, replace `.\vg` with `./vg`.

## Complete projects

| Project | What to try | Version and target |
|---|---|---|
| [Byte-level GPT-2](compute/gpt/README.md) | Train on a text file, resume from a checkpoint and generate text | `main` · CPU or Vulkan |
| [Tidal Ruins](graphics/tide/README.md) | Open a skylight and watch the light and reflections change | `main` · Vulkan |
| [Fluid simulation](simulation/fluid/README.md) | Stir the dye, record a session and replay it | v0.2.0 and `main` · CPU or Vulkan for simulation, Vulkan for drawing |

The [v0.2.0 download](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) includes the fluid example. [Build from source](../docs/install.md#compiling-from-source) for all three. Drawing requires Vulkan 1.3, including when running without a window.

**GPT-2.** Use the English performance guide as training data for one CPU update. The program prints the validation loss before and after the update and saves `build/gpt-demo.f32`. For longer runs, see the [comparison with PyTorch and llm.c](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.md).

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md build/gpt-demo.f32
```

**Tidal Ruins.** Press V to see the exposed voxel faces. The [compilation walkthrough](../docs/process.md#reusing-the-face-list-in-tidal-ruins) explains how VG can reuse that list across frames.

```powershell
.\vg run examples/graphics/tide/main.vg
```

**Fluid simulation.** The first command runs four steps on the CPU. The second opens a window. Drag with the left mouse button and press Esc to quit.

```powershell
.\vg run examples/simulation/fluid/main.vg --target native -- --size 24 --dye 48 --frames 4
.\vg run examples/simulation/fluid/viewer.vg
```

<a id="compute-computation"></a>
## Compute examples

Filter an array on the CPU. The program prints `87` and `259`. Omit `--target native` to try the Vulkan version.

```powershell
.\vg run examples/compute/filter.vg --target native
```

[How programs are compiled](../docs/process.md) follows the pressure solver and gradient descent step by step.

| Program | Contents | Output |
|---|---|---|
| [arrays.vg](compute/arrays.vg) | Double every element with `map` | 84 |
| [chain.vg](compute/chain.vg) | The CPU and the GPU take turns changing the same arrays | 129, 66 |
| [loops.vg](compute/loops.vg) | The compiler fuses two loops into one dispatch | 129 |
| [graph.vg](compute/graph.vg) | Four loops share inputs and intermediate results | 32 |
| [reduce.vg](compute/reduce.vg) | Sum, maximum and dot product of whole arrays | 12299, 3, 8202 |
| [scan.vg](compute/scan.vg) | Prefix sum | 1, 2080, 2145, 8515 |
| [filter.vg](compute/filter.vg) | Filter. The following loops process only the elements that remain | 87, 259 |
| [compact.vg](compute/compact.vg) | A filter written by hand with a prefix sum | 5, 7, 3, 7, 1, 9 |
| [pressure.vg](compute/pressure.vg) | Pressure iteration of a fluid. Each cell reads the old values of its neighbors | about 0.822 |
| [descent.vg](compute/descent.vg) | Fits a line with gradient descent. The parameters are not read back between steps | about 0.044 |
| [cuda-samples](compute/cuda-samples/main.vg) | Sum, histogram and matrix multiplication from NVIDIA CUDA Samples | 7, 3, 14, 32 |
| [micrograd](compute/micrograd/main.vg) | Automatic differentiation and a small neural network, trained on the CPU | see the program |
| [gpt](compute/gpt/README.md) | Train a small byte-level GPT-2 and generate text from a checkpoint | see its page |

<a id="graphics-drawing"></a>
## Graphics examples

The first command opens a courtyard scene. Press Esc to quit. The second renders 60 frames offscreen and saves the last one to `preview.png` in the current directory. The single-frame examples `sail`, `courtyard`, `split` and `floor` write a picture directly.

```powershell
.\vg run examples/graphics/live.vg
.\vg run examples/graphics/live.vg -- --headless --frames 60
```

| Program | Contents |
|---|---|
| [sail.vg](graphics/sail.vg) | Draw a sailboat with vertices defined in the source code |
| [courtyard.vg](graphics/courtyard.vg) | Reads a mesh from a file and draws the shadows and the picture. `main` is omitted |
| [live.vg](graphics/live.vg) | The same courtyard with a moving sun and camera |
| [split.vg](graphics/split.vg) | Changes the mesh colors and shows the day and night views side by side |
| [floor.vg](graphics/floor.vg) | Reads a photo as a texture and blurs the distant part with a compute loop |
| [lanterns.vg](graphics/lanterns.vg) | The GPU selects the visible lanterns with a filter and draws an instance for each of them |
| [views.vg](graphics/views.vg) | Two cameras, each with its own history and exposure |
| [soft-shadows.vg](graphics/soft-shadows.vg) | Soft shadows of a round light source (PCSS) |
| [reflections.vg](graphics/reflections.vg) | Screen-space reflections, accelerated by an image of the nearest surface with several mip levels |
| [gbuffer.vg](graphics/gbuffer.vg) | Images with several layers, cascaded shadows and volumetric fog |
| [room](graphics/room/main.vg) | Eight materials with normal maps, 576 objects, 96 lamps, multisampling |
| [deferred](graphics/deferred/main.vg) | Render a city at night with deferred shading, ambient occlusion and bloom |
| [sparks](graphics/sparks/main.vg) | Smoke blended in order, additive sparks, text |
| [tide](graphics/tide/README.md) | Edit a voxel ruin and watch sunlight, shadows and reflections change as you open a skylight |

| | | |
|:---:|:---:|:---:|
| ![sail](../assets/sail.png) sail | ![courtyard](../assets/courtyard.png) courtyard, live | ![lanterns](../assets/lanterns.png) lanterns |
| ![views](../assets/views.png) views | ![soft-shadows](../assets/soft-shadows.png) soft-shadows | ![reflections](../assets/reflections.png) reflections |
| ![gbuffer](../assets/fog.png) gbuffer | ![room](../assets/room.png) room | ![deferred](../assets/deferred.png) deferred |
| ![sparks](../assets/sparks.png) sparks | ![tide](../assets/tide.png) tide | |

[scene.vg](graphics/scene.vg) contains shapes and formulas that several graphics programs share. Those programs import it.

<a id="simulation-compute-and-drawing"></a>
## Simulation examples

| Program | Contents |
|---|---|
| [trail.vg](simulation/trail.vg) | Compute heat diffusion and draw the temperature field |
| [heat.vg](simulation/heat.vg) | Two-dimensional heat diffusion with two moving heat sources |
| [feedback.vg](simulation/feedback.vg) | The CPU reads one row of temperatures in each frame and adjusts the heat sources accordingly |
| [flow](simulation/flow/main.vg) | Waves on water carry a million points of light |
| [fluid](simulation/fluid/README.md) | A two-dimensional fluid that you can stir with the mouse. It supports obstacles, recording and checkpoints |
| [thermal](simulation/thermal/main.vg) | Heat spreads in a photo. The same computation runs from the command line (`main.vg`), a window (`viewer.vg`) or a C++ project (`main.cpp`) |

| | | |
|:---:|:---:|:---:|
| ![trail](../assets/trail.png) trail | ![heat](../assets/heat.png) heat | ![feedback](../assets/feedback.png) feedback |
| ![flow](../assets/flow.png) flow | ![fluid](../assets/fluid.png) fluid | ![thermal](../assets/thermal.png) thermal |

```powershell
.\vg run examples/simulation/thermal/viewer.vg -- assets/coffee.png
cmake -S examples/simulation/thermal -B build/thermal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/thermal
```

The first command opens the thermal viewer. The last two build the [C++ project](../docs/interop.md) from a VG source checkout. For the compute-only version, add `-DVG_TARGET=native` to the CMake configuration command.

## Sources and licenses

`cuda-samples`, `micrograd`, `gpt` and `fluid` are adapted from other open-source projects. The `LICENSE` in each of these folders is the license of the original project.
