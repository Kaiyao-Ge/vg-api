# Examples

[中文](README.zh-CN.md)

The examples are in three groups. `compute/` only computes, and most of its programs run on both targets. `graphics/` mainly draws. `simulation/` uses both: it computes first and then draws the result. Read the [tutorial](../docs/tutorial.md) first. [How programs are compiled](../docs/process.md) explains four examples step by step: `pressure`, `lanterns`, `room` and `descent`.

Run the examples in the downloaded folder `vg` or in the root of the repository. You can add `--target native` to a compute program to run it on the CPU:

```powershell
.\vg run examples/compute/filter.vg --target native
.\vg run examples/graphics/live.vg
```

Programs that call `nextFrame()` display one frame after another, for example `live`. By default they open a window. Press Esc to exit. With `--headless` they only save the picture, without opening a window:

```powershell
.\vg run examples/graphics/live.vg -- --headless --frames 60
```

The last frame is written to `preview.png` in the current folder. `sail`, `courtyard`, `split` and `floor` draw only one frame. They write `preview.png` directly, without opening a window.

## compute: computation

| Program | Contents | Output |
|---|---|---|
| [arrays.vg](compute/arrays.vg) | The first program: the GPU multiplies an array by 2 | 84 |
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
| [gpt](compute/gpt/README.md) | Trains a small GPT-2 for bytes and continues a text with it | see its page |

## graphics: drawing

| Program | Contents |
|---|---|
| [sail.vg](graphics/sail.vg) | The smallest drawing: a sailboat with its vertices in the source code |
| [courtyard.vg](graphics/courtyard.vg) | Reads a mesh from a file and draws the shadows and the picture. `main` is omitted |
| [live.vg](graphics/live.vg) | The same courtyard with a moving sun and camera |
| [split.vg](graphics/split.vg) | Saves the daytime picture, then changes the mesh and draws the night scene |
| [floor.vg](graphics/floor.vg) | Reads a photo as a texture and blurs the distant part with a compute loop |
| [lanterns.vg](graphics/lanterns.vg) | The GPU selects the visible lanterns with a filter and draws an instance for each of them |
| [views.vg](graphics/views.vg) | Two cameras, each with its own history and exposure |
| [soft-shadows.vg](graphics/soft-shadows.vg) | Soft shadows of a round light source (PCSS) |
| [reflections.vg](graphics/reflections.vg) | Screen-space reflections, accelerated by an image of the nearest surface with several mip levels |
| [gbuffer.vg](graphics/gbuffer.vg) | Images with several layers, cascaded shadows and volumetric fog |
| [room](graphics/room/main.vg) | Eight materials with normal maps, 576 objects, 96 lamps, multisampling |
| [deferred](graphics/deferred/main.vg) | A city at night: deferred rendering, ambient occlusion, bloom |
| [sparks](graphics/sparks/main.vg) | Smoke blended in order, additive sparks, text |
| [tide](graphics/tide/README.md) | Edit a voxel ruin and watch sunlight, shadows and reflections change as you open a skylight |

| | | |
|:---:|:---:|:---:|
| ![sail](../assets/sail.png) sail | ![courtyard](../assets/courtyard.png) courtyard, live | ![lanterns](../assets/lanterns.png) lanterns |
| ![views](../assets/views.png) views | ![soft-shadows](../assets/soft-shadows.png) soft-shadows | ![reflections](../assets/reflections.png) reflections |
| ![gbuffer](../assets/fog.png) gbuffer | ![room](../assets/room.png) room | ![deferred](../assets/deferred.png) deferred |
| ![sparks](../assets/sparks.png) sparks | ![tide](../assets/tide.png) tide | |

[scene.vg](graphics/scene.vg) contains shapes and formulas that several graphics programs share. Those programs import it.

## simulation: compute and drawing

| Program | Contents |
|---|---|
| [trail.vg](simulation/trail.vg) | The shortest one: heat spreads and is then drawn as an image |
| [heat.vg](simulation/heat.vg) | Two-dimensional heat diffusion with two moving heat sources |
| [feedback.vg](simulation/feedback.vg) | The CPU reads one row of temperatures in each frame and adjusts the heat sources accordingly |
| [flow](simulation/flow/main.vg) | Waves on water carry a million points of light |
| [fluid](simulation/fluid/README.md) | A two-dimensional fluid that you can stir with the mouse. It supports obstacles, recording and checkpoints |
| [thermal](simulation/thermal/main.vg) | Heat spreads in a photo. The same computation has three entry points: the command line `main.vg`, the window `viewer.vg` and the C++ project `main.cpp` |

| | | |
|:---:|:---:|:---:|
| ![trail](../assets/trail.png) trail | ![heat](../assets/heat.png) heat | ![feedback](../assets/feedback.png) feedback |
| ![flow](../assets/flow.png) flow | ![fluid](../assets/fluid.png) fluid | ![thermal](../assets/thermal.png) thermal |

```powershell
.\vg run examples/simulation/fluid/viewer.vg
.\vg run examples/simulation/thermal/viewer.vg -- assets/coffee.png
cmake -S examples/simulation/thermal -B build/thermal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/thermal
```

The last two commands build a C++ project. They work only in a repository in which VG was compiled from source.

## Sources and licenses

`cuda-samples`, `micrograd`, `gpt` and `fluid` are adapted from other open-source projects. The `LICENSE` in each of these folders is the license of the original project.
