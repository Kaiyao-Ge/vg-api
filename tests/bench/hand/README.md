# Hand-written Vulkan versions

[中文](README.zh-CN.md)

This folder contains four graphics programs written by hand with C++, GLSL and the Vulkan API. They are used to measure the performance of VG. They draw the same content as `room`, `flow`, `deferred` and `sparks` in the [examples](../../../examples/README.md).

For a measurement, the two versions run alternately on the same computer. The VG time divided by the hand-written time is the ratio in [Performance and storage](../../../docs/performance.md#graphics-programs). The hand-written versions were written for this project.

## The four programs

| Picture | Contents | Source code |
|:---:|---|---|
| <img src="../../../assets/room.png" width="200"> | `room`: a hall with 576 rotating objects, 8 materials, one shadow map and 96 lamps | [VG](../../../examples/graphics/room/main.vg), [hand-written](room.cpp) |
| <img src="../../../assets/flow.png" width="200"> | `flow`: waves on water carry a million points of light | [VG](../../../examples/simulation/flow/main.vg), [hand-written](flow.cpp) |
| <img src="../../../assets/deferred.png" width="200"> | `deferred`: a city at night with 576 lamps, ambient occlusion and bloom | [VG](../../../examples/graphics/deferred/main.vg), [hand-written](deferred.cpp) |
| <img src="../../../assets/sparks.png" width="200"> | `sparks`: five fire bowls with smoke, sparks and text | [VG](../../../examples/graphics/sparks/main.vg), [hand-written](sparks.cpp) |

The shaders are in the same folder. Their file names start with the name of the program. The code that the four programs share is in [setup.hpp](setup.hpp), for example creating the device, allocating memory, creating pipelines and timing.

## Building and running

Build from the repository root with CMake 3.25 or later, Ninja, a C++20 compiler, libpng, GLM and the Vulkan SDK including `glslc`. Use a Vulkan 1.3 device with GPU timestamps.

```sh
cmake -S tests/bench/hand -B build/hand -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/hand
build/hand/room --passes
```

By default `room` draws 300 frames offscreen, prints the times and saves the last frame as `room.png` in the current folder. This sample from a single RTX 5070 run uses `--passes`, which adds timestamps for individual steps.

```text
gpu        1.410 ms, p95 1.623
frame      1.414 ms, p95 1.627
shadow     0.089 ms, p95 0.090
shade      1.189 ms, p95 1.402
copy       0.132 ms, p95 0.132
```

After discarding the first quarter of the frames, the program sorts the remaining samples for each metric. For n samples, it reports the values at zero-based indices `floor((n-1)*p/100)` for p = 50 and 95.

- `gpu` spans the GPU work for one frame, including the copy to host memory. Saving the file happens outside the timed interval.
- `frame` is the interval between the completion of two consecutive frames. It includes the time in which the GPU is idle.
- The other lines are the steps within one frame. They are printed only with `--passes`. `room` first draws the shadow map and then the picture. At the end, `copy` copies the picture to memory that the CPU can read. VG also does this in each frame when it does not open a window.

| Option | Effect |
|---|---|
| `--device NAME` | Selects the GPU, `RTX` by default |
| `--frames N` | Number of frames to draw, 300 by default |
| `--passes` | Prints the time of each step |
| `--wait` | Prepares the next frame only after the GPU has finished the current one. By default, one frame is prepared ahead |
| `--out FILE` | Where to save the last frame. With the extension `.rgba`, only the pixels are saved, 4 bytes per pixel |
| `--validate` | Turns on the Vulkan validation layers. Any warning makes the program end with a failure |

[scenes.py](../scenes.py) runs the two versions alternately, computes the ratios and compares the pictures. [Performance comparison](../README.md#four-graphics-programs) explains how to use it.

## How the versions are compared

The two versions have the same models, lights, drawing order, image formats and resolution (1280×720). The picture changes over time. The first frame corresponds to 0 seconds, and each later frame advances by 1/60 second. A small number of pixels differ. [Measured results](../results.md#comparison-with-hand-written-vulkan) gives the numbers.

In the December 2026 tests, `room`, `flow` and `deferred` waited for the GPU each frame to check indices before presenting the image. The hand-written versions omit the checks. They allow two frames in flight by default and one with `--wait`. The report used the following comparisons.

- `gpu`: the first three programs are compared with the hand-written versions with `--wait`. Both versions then wait until the GPU has finished a frame before they prepare the next one. `sparks` checks indices only at startup and does not wait while drawing each frame, so both versions use the default mode. In the measurement of December 26, 2026, the `gpu` medians of the first three hand-written programs were the same in both modes.
- `frame`: the hand-written versions use the default mode. The additional time that VG takes because of the wait counts toward the difference.

The two versions also differ in the following ways:

- When a compute loop processes an image, VG uses groups of 16×8 pixels. The hand-written versions use groups of 16×16 or 8×8. Changing them to 16×8 gave the same time.
- VG stores all data of a vertex together. The hand-written `room` stores the positions separately and reads only the positions when it draws the shadow map.
- At the end, `deferred` draws the finished picture and then the lamp markers. VG uses two render passes for this, and the hand-written version uses one.
- `sparks` in VG stores for each particle the fire bowl that it belongs to. The hand-written version computes it from the index.
- After drawing, VG keeps the depth images of `flow` and `sparks`. The hand-written versions discard them.
