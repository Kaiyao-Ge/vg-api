# Measured results

[中文](results.zh-CN.md)

This [December report](https://github.com/Kaiyao-Ge/vg-api/commit/fe2186a05d52ae2bf67e0eb82f2d33f922af8fe5) compares the Vulkan backend as it ran then. The compiler and runtime have changed since these measurements. Use the [instructions](README.md) to measure your build.

December 26, 2026, Windows, Ryzen 5 9600X, RTX 5070, driver 616.92, NVRTC 13.0, validation layers off, GPU idle. The numbers for the AMD integrated GPU were measured on December 24, 2026 with an earlier version of the compiler.

## Comparison with hand-written CUDA

Each cell is the median in microseconds, with the minimum and the maximum in parentheses. The row for the temporary arrays gives the total time of 400 iterations. All other rows give the time per iteration. The versions run alternately for five rounds. The compute kernels warm up once per round. Each round updates 64 elements 10000 times and 4 million elements 500 times, and runs the two-dimensional four-neighbor stencil 1000 times, the one-dimensional four-neighbor stencil and the sums 200 times each, the matrix multiplications and the scan 100 times each, the histogram 2000 times and n-body 20 times. The fluid is measured over the default 120 steps, including the creation of the initial fields and the wait at the end.

| Computation | Hand-written CUDA | VG |
|---|---:|---:|
| Update of 64 elements | 6.00 (5.90–7.76) | 3.16 (3.13–3.24) |
| Update of 4 million elements | 20.81 (20.59–22.04) | 20.93 (20.93–21.46) |
| Two-dimensional four-neighbor stencil 2048² | 26.78 (26.74–26.90) | 27.62 (27.35–27.79) |
| Two-dimensional matrix multiplication 512² | 147.71 (145.71–149.52) | 140.19 (137.49–141.13) |
| One-dimensional four-neighbor stencil 2048² | 26.59 (26.46–26.64) | 46.31 (46.06–47.77) |
| One-dimensional matrix multiplication 512² | 147.11 (145.98–149.21) | 312.89 (311.37–314.58) |
| Sum of a parameter array 1,048,576 | 24.02 (21.98–37.91) | 64.97 (64.14–66.64) |
| Sum of a global array 1,048,576 | 22.79 (21.45–24.48) | 70.11 (65.84–73.53) |
| Scan 1,048,576 | 30.32 (29.69–32.48) | 39.10 (38.99–39.25) |
| Histogram 65,536, `scatterAdd` | 10.62 (10.60–20.90) | 6.94 (6.73–6.97) |
| n-body 8192 | 1352.26 (1345.92–1352.69) | 412.90 (410.95–416.80) |
| One step of the fluid | — | 229.53 (220.60–236.82) |
| Temporary arrays, 400 iterations | — | 6739 (6568–7095) |

- The update of 64 elements contains almost no computation. It mainly measures the fixed overhead of one dispatch. Python calls the hand-written CUDA code, and the overhead of Python is included. This row therefore cannot show which side dispatches faster.
- The sums read the result back to the CPU in each iteration. The GPU computation of VG takes about 17.5 µs. The remaining time, about 47 to 53 µs, is overhead such as submission, synchronization and reading back. This part alone exceeds the total time of the hand-written CUDA code.
- The one-dimensional forms compute the indices by hand. The compiler used for this run retained bounds checks there and eliminated them for the two-dimensional forms.
- The difference in n-body comes mainly from the compiler options. By default, division and square root are correctly rounded with NVRTC. In a separate measurement of three rounds on December 26, the hand-written CUDA code took 1370.4 µs with the default options and 582.0 µs with `-prec-div=false -prec-sqrt=false`. VG, measured at the same time, took 413.2 and 410.4 µs. The ratio changed from 0.30 to 0.71. In these measurements the same options had no measurable effect on the two-dimensional matrix multiplication. [Measuring alternately with VG](README.md#measuring-alternately-with-vg) explains how to repeat this measurement.
- The case with temporary arrays mainly measures how the CPU fills the arrays element by element.
- On this system GPU timestamps added about 5 µs per submission. The Vulkan compute runs left `VG_PROFILE` unset.

## Comparison with hand-written Vulkan

Four graphics programs and the [hand-written C++ Vulkan versions](hand/README.md) rendered offscreen at 1280×720. Timing included the copy to host memory and excluded writing the final image. Each round discarded the first quarter of frames and reported the median and P95 in milliseconds. The tables show the median of each statistic across rounds as “median / P95”. Ratios divide VG by the hand-written version. The RTX 5070 ran 5 alternating rounds of 300 frames each, the AMD integrated GPU 3 rounds of 60 frames each.

GPU time. The three programs in which VG waits for the GPU in each frame are compared with the hand-written version that waits in the same way (`--wait`). `sparks` is compared with the default mode:

| Program | RTX VG | RTX hand-written | Ratio | AMD VG | AMD hand-written | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `room` | 1.528 / 1.604 | 1.410 / 1.469 | 1.08 / 1.09 | 28.8 / 29.5 | 33.0 / 33.8 | 0.87 / 0.87 |
| `flow` | 1.752 / 1.873 | 1.774 / 1.930 | 0.99 / 0.97 | 38.5 / 38.9 | 37.9 / 38.1 | 1.01 / 1.02 |
| `deferred` | 1.357 / 1.364 | 1.240 / 1.244 | 1.09 / 1.10 | 31.2 / 31.4 | 31.2 / 31.3 | 1.00 / 1.00 |
| `sparks` | 1.373 / 1.459 | 1.349 / 1.373 | 1.02 / 1.06 | 19.4 / 19.5 | 19.4 / 19.5 | 1.00 / 1.00 |

Interval between two consecutive frames. The hand-written version uses the default mode, in which it records one frame ahead:

| Program | RTX VG | RTX hand-written | Ratio | AMD ratio | Lines VG / hand-written |
|---|---:|---:|---:|---:|---:|
| `room` | 1.604 / 1.760 | 1.414 / 1.476 | 1.13 / 1.19 | 0.89 / 0.89 | 284 / 398 |
| `flow` | 1.826 / 2.020 | 1.780 / 1.940 | 1.03 / 1.04 | 1.03 / 1.04 | 141 / 306 |
| `deferred` | 1.423 / 1.561 | 1.246 / 1.249 | 1.14 / 1.25 | 1.02 / 1.03 | 205 / 431 |
| `sparks` | 1.378 / 1.464 | 1.352 / 1.396 | 1.02 / 1.05 | 1.00 / 1.01 | 189 / 269 |

- The line counts include comments and empty lines. They do not include the shared parts: 44 lines in `scene.vg` of VG and 511 lines in `setup.hpp` of the hand-written versions.
- The frame intervals of `room` and `deferred` are 1.13 times and 1.14 times those of the hand-written versions. Before VG displays a picture, it waits until the GPU has finished and confirms that the bounds checks have passed. While it then records the next frame, the GPU is idle for about 0.07 to 0.08 milliseconds. When this wait was temporarily removed on December 24, the interval of `room` became 5% shorter and that of `deferred` about 1% shorter. `flow` did not become shorter: without the wait, its GPU time per frame became 4% to 9% longer, which offset the idle time that was saved.
- On the RTX 5070, the results vary between measurements taken at different times. In several measurements on December 24, the GPU ratio of `flow` was between 0.82 and 1.08, mainly because the hand-written version varied between 1.6 and 2.1 milliseconds. The ratio of `deferred` was between 1.03 and 1.10. The other two varied by less than 0.03.
- The `deferred` lamp loop repeated some work that was independent of the lamp. These measurements do not isolate its cost.
- A small number of pixels differ between the pictures of the two versions. Frames 1, 2, 10, 30, 60 and 120 were compared. The number of pixels per frame that differ by more than 1 level (of 256) on the RTX is at most 5522 in `room`, 1 in `flow`, 4750 in `deferred` and 97 in `sparks`, out of 921,600 in the whole picture. The number of pixels that differ by more than 8 levels is at most 115, 0, 320 and 7 in the same order, and 50, 0, 46 and 51 on the AMD. The differences in `room` and `deferred` come from the rounding of texture coordinates and depth.
