# Performance comparison

[中文](README.zh-CN.md)

The [measured results](results.md) include the hardware, timings and image differences from December 2026. To compare a current build, run the commands below in the repository root. Use the same GPU for both implementations.

- The graphics programs are compared with [hand-written Vulkan versions](hand/README.md).
- The compute programs are compared with [hand-written CUDA versions](hand.cu).

The fluid and temporary array cases measure VG alone. The optional reductions and scans also have no CUDA counterpart in this suite.

## Hand-written CUDA

NVRTC compiles the [hand-written CUDA code](hand.cu), by default without compiler options. [hand.py](hand.py) uses only the Python standard library and runs this code through the NVIDIA driver. The environment variable `VG_NVRTC` is the absolute path of the NVRTC dynamic library. The `nvrtc-builtins` dynamic library of the same version must be in the same folder. Measuring only the hand-written CUDA code requires only Python, the driver and NVRTC. The measured results use NVRTC 13.0. If the computer has no NVRTC, you can install version 12.9:

```powershell
python -m pip install --target build/bench-tools nvidia-cuda-nvrtc-cu12==12.9.86
$env:VG_NVRTC = (Resolve-Path build/bench-tools/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll).Path
python -B tests/bench/measure.py hand
```

The environment variable `VG_NVRTC_OPTIONS` specifies compiler options, separated by spaces. For example, measure n-body when division and square root are not rounded exactly:

```powershell
$env:VG_NVRTC_OPTIONS = '-prec-div=false -prec-sqrt=false'
python -B tests/bench/measure.py hand --cases nbody
$env:VG_NVRTC_OPTIONS = ''
```

## Four graphics programs

[scenes.py](scenes.py) runs `room`, `flow`, `deferred` and `sparks`. Build VG from source with the Vulkan launcher, install NumPy and build the hand-written programs as described above. Both implementations need GPU timestamps. `--device` selects a device by name for both and defaults to `RTX`.

```powershell
python -B tests/bench/scenes.py build/hand
python -B tests/bench/scenes.py build/hand --device AMD --scenes room flow --frames 60
```

By default, each scene runs alternately for 3 rounds of 300 frames. You can change this with `--rounds` and `--frames`. The measured results on the RTX 5070 used `--rounds 5`. The script prints the `gpu` and `frame` times of VG, of the hand-written version and of the hand-written version with `--wait`. They include the median and the P95, in milliseconds. The page of the hand-written versions explains their meaning. The script takes the median over the rounds and computes the ratios of VG to the two hand-written variants.

After timing, the script runs separate image comparisons at frames 1, 2, 10, 30, 60 and 120, even with `--frames 60`. For each pixel it takes the largest absolute difference among the four RGBA channels, then reports the maximum and the counts above 1 and 8 on a scale of 0 to 255.

`--references` skips timing and overwrites the 80×45 reference images in `tests/scenes` with downsampled frames 5 and 30 from the hand-written programs.

## Measuring alternately with VG

Build three programs per target with a C++ compiler available for `clock.cpp`. Keep the directory names `vulkan` and `native` because the script uses them to select device options and iteration counts. To measure only VG, omit `hand`. NVRTC is then not needed. To measure only Vulkan, give only the Vulkan entry in both the build and the measurement. [Installation](../../docs/install.md) explains how to compile VG. By default, the script selects a Vulkan device whose name contains RTX. You can specify another one with `VG_TEST_VULKAN`. The hand-written CUDA code uses NVIDIA device 0. Before timing, turn off the validation layers and close other programs that use the GPU.

```powershell
foreach ($t in 'vulkan','native') {
    .\vg build tests/bench/kernels.vg --native tests/ports/clock.cpp --target $t --out "build/bench/$t/kernels"
    .\vg build tests/bench/temps.vg --target $t --out "build/bench/$t/temps"
    .\vg build examples/simulation/fluid/main.vg --target $t --out "build/bench/$t/fluid"
}
python -B tests/bench/measure.py hand build/bench/vulkan build/bench/native --out build/bench/results.json
python -B tests/bench/measure.py build/bench/vulkan --delta --cases small psum psum2
```

To compare with an older version of VG, check out the older version with `git worktree`, build the same programs there, and pass both folders to `measure.py`.

To select the cases in the main results table, use `psum2` for the parameter sum of 1,048,576 elements. `psum` uses 1,000,000.

For the separate n-body comparison, run both implementations for three rounds under each setting. These commands clear any existing `VG_NVRTC_OPTIONS`. The options change CUDA arithmetic, so check the samples under both settings.

```powershell
$env:VG_NVRTC_OPTIONS = ''
python -B tests/bench/measure.py hand build/bench/vulkan --rounds 3 --cases nbody
$env:VG_NVRTC_OPTIONS = '-prec-div=false -prec-sqrt=false'
python -B tests/bench/measure.py hand build/bench/vulkan --rounds 3 --cases nbody
$env:VG_NVRTC_OPTIONS = ''
```

```powershell
python -B tests/bench/measure.py hand build/bench/vulkan --cases small axpy stencil2 matmul2 stencil matmul psum2 gsum scan hist2 nbody fluid temps
```

The [reductions of parameter arrays and scans of filter results](reductions.vg) are built separately and are not measured by default.

```powershell
.\vg build tests/bench/reductions.vg --native tests/ports/clock.cpp --target vulkan --out build/bench/vulkan/reductions
python -B tests/bench/measure.py build/bench/vulkan --cases isum idot imax fsum fdot fmax pscan gscan kscan hscan
```

The first six cases compute `sum`, `dot` and `max` of parameter arrays. Names that start with `i` are integer cases, and names that start with `f` are floating-point cases. The last four are `scan`. Their inputs are, in this order, a parameter array, a global array, a filter result that keeps all elements, and a filter result that keeps about 43%. The input is `i%7`. Filtering takes place before timing. The script checks each reduction and six positions per scan exactly against formulas.

The script runs five rounds, alternating between the order of the arguments and the reverse order. `--rounds` changes the number of rounds. For the kernels and reductions, each round resets the input, warms up once and synchronizes. The [VG program](kernels.vg) measures time with [tick](../ports/clock.cpp), and the hand-written CUDA code with `perf_counter_ns`. Both include the submissions and the wait at the end. The integer sum also reads a scalar back in each iteration. The overhead of the Python calls to the hand-written CUDA code has a larger effect on short tasks.

For VG kernels and reductions, `--delta` subtracts the `program_us` of a warmup-only run from that of a warmup plus k iterations and divides by k. CUDA, fluid and temporary array timings are unchanged. Native uses one timed iteration for `matmul`, `matmul2` and `nbody`, four for other kernels and reductions except `small`. See [measure.py](measure.py) for the counts on Vulkan and CUDA.

`stencil2` and `matmul2` are the two-dimensional forms of the four-neighbor stencil and of the matrix multiplication. They are compared with the same hand-written CUDA kernels. In the element-wise update and the four-neighbor stencil, each iteration continues from the result of the previous one. The other kernels read the same input in each iteration. The matrices A and B use `(i%13)/4` and `(i%11)/4`. The n-body case starts from the same set of 8192 particles with seven floating-point numbers each, and each iteration computes one step. The integer sum and the inclusive scan use `i%7`, the histogram uses `i%256`. The hand-written sum processes 1024 elements per block and reduces recursively to one scalar. The scan computes the block offsets recursively. The hand-written histogram clears the bins in each iteration and then uses atomic additions. In VG, `hist` scans all keys for each bin, and `hist2` clears the bins and then calls `scatterAdd`.

The element-wise update, the four-neighbor stencil, the matrix multiplication and the scan are checked at six positions. The n-body case is checked with the velocities of six particles on three axes. Integers are checked exactly against formulas, including the 256 bins of the histogram. Floating-point samples are compared with the first result for the same input, with a relative tolerance of 10⁻⁵ and an absolute tolerance of 10⁻⁸. With one implementation this only checks repeatability.

The fluid runs 120 steps on the default grid and is timed as `program_us/120`. A separate untimed run writes `<target>/fluid.bin`, and the checkpoints of all versions for the same target must be identical byte for byte. The case with temporary arrays reports the `program_us` of all 400 iterations, checks that the result is 796, and records the peak size of the pool and the number of Vulkan allocations.
