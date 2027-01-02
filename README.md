# VG

https://github.com/user-attachments/assets/36bd7506-a10e-477d-9050-cb6d4ef49573

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [Examples](examples/README.md) · [Tutorial](docs/tutorial.md) · [VS Code](docs/editor.md) · [Online docs](https://kaiyao-ge.github.io/vg-api/)

**VG is an experimental language for heterogeneous parallel programming on CPUs and GPUs.** Use `cpu` functions to coordinate work and `gpu` functions to iterate over matrix elements, grid cells or fragments with the same `parallel for` syntax. The compiler builds an execution plan from each function’s reads and writes, and the runtime manages storage, transfers and synchronization.

| [Byte-level GPT-2](examples/compute/gpt/README.md) | [Fluid simulation](examples/simulation/fluid/README.md) |
|:---:|:---:|
| [<img src="assets/gpt.svg" width="410" alt="GPT-2 validation loss over 1,000 training steps">](examples/compute/gpt/README.md)<br>Write the backward pass and update weights with AdamW. | [<img src="assets/fluid.png" width="410" alt="Swirls of colored dye in a two-dimensional fluid">](examples/simulation/fluid/README.md)<br>Stir the dye, record your strokes and replay them. |
| **[A million particles](examples/simulation/flow/main.vg)** | **[Tidal Ruins](examples/graphics/tide/README.md)** |
| [<img src="assets/flow.png" width="410" alt="Points of light tracing waves on water">](examples/simulation/flow/main.vg)<br>Follow the trails of particles carried by waves. | [<img src="assets/tide.png" width="410" alt="A broken sun wheel reflected in a flooded voxel ruin">](examples/graphics/tide/README.md)<br>Open a skylight and watch the reflections change. |

<details>
<summary>GPT-2 validation loss over 1,000 steps · 5.55 → 2.13 nats per byte</summary>

[Full-size chart](assets/gpt.svg) · [CSV](assets/gpt.csv) · [Comparison with PyTorch and llm.c](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.md)

We trained the `main` configuration on Tiny Shakespeare from fixed initial weights in one local run (VG `149ac7f`, Vulkan, RTX 5070). We measured validation loss every 100 steps, including step 0. The first and last of the 11 readings were 5.54889 and 2.13136 nats per byte. This small model still repeats words when generating text.

To reproduce this run, [build VG at revision `149ac7f`](docs/install.md#compiling-from-source) with Vulkan support. The input preparation script is in the [source repository](https://github.com/Kaiyao-Ge/vg-api/tree/149ac7f7fffc1323fee37db792c3b83dcbd4fd96/tests/ports/gpt). From the repository root, use PowerShell and Python with NumPy and PyTorch to download Tiny Shakespeare and llm.c sources and generate the fixed weights. Skip this step if you already have the same inputs.

```powershell
python -B tests/ports/gpt/prepare.py --fetch
```

Once the inputs are ready, start training. To keep an existing checkpoint, change the output path `build/stage27/chart.f32` first.

```powershell
.\vg run examples/compute/gpt/main.vg --target vulkan --out build/stage27/bin/chart -- `
    train main 1000 build/stage27/upstream/input.txt `
    build/stage27/chart.f32 build/stage27/main/init.f32
```

</details>

## Quick start

- **Windows or Linux x86-64** — [Download v0.4.0](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.4.0), unpack it and open a terminal in `vg`.
- **Apple silicon with macOS 26 or later** — [Install the prerequisites](docs/install.md#macos). From the root of the [v0.4.0 source tree](https://github.com/Kaiyao-Ge/vg-api/tree/v0.4.0), run `sh cmake/macos.sh` and then `cd build/macos/vg`.

On Linux and macOS, use `./vg` in place of `.\vg`.

```powershell
.\vg run examples/compute/arrays.vg --target native
```

This prints `84` without a GPU. Omit `--target native` to run the same calculation on a Vulkan 1.3 device. With Vulkan, you can also try these interactive examples. Press Esc to quit.

```powershell
.\vg run examples/simulation/fluid/viewer.vg
.\vg run examples/simulation/flow/main.vg
.\vg run examples/graphics/tide/main.vg
```

To try [GPT-2](examples/compute/gpt/README.md) on the CPU, train for one step on the included performance guide. The command prints validation loss before and after the update and replaces any existing `gpt-demo.f32` in the current folder.

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

## One array, two processors

Save this program as `twice.vg`. Run `.\vg run twice.vg` for Vulkan or `.\vg run twice.vg --target native` for the CPU.

```cpp
gpu void twice(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] *= 2;
}

cpu void main() {
    Array<int> a(100);
    a[42] = 42;
    twice(&a);
    print(a[42]);
}
```

```text
84
```

`&a` lets `twice` modify the array. On Vulkan, `twice` can return while the GPU is still working. Reading `a[42]` makes the CPU wait if needed. VG handles transfers and barriers.

## From matrix elements to fragments

These three loops come from the examples above. What changes is the set of items each loop visits.

**[GPT-2 linear layer](examples/compute/gpt/layers.vg).** `w` stores weights and biases for multiple layers, and `l` selects the layer. Each iteration calculates one output channel `o` at one position `n`. It starts with the bias and adds a dot product.

```cpp
parallel for (int n, int o : range(y.length(1),y.length(2))) {
    int O = y.length(2);
    int I = x.length(2);
    float s = w[at+(y.length(0)*I+l)*O+o];
    for (int i=0; i<I; ++i) s += x[l,n,i]*w[at+(l*O+o)*I+i];
    y[l,n,o] = s;
}
```

**[Fluid pressure](examples/simulation/fluid/solver.vg).** Each cell reads the pressures its neighbors had at the start of the loop. VG keeps the new values separate even though the source uses just one pressure array.

```cpp
parallel for (int y, int x : range(p.length(0),p.length(1))) {
    Cell n = grid[y,x];
    p[y,x] = 0.25*(p[y,n.l]+p[y,n.r]+p[n.b,x]+p[n.t,x]-rhs[y,x]);
}
```

**[Particle rendering](examples/simulation/flow/main.vg).** The simulation calls `drift(&motes)` and passes the updated array to `drawMotes` without reading it back to the CPU. The GPU rasterizes one quad per particle. Each fragment adds light to the scene.

```cpp
parallel for (auto f : instances(quad, motes, facing, shine, target(scene, in z))) {
    float w = max(1.0 - dot(f.at,f.at), 0);
    f.add(f.light*w*w);
}
```

| [Materials and 96 lights](examples/graphics/room/main.vg) | [Deferred rendering](examples/graphics/deferred/main.vg) | [Smoke and sparks](examples/graphics/sparks/main.vg) |
|:---:|:---:|:---:|
| [<img src="assets/room.png" width="260" alt="Rings and spheres with different materials">](examples/graphics/room/main.vg) | [<img src="assets/deferred.png" width="260" alt="City lights at night">](examples/graphics/deferred/main.vg) | [<img src="assets/sparks.png" width="260" alt="Glowing sparks and translucent smoke">](examples/graphics/sparks/main.vg) |

## Inspect the execution plan

[`vg check`](docs/cli.md#check) checks each entry point without running it. Add [`--plan`](docs/cli.md#explain) to see the compiler’s decisions as JSON.

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --plan
```

The first command checks `main.vg` and `viewer.vg` separately. In the second report, find `relax`. Look for these optimizations in the example plans.

| Example | What the compiler can do |
|---|---|
| [Pressure solver](docs/process.md#pressure-iteration-in-a-fluid-solver) | Read `p` and write `vgNext_p`. The loop fills every cell, so `overwrite` avoids copying the old values first. |
| [Two loops](docs/process.md#reading-an-intermediate-array-in-reverse) | Fuse both loops into one `map` when the second reads `scratch[j]` at the same index. The intermediate array needs no storage. |
| [Lanterns](docs/process.md#selecting-the-visible-lanterns) | Fuse `map` into `filter`. The `compact` loop writes the visible lanterns and their count, which the GPU uses for drawing. |
| [Hall](docs/process.md#drawing-the-hall) | Group three consecutive draws with the same target into one render pass. Reading depth in a compute loop between draws splits the pass. |

[How programs are compiled](docs/process.md) connects plan entries to source lines. The [native scheduler](docs/performance.md#how-native-runs-two-dimensional-loops) can split rows across CPU threads. See the [historical CUDA and C++ Vulkan comparisons](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.md) for the tested builds and hardware, or [benchmark your own build](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.md).

Mark a result variable [`steady`](docs/performance.md#steady) so VG can skip a call when its inputs and the stored result are unchanged. In [Tidal Ruins](examples/graphics/tide/README.md#inspecting-reuse), moving only the camera lets `surfaceIds = extract();` reuse the previous face list. The plan shows which inputs the call depends on. Set `VG_TRACE=1` to see how often VG reused each result.

## Working with VG

- Install [`vg-language.vsix` for VS Code](docs/editor.md) and set `vg.executable` to the compiler's absolute path in a trusted workspace. The extension starts `vg lsp` for diagnostics, completion and navigation.
- Follow the [installation guide](docs/install.md) and [tutorial](docs/tutorial.md), explore [compute](docs/compute.md) and [graphics](docs/graphics.md), or look up a [library function](docs/library.md) or [diagnostic](docs/errors.md).
- Use [`vg build`](docs/cli.md) to create a standalone program. To call VG from C++, [`vg_add_module`](docs/interop.md) generates a C++ interface. VG can also call C and C++ functions.
- See the [programming model](docs/model.md), [platform limits](docs/support.md), [release notes](docs/releases.md), [language specification](docs/spec.md), [internals](docs/internals.md) and [build and test instructions](docs/contributing.md).

## Status

VG’s syntax and rules may change. Windows and Linux builds require x86-64. The [macOS developer preview](docs/install.md#macos) requires Apple silicon and macOS 26 or later.

The `native` target supports compute only. On `main`, its `gpu` functions support `vec2`, `vec3` and `vec4`. In v0.4.0 these still require Vulkan. `mat4` and `ivec2` in `gpu` functions require Vulkan in both versions. The `vulkan` target supports compute and raster graphics. VG has 32-bit `int` and `float`, float vectors and 4×4 float matrices. There is no debugger or package manager yet.

## License

VG uses the [MIT License](LICENSE). The following components retain their own licenses.

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) is adapted from the NVIDIA CUDA Samples.
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) is adapted from micrograd by Andrej Karpathy.
- [examples/compute/gpt](examples/compute/gpt/LICENSE) follows llm.c by Andrej Karpathy.
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) is ported from WebGL Fluid Simulation by Pavel Dobryakov.
- Windows and Linux builds use LLVM 22.1.8 for CPU code. Windows links with LLD and Linux with mold. Their licenses are in `llvm/licenses/`.
- The compiler archives also contain libpng, zlib and Vulkan-Hpp, and the Windows archive also contains the MinGW-w64 runtime. Their licenses are in the folder `licenses/` of the package.
- `assets/coffee.png` is a photograph by Rachel Michetti, taken from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html) and released under CC0.
