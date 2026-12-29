# VG

[中文](README.zh-CN.md) · [Install](docs/install.md) · [Tutorial](docs/tutorial.md) · [Examples](examples/README.md) · [VS Code](docs/editor.md) · [Online docs](https://kaiyao-ge.github.io/vg-api/)

VG is an experimental language for parallel computing and graphics. You can simulate a fluid and draw it in the same program. Write the simulation and drawing as `parallel for` loops in `gpu` functions and call them from `cpu` code. VG manages memory, transfers and synchronization.

**Try it without a GPU.** [Download VG](https://github.com/Kaiyao-Ge/vg-api/releases) for Windows or Linux x86-64. Unpack the archive and run this in the `vg` folder. On Linux, use `./vg`. On Apple silicon, [build the macOS preview](docs/install.md#macos) first and use `./vg` in the repository root.

```powershell
.\vg run examples/compute/arrays.vg --target native
```

The program prints `84`. With a Vulkan 1.3 driver, omit `--target native` to run the same computation on the GPU.

![A broken sun wheel reflected in the water in Tidal Ruins](./assets/tide.png)

In [Tidal Ruins](examples/graphics/tide/README.md) on `main`, removing a block from the ceiling lets sunlight reach the altar immediately. Ripples spread when the fragments hit the water.

## What to run next

The [v0.2.0 download](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) includes the [courtyard](examples/graphics/live.vg) and the [fluid simulation](examples/simulation/fluid/README.md). Both open a window and require Vulkan. Press Esc to quit.

```powershell
.\vg run examples/graphics/live.vg
.\vg run examples/simulation/fluid/viewer.vg
```

**Source build.** [Build VG from `main`](docs/install.md#compiling-from-source) for Tidal Ruins, [byte-level GPT-2](examples/compute/gpt/README.md) and the compiler optimizations below. Run these commands from the repository root. The first requires Vulkan.

```powershell
.\vg run examples/graphics/tide/main.vg
.\vg check examples/compute/gpt/main.vg --target native
```

The first command opens the ruins. Press V to see the exposed voxel faces. The second checks the GPT program without training it. Try [one training step on the CPU](examples/README.md#complete-projects) or train on the GPU. [Compare a training run with PyTorch and llm.c](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.md).

## Three short programs

### Share arrays between CPU and GPU

Here is [arrays.vg](examples/compute/arrays.vg) from the first command.

```cpp
Array<float> a(1024);
Array<float> b(1024);

gpu float twice(float x) { return x * 2; }

gpu void compute() { b = map(a, twice); }

cpu void main() {
    a[0] = 42;
    compute();
    print(b[0]);
}
```

```text
84
```

`map` applies `twice` to every element of `a`. With the default `vulkan` target, the GPU computes `b`. The CPU waits for the result when it reads `b[0]`. With `native`, the CPU runs both parts.

### Read neighboring values

```cpp
gpu void soften(Array<float>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0 && i + 1 < a.length()) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
}

cpu void main() {
    Array<float> a(5);
    a[2] = 9;
    soften(&a);
    for (int i = 0; i < 5; ++i) print(a[i]);
}
```

```text
0
3
3
3
0
```

Each iteration sees its own writes. When it reads a neighbor, it sees the value from the start of the loop. All three interior elements therefore use the original `9`. VG keeps the old and new values in separate storage. The [pressure solver](docs/process.md#pressure-iteration-in-a-fluid-solver) uses the same rule in two dimensions.

### Draw a triangle

```cpp
struct Corner { vec2 at; vec3 color; };
Mesh<Corner> triangle = {
    { vec2( 0.0,-0.7), vec3(0.9,0.3,0.2) }, { vec2(-0.7,0.6), vec3(0.2,0.6,0.4) }, { vec2(0.7,0.6), vec3(0.2,0.4,0.9) }
};

gpu vec4 place(Corner c) { return vec4(c.at, 0, 1); }

gpu void draw(Image<vec4>& picture) {
    parallel for (auto f : rasterize(triangle, place, target(picture))) f.emit(f.color);
}

cpu void main() {
    while (nextFrame()) {
        Image<vec4> picture(480, 640);
        clear(picture, vec4(0.05, 0.05, 0.08, 1));
        draw(&picture);
        present(picture);
    }
}
```

`place` computes the position of each vertex. The GPU rasterizes the triangle. For each fragment, `f.color` interpolates the vertex colors and `f.emit` writes the result. This program requires Vulkan.

## Inspect the compiler's decisions

[Check all entry points](docs/cli.md#check) in a folder or ask for the [dispatch plan](docs/cli.md#explain) of one program. Neither command runs the program.

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --target native --plan
```

The first command checks `main.vg` and `viewer.vg` separately. In the second command's JSON output, find `relax`. Its loop reads `p` and writes `vgNext_p`. The `interior` schedule on `main` handles the edges separately.

- **[Loop scheduling](docs/performance.md#how-native-runs-two-dimensional-loops).** For some two-dimensional loops, the CPU can compute adjacent outputs together and split rows across threads.
- **[Matrix layout](docs/performance.md#matrices-that-are-read-across-their-rows).** On Vulkan, VG can use a transposed copy of a matrix so adjacent GPU threads read adjacent elements. The runtime decides when to make the copy.
- **[Result reuse](docs/performance.md#reusing-a-result-across-calls).** Tidal Ruins requests the exposed faces every frame. While the grid stays unchanged, VG can reuse the list. For some other loops, VG can recompute just the region affected by an edit.

[How programs are compiled](docs/process.md) shows how VG schedules work in real programs. To measure a build, follow the [benchmark instructions](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.md). The [recorded comparisons with CUDA and C++ Vulkan](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.md) apply to the builds and machines tested.

## Working with VG

- Install [`vg-language.vsix` for VS Code](docs/editor.md) and set `vg.executable` to the compiler's absolute path in a trusted workspace. The extension starts `vg lsp` for diagnostics, completion and navigation.
- Read the [tutorial](docs/tutorial.md), explore [compute](docs/compute.md) and [graphics](docs/graphics.md), or look up a [library function](docs/library.md) or [diagnostic](docs/errors.md).
- Use [`vg build`](docs/cli.md) to create a standalone program. To call VG from C++, [`vg_add_module`](docs/interop.md) generates a C++ interface. VG can also call C and C++ functions.
- See the [documentation index](docs/index.md) for the [language specification](docs/spec.zh-CN.md) (in Chinese), [internals](docs/internals.md) and [build and test instructions](docs/contributing.md).

## Status

VG’s syntax and rules may change. Windows and Linux builds require x86-64. The [macOS developer preview](docs/install.md#macos) requires Apple silicon and macOS 26 or later.

The `native` target supports compute only. Its `gpu` functions cannot use vectors or matrices. The `vulkan` target supports compute and raster graphics. VG has 32-bit `int` and `float`, float vectors and 4×4 float matrices. There is no debugger or package manager yet.

## License

VG uses the [MIT License](LICENSE). The following components retain their own licenses.

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) is adapted from the NVIDIA CUDA Samples.
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) is adapted from micrograd by Andrej Karpathy.
- [examples/compute/gpt](examples/compute/gpt/LICENSE) follows llm.c by Andrej Karpathy.
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) is ported from WebGL Fluid Simulation by Pavel Dobryakov.
- Windows and Linux builds use LLVM 22.1.8 for CPU code. Windows links with LLD and Linux with mold. Their licenses are in `llvm/licenses/`.
- The compiler archives also contain libpng, zlib and Vulkan-Hpp, and the Windows archive also contains the MinGW-w64 runtime. Their licenses are in the folder `licenses/` of the package.
- `assets/coffee.png` is a photograph by Rachel Michetti, taken from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html) and released under CC0.
