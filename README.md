# VG

[中文](README.zh-CN.md)

VG is an experimental programming language in which compute and graphics are written in the same program. You mark where code runs with `cpu` and `gpu`. The compiler and the runtime decide where arrays are stored, when data is transferred and how work is synchronized.

The default target is `vulkan`: VG compiles the compute and drawing code for the GPU to SPIR-V and runs it on the GPU through Vulkan. CPU code can also call a `gpu` function directly if the function contains no parallel loop and no whole-array operation. It then runs on the CPU. VG supports Windows and Linux. There is also a [developer preview for Apple silicon](docs/install.md#macos).

[Installation](docs/install.md) · [VS Code](docs/editor.md) · [Tutorial](docs/tutorial.md) · [How programs are compiled](docs/process.md) · [Documentation](docs/index.md) ([web version](https://kaiyao-ge.github.io/vg-api/)) · [Examples](examples/README.md) · [Language specification](docs/spec.zh-CN.md) (in Chinese)

| | | |
|:---:|:---:|:---:|
| <img src="assets/fluid.png" width="270"><br>[Two-dimensional fluid](examples/simulation/fluid/README.md) | <img src="assets/room.png" width="270"><br>[Materials, shadows and 96 lamps](examples/graphics/room/main.vg) | <img src="assets/flow.png" width="270"><br>[Water surface and one million points of light](examples/simulation/flow/main.vg) |

The [examples](examples/README.md) contain more pictures and programs.

## Three short programs

### The CPU and the GPU use the same array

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

`twice` runs on the GPU and `main` runs on the CPU. Both use the same `a`. `&a` allows the function to modify it. VG arranges the transfers and the synchronization. `print` needs the result, so the CPU waits for the GPU there.

### Each element reads its neighbors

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

An iteration reads what it has written itself, and does not see what other iterations write during the same loop. Here `a[i-1]` and `a[i+1]` are updated by other iterations, so the reads return the values from the start of the loop. The program therefore needs only one array. The compiler allocates separate storage for the result, so the program uses the same amount of GPU memory as one with two arrays that you swap yourself. The pressure computation of the fluid is written in the same way. [How programs are compiled](docs/process.md#pressure-iteration-in-a-fluid-solver) shows what the compiler does with it.

### Drawing is also a loop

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

`place` computes the position of each vertex. The loop runs once for each pixel that the triangle covers. `f.color` is the interpolated value of the three vertex colors at this pixel. The GPU hardware does the rasterization.

## Features

- **Data has value semantics.** Arrays, images and meshes can be assigned, passed and returned, and are independent of each other afterwards. Assigning and passing do not copy the contents. A copy is made, if needed, when one of the values is modified.
- **Automatic binding and synchronization.** VG handles descriptors, barriers and command buffers. The CPU waits when it reads a result of the GPU. Your program determines where it reads and how often.
- **Compute and drawing are written in the same way.** Both are `parallel for` loops, and the vertex and pixel computations are ordinary `gpu` functions.
- **VG checks for errors.** An index out of bounds, lengths that do not match, and two iterations that write the same element are reported with the source location. Accesses that the compiler can prove safe need no check. The others are checked at run time, which makes the program slower. See [Performance](#performance).
- **Whole-array operations.** `map`, `filter`, `scan`, `sum` and `scatterAdd` can be combined. Later computations and instanced draws use the length of a filter result directly on the GPU. Some of the steps are fused into one dispatch. See [the rules](docs/performance.md#which-steps-are-fused).
- **The standard library is written mainly in VG.** This includes the cameras, shadows and instanced drawing. Their source is in [lib/graphics.vg](lib/graphics.vg). `map`, filters, reductions, scans, accumulation by key and rasterization need support in the compiler.
- **VG code can be part of a C++ project.** The CMake function `vg_add_module` compiles VG code and generates a C++ interface. VG programs can also call C and C++ functions. See [Calling C and C++, and being called](docs/interop.md).
- **Compute also runs on the CPU.** Compute code that uses only scalars and arrays can be compiled to a CPU program without changes. Some two-dimensional `parallel for` loops can use several CPU threads.

## Performance

These are comparisons with hand-written programs on an RTX 5070. The ratio is the VG time divided by the hand-written time. A ratio below 1 means that VG takes less time.

| Compared with hand-written C++ Vulkan, GPU time | Ratio | Compared with hand-written CUDA, including submission and waiting | Ratio |
|---|---:|---|---:|
| [Materials and lights](examples/graphics/room/main.vg) | 1.08 | Two-dimensional matrix multiplication | 0.95 |
| [Water and points of light](examples/simulation/flow/main.vg) | 0.99 | Two-dimensional four-neighbor stencil | 1.03 |
| [Deferred rendering](examples/graphics/deferred/main.vg) | 1.09 | Scan | 1.29 |
| [Smoke and sparks](examples/graphics/sparks/main.vg) | 1.02 | Sum, read back to the CPU | 2.7 to 3.1 |

- For the four graphics programs, the frame interval (the time between two consecutive frames) is 1.02 to 1.14 times that of the hand-written versions.
- With a one-dimensional array and indices computed by hand, the compiler cannot prove the accesses safe and keeps the checks: the ratio is 2.13 for the matrix multiplication and 1.74 for the four-neighbor stencil. With two-dimensional arrays, the checks can be left out.
- The sum of 1,048,576 items takes 65 to 70 microseconds. About 17.5 microseconds of this are GPU computation. The rest is overhead such as submission, synchronization and reading back.
- The hand-written versions were written for this project. Their source is in [tests/bench](tests/bench/README.md). The measurements are from December 26, 2026. [Performance and storage](docs/performance.md#comparison-with-hand-written-programs) has the complete tables and the conditions.

## Getting started

On [Releases](https://github.com/Kaiyao-Ge/vg-api/releases), open **Assets** and download `vg-windows-x64.zip` for Windows or `vg-linux-x64.tar.gz` for Linux. Unpack the archive and run the examples from the `vg` folder. On Linux, replace `.\vg` with `./vg`.

```powershell
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
.\vg run examples/simulation/fluid/viewer.vg
```

The first one prints `84`. The other two open a window. All three use the GPU. If the computer has no GPU that supports Vulkan 1.3, run the first one with `--target native`. [Installation](docs/install.md) lists the libraries that each system needs and describes how to compile VG from source.

You need only the `vg` command to write and run VG programs. Programs that call C or C++ functions also need the corresponding compiler. The folder that `.\vg build` produces can be copied to another computer with the same operating system and run there.

| Target | Where `gpu` functions run | Requires |
|---|---|---|
| `vulkan` (default) | On the GPU, compute and graphics | A driver that supports Vulkan 1.3 |
| `native` | On the CPU, compute only | Nothing |

A program that contains only CPU functions is built for `native` and does not use the GPU.

### Checking programs and reading the plan

Run `.\vg` without arguments to see whether your compiler supports `check`, `--plan` and `lsp`. If any are missing, [build VG from source](docs/install.md#compiling-from-source).

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --plan
```

The first command [checks both programs](docs/cli.md#check) in the folder without building or running them. It reports `OK` for `main.vg` and `viewer.vg` separately. The second prints the [dispatch plan](docs/cli.md#explain) as JSON. Look for `relax` to see how each iteration reads the old pressure from `p` and writes the new pressure to `vgNext_p`.

For [VS Code](docs/editor.md), download `vg-language.vsix` separately if listed under **Assets**. Select it in **Extensions → … → Install from VSIX…** without unpacking it. In a trusted workspace, set `vg.executable` to the compiler's absolute path. The extension starts the built-in `vg lsp` server for diagnostics, completion and navigation across files.

## Documentation

| | |
|---|---|
| [Tutorial](docs/tutorial.md) | Nine sections with eight programs that you can run |
| [How programs are compiled](docs/process.md) | Four programs that show how the compiler arranges storage, dispatches and draws |
| [Compute](docs/compute.md), [Graphics](docs/graphics.md) | The capabilities of the language by topic |
| [Library reference](docs/library.md) | Signature, meaning and requirements of every function |
| [Calling C and C++, and being called](docs/interop.md) | Native functions and C++ modules |
| [Command line](docs/cli.md), [Errors and troubleshooting](docs/errors.md), [Performance and storage](docs/performance.md) | Daily use |
| [Language specification](docs/spec.zh-CN.md) (in Chinese) | The exact definition of every rule |
| [Internals](docs/internals.md), [Development and testing](docs/contributing.md) | Changing VG itself |

After you install Doxygen and run `cmake -S . -B build/cmake` again, `cmake --build build/cmake --target docs` generates the documentation as web pages with a search field. The start page is `build/docs/index.html`. This step compiles graphics examples, so VG must include the `vulkan` target. The examples are only compiled, so no GPU is needed.

## Status

VG is an experimental project. The syntax and the rules may change before the first stable release. The current limits are:

- The downloads are for x86-64 processors running Windows 10 or later, or Linux. The Linux download runs on Ubuntu 18.04 and later. The `vulkan` target requires a GPU that supports Vulkan 1.3.
- The only numeric types are 32-bit `int` and `float`, and vectors and 4×4 matrices of `float`.
- The `native` target supports compute only. Its `gpu` functions cannot use vectors or matrices.
- Ray tracing, geometry shaders, tessellation and mesh shaders are not supported yet.
- There is no debugger or package manager yet.

## License

VG is released under the [MIT License](LICENSE). The following parts come from others and keep their own licenses:

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) is adapted from the NVIDIA CUDA Samples.
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) is adapted from micrograd by Andrej Karpathy.
- [examples/compute/gpt](examples/compute/gpt/LICENSE) follows llm.c by Andrej Karpathy.
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) is ported from WebGL Fluid Simulation by Pavel Dobryakov.
- Windows and Linux builds use LLVM 22.1.8 for CPU code. Windows links with LLD and Linux with mold. Their licenses are in `llvm/licenses/`.
- The compiler archives also contain libpng, zlib and Vulkan-Hpp, and the Windows archive also contains the MinGW-w64 runtime. Their licenses are in the folder `licenses/` of the package.
- `assets/coffee.png` is a photograph by Rachel Michetti, taken from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html) and released under CC0.
