# VG documentation

[中文](index.zh-CN.md) · [Get started](#get-started) · [Examples](#explore-the-examples) · [Programming](#programming) · [Reference and development](#reference-and-development)

VG is an experimental language for parallel programming across CPUs and GPUs. A `cpu` function can call `gpu` functions to update a million particles and draw them from the same array. Both steps use `parallel for` loops. VG manages data transfers and synchronization.

<a id="getting-started"></a>
## Get started

[Install VG v0.4.0](install.md) on Windows or Linux x86-64. On Apple silicon with macOS 26 or later, [build the developer preview](install.md#macos).

Open a terminal in the unpacked `vg` folder, in `build/macos/vg` for the macOS preview, or in the repository root for a development build. On Linux and macOS, replace `.\vg` with `./vg`.

```powershell
.\vg run examples/compute/arrays.vg --target native
```

This runs [arrays.vg](../examples/compute/arrays.vg) on the CPU and prints `84`. Omit `--target native` to try the same example on a Vulkan 1.3 device. See [platform support and limitations](support.md) to choose a target.

### Write your first loop

Save this program as `squares.vg`. Each iteration writes one element. After the loop, `main` reads the square of 12.

```cpp
Array<int> numbers(1000);

gpu void fill(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] = i * i;
}

cpu void main() {
    fill(&numbers);
    print(numbers[12]);
}
```

```text
144
```

```powershell
.\vg run squares.vg --target native
```

The `&` in `fill(&numbers)` lets `fill` modify the array. Explore the [programming model](model.md) to see what happens when iterations read neighboring elements. [Set up VS Code](editor.md) or start the [tutorial](tutorial.md) to build a particle animation.

## Explore the examples

[Browse the examples](../examples/README.md) by topic. With Vulkan, run [a million particles](../examples/simulation/flow/main.vg) and press Esc to quit.

```powershell
.\vg run examples/simulation/flow/main.vg
```

- [Byte-level GPT-2](../examples/compute/gpt/README.md) trains on a text file and generates text.
- [Tidal Ruins](../examples/graphics/tide/README.md) shows how editing the terrain changes the lighting and reflections.
- [Fluid simulation](../examples/simulation/fluid/README.md) records your brush strokes and replays them.

![Sunlight and reflections in Tidal Ruins](../assets/tide.png)

<a id="using-vg"></a>
## Programming

- Learn how [compute](compute.md) handles neighboring reads, reductions and filters. See how [graphics](graphics.md) turns meshes into pixels. Drawing requires Vulkan, even offscreen.
- Use [`vg check`](cli.md#check) to check a file or directory. Look up a diagnostic in [Errors and troubleshooting](errors.md).
- Add [`--plan`](cli.md#explain) to see the planned reads, writes and dispatches. [How programs are compiled](process.md) traces the steps back to the source.
- [Measure a Vulkan run](performance.md#measuring) to see the number of dispatches, bytes transferred and calls to wait for the GPU.

<a id="reference"></a>
## Reference and development

- Look up [library functions](library.md), [command-line options](cli.md) or the [language specification](spec.md).
- [Call C or C++ from VG, or use VG in a C++ project](interop.md).
- <a id="developing-vg"></a>Explore the [compiler and runtime](internals.md) and learn to [build, test and generate the documentation](contributing.md).

<a id="current-status"></a>
Read the [release notes](releases.md) and [roadmap](roadmap.md) to see what has shipped and what is under consideration.

[GitHub](https://github.com/Kaiyao-Ge/vg-api) · [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) · [Issues](https://github.com/Kaiyao-Ge/vg-api/issues)
