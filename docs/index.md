# VG documentation

[中文](index.zh-CN.md) · [Get started](#get-started) · [Examples](#explore-the-examples) · [Programming](#programming) · [Reference and development](#reference-and-development)

VG is an experimental language for parallel computing and graphics. A `cpu` function can launch a `gpu` loop and read its results. VG transfers the data and waits when the results are needed.

<a id="getting-started"></a>
## Get started

[Install VG](install.md) on Windows or Linux x86-64. On Apple silicon, [build the macOS developer preview](install.md#macos). These pages describe `main`. The [v0.2.0 packages](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) include their own documentation. [Build from source](install.md#compiling-from-source) for GPT-2, Tidal Ruins and the latest compiler optimizations.

Open a terminal in the unpacked `vg` folder or the repository root after compiling VG. On Linux and macOS, use `./vg`. This first command runs entirely on the CPU and prints `84`.

```powershell
.\vg run examples/compute/arrays.vg --target native
```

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

Omit `--target native` to run `fill` on a Vulkan 1.3 device. Both targets print the same value.

[Set up VS Code](editor.md) for diagnostics, completion and navigation, or go straight to the [tutorial](tutorial.md) to update and draw particles.

## Explore the examples

[Browse the examples](../examples/README.md) by topic or try a complete project.

![Sunlight and reflections in Tidal Ruins](../assets/tide.png)

- [Byte-level GPT-2](../examples/compute/gpt/README.md) trains on a text file and generates text.
- [Tidal Ruins](../examples/graphics/tide/README.md) shows how editing the terrain changes the lighting and reflections.
- [Fluid simulation](../examples/simulation/fluid/README.md) records your brush strokes and replays them.

<a id="using-vg"></a>
## Programming

- Learn how [compute](compute.md) handles neighboring reads, reductions and filters. See how [graphics](graphics.md) turns meshes into pixels. Drawing requires Vulkan, even offscreen.
- Use [`vg check`](cli.md#check) to check a file or directory. Look up a diagnostic in [Errors and troubleshooting](errors.md).
- Add [`--plan`](cli.md#explain) to see the planned reads, writes and dispatches. [How programs are compiled](process.md) traces the steps back to the source.
- See when VG can change a [matrix layout](performance.md#matrices-that-are-read-across-their-rows), [schedule a loop across CPU threads](performance.md#how-native-runs-two-dimensional-loops) or [reuse a result](performance.md#reusing-a-result-across-calls). [Measure a run](performance.md#measuring) to see how much work it did.

<a id="reference"></a>
## Reference and development

- Look up [library functions](library.md), [command-line options](cli.md) or the [language specification](spec.zh-CN.md) (in Chinese).
- [Call C or C++ from VG, or use VG in a C++ project](interop.md).
- <a id="developing-vg"></a>Explore the [compiler and runtime](internals.md) and learn to [build, test and generate the documentation](contributing.md).

<a id="current-status"></a>
The language and its rules may change. The [target comparison](cli.md#targets) lists which programs can run on the CPU alone.
