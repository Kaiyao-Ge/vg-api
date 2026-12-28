# VG documentation

[中文](index.zh-CN.md)

VG is an experimental programming language in which compute and graphics are written in the same program. You mark where code runs with `cpu` and `gpu`. Both kinds of functions share arrays, images and structs. The compiler and the runtime decide where arrays are stored, when data is transferred and how work is synchronized.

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

`fill` runs on the GPU and `print` reads the result on the CPU. VG handles the waiting and the transfer between them.

## Getting started

- [Installation](install.md): download or compile VG, check the installation.
- [Install the VS Code extension](editor.md) and connect it to the built-in language server, `vg lsp`.
- [Tutorial](tutorial.md): from the first array to particles that the GPU updates and draws, in nine sections with eight complete programs.
- [How programs are compiled](process.md): four programs that show how the compiler arranges storage, dispatches, draws and waits.
- [Examples](../examples/README.md): grouped into compute, graphics and simulation.

## Using VG

- [Check programs](cli.md#check) with `vg check`. Give it several entry files or a folder to check each program without building it.
- [Read the dispatch plan](cli.md#explain) with `vg check FILE --plan`. The JSON report shows source locations, array reads and writes, and storage decisions for each planned dispatch.
- [Compute](compute.md): arrays, parallel loops, whole-array operations, live length.
- [Graphics](graphics.md): images, meshes, drawing, depth, blending, instances.
- [Performance and storage](performance.md): what the compiler optimizes, how to measure, comparison with hand-written programs.
- [Calling C and C++, and being called](interop.md): call native functions, use VG in a C++ project.
- [Errors and troubleshooting](errors.md): error codes, common causes and what to change.

## Reference

- [Library reference](library.md): all built-in functions and standard library functions.
- [Command line](cli.md): commands, options, environment variables, output folder.
- [Language specification](spec.zh-CN.md) (in Chinese): the exact definition of every rule.

## Developing VG

- [Internals](internals.md): the steps of compilation, the runtime, the folders.
- [Development and testing](contributing.md): build, test, generate the documentation, code conventions.

## Current status

VG is an experimental language. The syntax and the rules may change. It supports Windows and Linux on x86-64. You can build the [macOS arm64 developer preview](install.md#macos) from source. Using the GPU requires a driver that supports Vulkan 1.3. The `native` target runs on a single CPU thread and supports compute only. There is no package manager or debugger yet.
