# Release notes

[中文](releases.zh-CN.md)

Check the compiler you are using with `vg --version`. Download archives and editor extensions from [GitHub Releases](https://github.com/Kaiyao-Ge/vg-api/releases). For older versions, use the documentation at the corresponding tag.

## v0.4.0

[Full notes and downloads](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.4.0) · [Files at this tag](https://github.com/Kaiyao-Ge/vg-api/tree/v0.4.0)

**Rebuild programs, modules and their C++ hosts together.** The runtime ABI changed from 20 to 26.

- Mark a global or CPU local variable [`steady`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/performance.md#steady) to let VG skip an entire call when its inputs and previous result are unchanged. VG warns with `W0101` if the declaration can never help.
- [CPU code](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.md#s5) can nest records, store records with array fields in one-dimensional arrays and borrow a matrix row for writing with `&a[i]`.
- VG no longer automatically reuses results across calls, updates just the affected region or creates transposed matrix copies. The [GPT-2 example](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/gpt.vg) now prepares its own transposed weights.

## v0.3.0

[Full notes and downloads](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.3.0) · [Files at this tag](https://github.com/Kaiyao-Ge/vg-api/tree/v0.3.0)

**Rebuild programs, modules and their C++ hosts together.** The runtime ABI changed from 17 to 20.

- Train and resume a [byte-level GPT-2](../examples/compute/gpt/README.md) or edit a voxel scene in [Tidal Ruins](../examples/graphics/tide/README.md).
- The compiler can select a transposed matrix copy on some GPUs, distribute eligible loops across CPU threads and reuse unchanged results. See [performance and storage in v0.3.0](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/performance.md) for the conditions and costs.
- The Windows and Linux downloads include the compiler and examples. The Apple silicon preview requires a [source build](install.md#macos).

## v0.2.0

[Full notes and downloads](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) · [Documentation at this tag](https://github.com/Kaiyao-Ge/vg-api/tree/v0.2.0/docs)

Rebuild programs and modules made with earlier versions. This version introduced cross-function loop fusion, elimination of temporary arrays, multi-file checks, the VS Code extension and a developer preview for Apple silicon. The operating system now loads native program libraries.

## Earlier releases

[v0.1.1](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.1.1) · [v0.1.0](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.1.0)
