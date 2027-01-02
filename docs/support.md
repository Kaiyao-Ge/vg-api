# Platform support and limitations

[中文](support.zh-CN.md)

VG is experimental. Syntax and behavior may change. Check the [release notes](releases.md) before upgrading.

## Systems

| System | How to get VG | Graphics |
|---|---|---|
| Windows 10 or later, x86-64 | [Download the Windows archive](install.md#download) | Vulkan 1.3 driver |
| Linux, including WSL, x86-64 with glibc 2.27 or later | [Download the Linux archive](install.md#download) | Vulkan 1.3 driver and loader, plus X11 for windowed programs |
| macOS 26 or later, Apple silicon | [Build the developer preview from source](install.md#macos) | MoltenVK for local use. Signing, notarization and distribution to other Macs remain unverified. |

## Choosing a target

Use `--target native` to run supported compute loops on the CPU without Vulkan. The default target is `vulkan`. VG has no CUDA or direct Metal target.

| Feature | `native` | `vulkan` |
|---|---|---|
| Scalar arithmetic, arrays, filters, scans and reductions | Yes | Yes |
| Vectors and matrices in `cpu` functions | Yes | Yes |
| `vec2`, `vec3`, `vec4` in `gpu` functions | Yes | Yes |
| `mat4` and `ivec2` in `gpu` functions | No | Yes |
| Images, meshes, rasterization and windows | No | Yes |
| Calls to C and C++, exports to a C++ host | Yes | Yes |

Check a program against a target before building it. On Linux and macOS use `./vg`.

```powershell
.\vg check examples/simulation/thermal/main.vg --target native
.\vg check examples/simulation/thermal/viewer.vg --target vulkan
```

Both entries use the same simulation. The viewer also draws the result. [`vg check`](cli.md#check) checks the code without opening a device, so it cannot confirm that your driver supports the program.

## Current limits

- `int` and `float` are 32-bit. Arrays have one to three dimensions. See [types](compute.md#types) and [target capabilities](spec.md#s11).
- The [VS Code extension](editor.md) provides diagnostics, completion and navigation. VG has no built-in debugger or package manager. You can inspect a frame with a [GPU debugger](graphics.md#using-a-gpu-debugger).
- A [C++ host that calls VG](interop.md#calling-vg-from-c) needs a source build of VG. To call C or C++ from VG, supply your own C and C++ compilers.

## Frequently asked questions

### Can I draw without a GPU?

Drawing requires a Vulkan implementation, including with `--headless`. On Ubuntu 22.04 or later, install `mesa-vulkan-drivers` and use llvmpipe to run Vulkan on the CPU. This command saves the last frame to `preview.png` in the current directory.

```sh
./vg run examples/graphics/live.vg -- --device llvmpipe --headless --frames 2
```

### Should both targets produce identical numbers?

Integer results must agree within the defined range. Parallel floating-point sums can group terms differently, changing the rounding. Choose a tolerance appropriate for your computation. See the [numeric rules](spec.md#s3).

### What should I include in a bug report?

Look up the [error number](errors.md) first. In [GitHub Issues](https://github.com/Kaiyao-Ge/vg-api/issues), include a small reproducer, the exact command, expected and actual results, operating system and `vg --version`. For a source build include the commit. For Vulkan include the device and driver version.
