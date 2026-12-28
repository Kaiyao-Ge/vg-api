# Installation

[中文](install.zh-CN.md)

VG supports Windows and Linux (including WSL) on x86-64 processors. You can download a compiled version or compile VG from source. A C++ project that [uses VG modules](interop.md) needs VG compiled from source. After the installation, writing and running VG programs requires only the `vg` command. Using the GPU also requires a driver that supports Vulkan 1.3.

## Download

On [Releases](https://github.com/Kaiyao-Ge/vg-api/releases), open **Assets** and download the compiler archive for your system. Unpack it and open a terminal in the `vg` folder.

| File | System | Also required |
|---|---|---|
| `vg-windows-x64.zip` | Windows 10 or later | No additional libraries |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 or later, or another system with glibc 2.27 or later | The Vulkan loader to use the GPU and libX11 to open windows |

Older packages that contain llvmlite also need the [Microsoft Visual C++ runtime](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) on Windows or libstdc++ and zlib on Linux.

To use the GPU and open windows on Ubuntu, install these libraries:

```sh
sudo apt-get install libvulkan1 libx11-6
```

The `native` target, which uses only the CPU, runs on all these systems. The `vulkan` target depends on the GPU driver:

| System | Driver with Vulkan 1.3 |
|---|---|
| Windows | A current driver from the manufacturer of the GPU |
| Ubuntu 22.04 or later | NVIDIA driver 510 or later. For AMD and Intel, the package `mesa-vulkan-drivers` |
| Ubuntu 18.04 and 20.04 | NVIDIA driver 510 or later. The AMD and Intel drivers of these two versions do not support Vulkan 1.3 |

Each release is tried on Ubuntu 18.04, 20.04, 22.04, 24.04 and 26.04. From 22.04 on, this includes compute and drawing with llvmpipe, which runs Vulkan on the CPU. NVIDIA GPUs on Ubuntu 18.04 and 20.04 have not been tested yet.

The programs are not signed, so Windows may show a security warning when you start them for the first time.

## Checking the installation

On Linux, write `./vg` instead of `.\vg`:

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

The first two commands print `84`. The first uses the CPU and the second uses the GPU. The third opens a window and shows a courtyard with changing light and shadow. Press Esc to exit.

Run `.\vg` without arguments and look for [`check`](cli.md#check), [`--plan`](cli.md#explain) and [`lsp`](editor.md) in the help. If any are missing, [compile VG from the current source](#compiling-from-source).

## VS Code

The VS Code extension is optional. If **Assets** lists `vg-language.vsix`, download it separately. Windows and Linux use the same file. Choose **Extensions → … → Install from VSIX…** and select it without unpacking it. You can also [build the extension from source](editor.md).

Open a project folder you trust and set `vg.executable` to the absolute path of the compiler (`vg.exe` on Windows or `vg` on Linux). Open a `.vg` file. The extension starts `vg lsp` automatically for diagnostics, completion and navigation. With the setting empty or the workspace untrusted, only syntax highlighting is available.

## Compiling from source

You need these tools:

| Tool | Version | Purpose |
|---|---|---|
| CMake, Ninja | CMake 3.25 or later | Build |
| GCC | 13 or later. On Windows, use MinGW-w64 | Compile VG |
| libpng, zlib | libpng 1.6 | Read and write pictures |
| LLVM | 22.1.8, downloaded by CMake | Generate CPU code |
| Vulkan SDK, GLM | Vulkan 1.3 | Only for the `vulkan` target |
| X11 headers | | Only for the `vulkan` target on Linux |

Without the Vulkan SDK, only the `native` target is compiled.

Install the dependencies on Ubuntu 24.04:

```sh
sudo apt-get install cmake ninja-build g++ libpng-dev \
  libvulkan-dev libglm-dev libx11-dev
```

On Windows, install the [Vulkan SDK](https://vulkan.lunarg.com/), then a MinGW-w64 that includes libpng, for example the UCRT64 environment of MSYS2.

Run these commands in the root of the repository. To update an existing build, run all three again. You can keep your `build/` directory.

```powershell
cmake -P cmake/llvm.cmake
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
```

The first command downloads LLVM to `build/llvm/22.1.8/`. On Windows, VG uses `LLVM-C.dll` from the NuGet package `libLLVM.runtime.win-x64`. On Linux, the build links `libLLVM.so` from the static libraries in the `xtc-llvm-dev` 22.1.8.2 wheel. Neither build requires Python.

The result of the build is in `build/vg/`. `vg.cmd` and `vg` in the root of the repository start it. Run the commands of [Checking the installation](#checking-the-installation) in the root as well. If you compiled only the `native` target, run only the first of them. The other two need `vulkan`.

### Packaging

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` contains the compiler, the runtime, the standard library, the examples and the documentation. You can copy it to other machines and use it there. Such a machine needs the same libraries as for the downloaded version. On Linux it also needs libpng, and its glibc and GCC libraries must be at least as new as those of the machine that compiled VG. The script `.github/linux-package.sh` makes the downloadable version in a container of Ubuntu 18.04 and puts libpng and the GCC libraries into the programs.

## Common problems

| Symptom | Solution |
|---|---|
| CMake reports `LLVM is missing` | Run `cmake -P cmake/llvm.cmake` before configuring the build |
| When you run a program, an error says that `launchers/vulkan` does not exist | Vulkan was not found during the build. Install the Vulkan SDK, then run the last two `cmake` commands again |
| A program reports `Vulkan is missing` or `No Vulkan driver was found` | Install the GPU driver, and on Linux also the Vulkan loader |
| A program reports that the GPU has Vulkan 1.2 or older | Install a newer driver. If the computer has another GPU, select it with `--device` |
| The computer has no GPU that supports Vulkan 1.3 | Run compute programs with `--target native`. On Ubuntu 22.04 or later you can install llvmpipe (package `mesa-vulkan-drivers`) and add `--device llvmpipe` to draw on the CPU |
| There are several GPUs and the wrong one is used | Add `--device` and a part of the name, for example `-- --device RTX` |
