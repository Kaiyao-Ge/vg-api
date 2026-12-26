# Installation

[中文](install.zh-CN.md)

VG supports Windows and Linux (including WSL) on x86-64 processors. At present you have to compile it from source once. After that, writing and running VG programs requires only the `vg` command. Using the GPU also requires a driver.

## Required tools

| Tool | Version | Purpose |
|---|---|---|
| CMake, Ninja | CMake 3.25 or later | Build |
| GCC | 13 or later. On Windows, use MinGW-w64 | Compile VG |
| libpng, zlib | libpng 1.6 | Read and write pictures |
| LLVM | 22.1, taken from llvmlite 0.48.0 | Generate CPU code |
| Python and pip | 3.10 or later | Only to obtain LLVM |
| Vulkan SDK, GLM | Vulkan 1.3 | Only for the `vulkan` target |
| X11 headers | | Only for the `vulkan` target on Linux |

Without the Vulkan SDK, only the `native` target is compiled.

Install the dependencies on Ubuntu 24.04:

```sh
sudo apt-get install cmake ninja-build g++ libpng-dev python3-pip \
  libvulkan-dev libglm-dev libx11-dev
```

On Windows, install the [Vulkan SDK](https://vulkan.lunarg.com/), then a MinGW-w64 that includes libpng, for example the UCRT64 environment of MSYS2. Running the compiler also requires the Microsoft Visual C++ runtime (`VCRUNTIME140.dll` and `VCRUNTIME140_1.dll`), because LLVM depends on it. Most Windows installations already have it.

## Compiling

Run these commands in the root of the repository. On Linux, write `python3` instead of `python`:

```powershell
python -m pip install --target build/llvm llvmlite==0.48.0
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
```

The first command downloads llvmlite to `build/llvm/`. VG uses only the LLVM dynamic library in it, not its Python code. The result of the build is in `build/vg/`. `vg.cmd` and `vg` in the root of the repository start it.

## Checking the installation

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

The first two commands print `84`. The first uses the CPU and the second uses the GPU. The third opens a window and shows a courtyard with changing light and shadow. Press Esc to exit. If you compiled only the `native` target, run only the first command. The other two need `vulkan`.

## Packaging

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` contains the compiler, the runtime, the standard library, the examples and the documentation. You can copy it to other machines and use it there. Such a machine needs a driver to use the GPU. Windows also needs the Visual C++ runtime described above, and Linux also needs libpng.

## Common problems

| Symptom | Solution |
|---|---|
| CMake reports `LLVM is missing` | Run the first command (`pip`) before CMake |
| When you run a program, an error says that `launchers/vulkan` does not exist | Vulkan was not found during the build. Install the Vulkan SDK, then run the two `cmake` commands again |
| The computer has no GPU that supports Vulkan 1.3 | Run compute programs with `--target native`. On Linux you can install llvmpipe from Mesa and add `--device llvmpipe` to draw on the CPU |
| There are several GPUs and the wrong one is used | Add `--device` and a part of the name, for example `-- --device RTX` |
