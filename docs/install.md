# Installation

[中文](install.zh-CN.md)

The downloads are for Windows and Linux (including WSL) on x86-64 processors. On Apple silicon, follow the [macOS developer preview instructions](#macos). You can download a compiled version or compile VG from source. A C++ project that [uses VG modules](interop.md) needs VG compiled from source. The Windows and Linux tools include a linker for pure VG programs. Using the GPU also requires a driver that supports Vulkan 1.3.

## Download

On [Releases](https://github.com/Kaiyao-Ge/vg-api/releases), open **Assets** and download the compiler archive for your system. Unpack it and open a terminal in the `vg` folder.

**Choose the matching examples.** The [v0.2.0 archive](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) includes the courtyard and fluid simulation. [Build from `main`](#compiling-from-source) for [GPT-2](../examples/compute/gpt/README.md), [Tidal Ruins](../examples/graphics/tide/README.md), automatic matrix layout selection, loop scheduling and result reuse. Both the tag and the current source report `VG 0.2.0` with `vg --version`. For a source build, record `git describe --tags --always` alongside the version.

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

On Linux and macOS, use `./vg`. Only the first command works without Vulkan.

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

The first two commands print `84`. The first uses the CPU and the second uses the GPU. The third opens a window and shows a courtyard with changing light and shadow. Press Esc to exit.

Run `.\vg` without arguments and look for [`check`](cli.md#check), [`--plan`](cli.md#explain) and [`lsp`](editor.md) in the help. If any are missing, [compile VG from the current source](#compiling-from-source).

## VS Code

The VS Code extension is optional. If **Assets** lists `vg-language.vsix`, download it separately. The same file works with the Windows and Linux downloads and the macOS source build. Choose **Extensions → … → Install from VSIX…** and select it without unpacking it. You can also [build the extension from source](editor.md).

Open a project folder you trust and set `vg.executable` to the absolute path of the compiler (`vg.exe` on Windows or `vg` on Linux or macOS). Open a `.vg` file. The extension starts `vg lsp` automatically for diagnostics, completion and navigation. With the setting empty or the workspace untrusted, only syntax highlighting is available.

## Compiling from source

On Windows and Linux, use the following tools.

| Tool | Version | Purpose |
|---|---|---|
| CMake, Ninja | CMake 3.25 or later | Build |
| GCC | 13 or later. On Windows, use MinGW-w64 | Compile VG |
| libpng, zlib | libpng 1.6 | Read and write pictures |
| LLVM | 22.1.8, downloaded by CMake | Generate CPU code |
| Linker | Chromium’s `lld-link` on Windows, mold 3.1.0 on Linux, downloaded by CMake | Build the program library |
| Vulkan SDK, GLM | Vulkan 1.3 | Only for the `vulkan` target |
| X11 headers | | Only for the `vulkan` target on Linux |

CMake looks for `vulkan/vulkan.hpp` to decide whether to build the Vulkan launcher. If it finds the header, it also needs GLM and, on Linux, X11 headers. For a CPU-only build, add `-DVulkan_INCLUDE_DIR=OFF` to the configuration command. The compiler can still inspect a Vulkan plan with `vg check FILE --target vulkan --plan`. To enable Vulkan again after setting the header path to `OFF`, configure with `-UVulkan_INCLUDE_DIR` to repeat the search.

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

The first command downloads LLVM and the linker to `build/llvm/22.1.8/`. On Windows, VG uses `LLVM-C.dll` from the NuGet package `libLLVM.runtime.win-x64`. On Linux, the build links `libLLVM.so` from the static libraries in the `xtc-llvm-dev` 22.1.8.2 wheel. Neither build requires Python.

The result of the build is in `build/vg/`. `vg.cmd` and `vg` in the root of the repository start it. Run the commands of [Checking the installation](#checking-the-installation) in the root as well. If you compiled only the `native` target, run only the first of them. The other two need `vulkan`.

<a id="macos"></a>
### macOS arm64 developer preview

Build locally on an Apple silicon Mac running macOS 26 or later, with Apple's Command Line Tools and Homebrew. The deployment target defaults to the build Mac's major release. CMake accepts `CMAKE_OSX_DEPLOYMENT_TARGET` values from `26.0` up. CMake downloads LLVM 22.1.8. VG calls Apple's linker through `/usr/bin/clang` when you build a program or module. Keep the developer tools installed. The following commands start in the repository root.

```sh
export PATH="/opt/homebrew/bin:$PATH"
brew install libpng cmake ninja
cmake -P cmake/llvm.cmake
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
./vg run examples/compute/arrays.vg --target native
./vg run examples/compute/chain.vg --target native
```

Expect `84`, then `129` and `66`. On an M5 these examples also ran through Vulkan with MoltenVK.

For GPU development, set up the Vulkan loader and MoltenVK in the same shell. With Homebrew, use the commands below. With the [macOS Vulkan SDK](https://vulkan.lunarg.com/), source its `setup-env.sh` and use `$VULKAN_SDK/include` for `Vulkan_INCLUDE_DIR` instead.

```sh
brew install glm vulkan-headers vulkan-loader molten-vk vulkan-validationlayers spirv-tools
export VK_DRIVER_FILES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
export VK_LAYER_PATH="$(brew --prefix vulkan-validationlayers)/share/vulkan/explicit_layer.d"
export DYLD_LIBRARY_PATH="$(brew --prefix)/lib"
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVulkan_INCLUDE_DIR="$(brew --prefix vulkan-headers)/include" \
  -DGLM_INCLUDE_DIR="$(brew --prefix glm)/include"
cmake --build build/cmake --target install
./vg run examples/compute/arrays.vg -- --device Apple
./vg run examples/graphics/live.vg -- --device Apple --headless --frames 2
```

For local testing without the loader, put the driver next to the Vulkan launcher. The next `vg build` or `vg run` copies it next to the generated Vulkan executable. For a C++ host, place it next to the host executable.

```sh
cp "$(brew --prefix molten-vk)/lib/libMoltenVK.dylib" build/vg/launchers/
```

When this file is present, it takes precedence over the Vulkan loader. To use validation layers again, move this copy out of the launcher folder and rebuild the program.

**Distribution limit.** In the M5 tests, macOS library validation rejected the locally generated, ad hoc signed program library in both a launcher and a C++ host signed with Hardened Runtime. The same examples ran in ordinary development builds. Developer ID signing, notarization and distribution to a clean Mac remain unverified. The packaging instructions below cover Windows and Linux.

### Packaging

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` contains the compiler, the runtime, the standard library, VG examples and Markdown documentation. The package excludes C++ examples, CMake project files and the site generator. You can copy it to other machines and use it there. Such a machine needs the same libraries as for the downloaded version. On Linux it also needs libpng, and its glibc and GCC libraries must be at least as new as those of the machine that compiled VG. The script `.github/linux-package.sh` makes the downloadable version in a container of Ubuntu 18.04 and puts libpng and the GCC libraries into the programs.

## Common problems

| Symptom | Solution |
|---|---|
| CMake reports `LLVM or the linker is missing` | Run `cmake -P cmake/llvm.cmake` before configuring the build |
| When you run a program, an error says that `launchers/vulkan` does not exist | Vulkan was not found during the build. Install the Vulkan SDK, then run the last two `cmake` commands again |
| A program reports `Vulkan is missing` or `No Vulkan driver was found` | Install the GPU driver, and on Linux also the Vulkan loader |
| A program reports that the GPU has Vulkan 1.2 or older | Install a newer driver. If the computer has another GPU, select it with `--device` |
| The computer has no GPU that supports Vulkan 1.3 | Run compute programs with `--target native`. On Ubuntu 22.04 or later you can install llvmpipe (package `mesa-vulkan-drivers`) and add `--device llvmpipe` to draw on the CPU |
| There are several GPUs and the wrong one is used | Add `--device` and a part of the name, for example `-- --device RTX` |
