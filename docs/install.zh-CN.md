# 安装

[English](install.md)

下载版支持 x86-64 的 Windows 和 Linux（包括 WSL）。使用 Apple 芯片的 Mac 请看 [macOS 开发预览版](#macos)。可以下载编译好的版本，也可以从源码编译。C++ 工程要[使用 VG 模块](interop.zh-CN.md)时，须从源码编译。Windows 和 Linux 版自带编译纯 VG 所需的链接器，使用显卡时还需要支持 Vulkan 1.3 的驱动。

## 下载

请用压缩包内配套的示例。下载版 v0.3.0 不支持 `main` 分支《潮汐遗迹》用到的 `steady`，运行最新版示例请[从源码编译](#从源码编译)。

从 [v0.3.0 发布页](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.3.0)的 **Assets** 中下载对应系统的编译器压缩包，解压后在 `vg` 文件夹中打开终端。

两个压缩包都包含 [GPT-2](../examples/compute/gpt/README.zh-CN.md)、[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)和[其他 VG 示例](../examples/README.zh-CN.md)。[测试和基准程序](contributing.zh-CN.md#运行测试)需要源码仓库。

| 文件 | 系统 | 还需要 |
|---|---|---|
| [`vg-windows-x64.zip`](https://github.com/Kaiyao-Ge/vg-api/releases/download/v0.3.0/vg-windows-x64.zip) | Windows 10 或更新版本 | 无需额外安装运行库 |
| [`vg-linux-x64.tar.gz`](https://github.com/Kaiyao-Ge/vg-api/releases/download/v0.3.0/vg-linux-x64.tar.gz) | Ubuntu 18.04 或更新版本，或带有 glibc 2.27 或更新版本的其他系统 | 使用显卡时需要 Vulkan 加载库，打开窗口时需要 libX11 |

如果下载的是带有 llvmlite 的旧版，Windows 上还需要 [Microsoft Visual C++ 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)，Linux 上还需要 libstdc++ 和 zlib。

在 Ubuntu 上使用显卡和打开窗口时，安装这些库：

```sh
sudo apt-get install libvulkan1 libx11-6
```

`native` 目标只使用 CPU，在上述系统上都能运行。`vulkan` 目标取决于显卡驱动：

| 系统 | 支持 Vulkan 1.3 的驱动 |
|---|---|
| Windows | 显卡厂商的新版驱动 |
| Ubuntu 22.04 或更新版本 | NVIDIA 驱动 510 或更新版本。AMD 和 Intel 使用 `mesa-vulkan-drivers` 包 |
| Ubuntu 18.04 和 20.04 | NVIDIA 驱动 510 或更新版本。这两个版本的 AMD 和 Intel 驱动不支持 Vulkan 1.3 |

每次发布都在 Ubuntu 18.04、20.04、22.04、24.04 和 26.04 上试运行。22.04 及更新版本还用 llvmpipe 试运行计算和绘制，llvmpipe 在 CPU 上运行 Vulkan。Ubuntu 18.04 和 20.04 上的 NVIDIA 显卡尚未测试。

程序没有代码签名，第一次启动时 Windows 可能显示安全提示。

## 检查安装

Linux 和 macOS 上把 `.\vg` 换成 `./vg`。没有 Vulkan 时只需执行第一条。

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

前两条命令打印 `84`，第一条用 CPU，第二条用显卡。第三条打开窗口，显示光影变化的庭院。按 Esc 退出。

运行 `.\vg --version`，确认输出为 `VG 0.3.0`。自行编译时，可一并记录 `git describe --tags --always` 的输出。

## VS Code

VS Code 扩展可选装。请单独下载 [`vg-language.vsix`](https://github.com/Kaiyao-Ge/vg-api/releases/download/v0.3.0/vg-language.vsix)。Windows 和 Linux 下载版、macOS 源码版共用同一个扩展文件。在 **扩展 → … → 从 VSIX 安装…** 中选中它，无需解压。也可以[从源码打包扩展](editor.zh-CN.md)。

打开你信任的项目文件夹，把 `vg.executable` 设为编译器的绝对路径（Windows 上是 `vg.exe`，Linux 和 macOS 上是 `vg`）。打开 `.vg` 文件后，扩展会自动启动 `vg lsp`，提供诊断、补全和跳转。设置留空或工作区不受信任时，只有语法高亮。

## 从源码编译

Windows 和 Linux 使用以下工具。

| 工具 | 版本 | 用途 |
|---|---|---|
| CMake、Ninja | CMake 3.25 或更新 | 构建 |
| GCC | 13 或更新。Windows 上使用 MinGW-w64 | 编译 VG |
| libpng、zlib | libpng 1.6 | 读写图片 |
| LLVM | 22.1.8，由 CMake 下载 | 生成 CPU 代码 |
| 链接器 | Windows 用 Chromium 的 `lld-link`，Linux 用 mold 3.1.0，由 CMake 下载 | 链接程序库 |
| Vulkan SDK、GLM | Vulkan 1.3 | 只有 `vulkan` 目标需要 |
| X11 头文件 | | 只有 Linux 上的 `vulkan` 目标需要 |

CMake 根据能否找到 `vulkan/vulkan.hpp` 来决定是否构建 Vulkan 启动器。找到该头文件时还需要 GLM，Linux 上还需要 X11 头文件。只构建 CPU 版时，在配置命令中加入 `-DVulkan_INCLUDE_DIR=OFF`。此时仍可用 `vg check FILE --target vulkan --plan` 查看 Vulkan 执行计划。 若曾设为 `OFF`，要重新启用 Vulkan，请在配置时加上 `-UVulkan_INCLUDE_DIR` 以重新查找头文件。

在 Ubuntu 24.04 上安装依赖：

```sh
sudo apt-get install cmake ninja-build g++ libpng-dev \
  libvulkan-dev libglm-dev libx11-dev
```

在 Windows 上安装 [Vulkan SDK](https://vulkan.lunarg.com/)，再安装带有 libpng 的 MinGW-w64，例如 MSYS2 的 UCRT64 环境。

在仓库根目录执行下面的命令。更新已有构建时，保留 `build/` 目录，重新执行全部三条命令即可。

```powershell
cmake -P cmake/llvm.cmake
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
```

第一条命令把 LLVM 和链接器下载到 `build/llvm/22.1.8/`。Windows 使用 NuGet 包 `libLLVM.runtime.win-x64` 中的 `LLVM-C.dll`。Linux 使用 `xtc-llvm-dev` 22.1.8.2 的 wheel 包中的静态库链接生成 `libLLVM.so`。两个平台都无需安装 Python。

编译结果在 `build/vg/`，由根目录的 `vg.cmd` 和 `vg` 启动。[检查安装](#检查安装)中的命令也在根目录执行。只编译了 `native` 目标时，执行其中第一条即可，后两条需要 `vulkan`。

<a id="macos"></a>
### macOS arm64 开发预览版

使用搭载 Apple 芯片、运行 macOS 26 或更新版本的 Mac。安装 Apple Command Line Tools 和 Homebrew。请保留 Command Line Tools，VG 每次构建程序或模块都要通过 `/usr/bin/clang` 调用链接器。

#### 自带 MoltenVK 的本机预览版

在 [`main` 分支](https://github.com/Kaiyao-Ge/vg-api/tree/main)的仓库根目录运行以下命令。[预览版构建脚本](https://github.com/Kaiyao-Ge/vg-api/blob/main/cmake/macos.sh)是 `v0.3.0` 发布后新增的。

```sh
export PATH="/opt/homebrew/bin:$PATH"
brew install cmake ninja libpng glm vulkan-headers molten-vk
sh cmake/macos.sh
cd build/macos/vg
./vg run examples/compute/arrays.vg --target native
./vg run examples/compute/arrays.vg
./vg run examples/graphics/tide/main.vg
```

两个数组示例都打印 `84`，第一个用 CPU，第二个用 GPU。最后一条命令打开[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)，按 Esc 退出。

请在 `build/macos/vg` 中运行 `./vg`。标准库、示例和文档也在这里。脚本将 `libMoltenVK.dylib` 复制到 Vulkan 启动器旁边，无需另装 Vulkan 加载库或设置驱动环境变量。仓库根目录的 `./vg` 调用的是 `build/vg` 中的开发版本。

预览版供本机使用。启用 Hardened Runtime 时，macOS 的库验证可能阻止装载本机生成的程序库。尚未验证 Developer ID 签名、公证和向其他 Mac 分发的流程。

<a id="macos-development"></a>
#### 开发与测试用的构建

只用 CPU 时，在仓库根目录运行以下命令。这组 CMake 命令也适用于 `v0.3.0` 的源码。CMake 会下载 LLVM 22.1.8，默认部署目标为本机系统的主版本，`CMAKE_OSX_DEPLOYMENT_TARGET` 最低为 `26.0`。

```sh
brew install cmake ninja libpng
cmake -P cmake/llvm.cmake
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DVulkan_INCLUDE_DIR=OFF
cmake --build build/cmake --target install
./vg run examples/compute/arrays.vg --target native
./vg run examples/compute/chain.vg --target native
```

第一例应输出 `84`，第二例应输出 `129` 和 `66`。要测试 GPU 和使用验证层，请在同一终端继续执行以下命令，重新配置开发版本，使用 Vulkan 加载库和 MoltenVK。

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

使用 [macOS Vulkan SDK](https://vulkan.lunarg.com/) 时，用 `source` 加载 SDK 的 `setup-env.sh`，将 `Vulkan_INCLUDE_DIR` 改为 `$VULKAN_SDK/include`。如果启动器或 C++ 宿主旁有 `libMoltenVK.dylib`，运行时会优先使用它。要使用验证层，请将该副本移出 `build/vg/launchers` 或宿主目录，再重新构建程序。

### 打包

以下命令适用于 Windows 和 Linux。

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` 包含编译器、运行时、标准库、示例和文档，可以复制到其他机器上使用。打包时会排除 C++ 示例、CMake 工程文件和网站生成脚本。那台机器需要的运行库与下载的版本相同。Linux 上还需要 libpng，并且它的 glibc 和 GCC 运行库不能比编译 VG 的机器旧。脚本 `.github/linux-package.sh` 在 Ubuntu 18.04 的容器中生成供下载的版本，并把 libpng 和 GCC 运行库装进程序。

## 常见问题

| 现象 | 处理 |
|---|---|
| CMake 提示 `LLVM or the linker is missing` | 配置构建前先执行 `cmake -P cmake/llvm.cmake` |
| 运行时提示 `launchers/vulkan` 不存在 | 编译时没有找到 Vulkan。安装 Vulkan SDK 后重新执行最后两条 `cmake` 命令 |
| 程序提示 `Vulkan is missing` 或 `No Vulkan driver was found` | 安装显卡驱动，Linux 上还要安装 Vulkan 加载库 |
| 程序提示显卡只有 Vulkan 1.2 或更旧的版本 | 安装更新的驱动。电脑上有另一块显卡时，用 `--device` 选择它 |
| 电脑上缺少支持 Vulkan 1.3 的显卡 | 用 `--target native` 运行计算程序。Ubuntu 22.04 或更新版本上可以安装 llvmpipe（`mesa-vulkan-drivers` 包），加 `--device llvmpipe` 在 CPU 上绘制 |
| 找到多块显卡，用错了一块 | 加 `--device` 和名称的一部分，例如 `-- --device RTX` |
