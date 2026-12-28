# 安装

[English](install.md)

VG 支持 Windows 和 Linux（包括 WSL），处理器须为 x86-64。可以下载编译好的版本，也可以从源码编译。C++ 工程要[使用 VG 模块](interop.zh-CN.md)时，须从源码编译。安装之后，编写和运行 VG 程序只需要 `vg` 命令，使用显卡时还需要支持 Vulkan 1.3 的驱动。

## 下载

在 [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 页面的 **Assets** 中下载对应系统的编译器压缩包，解压后在 `vg` 文件夹中打开终端。

| 文件 | 系统 | 还需要 |
|---|---|---|
| `vg-windows-x64.zip` | Windows 10 或更新版本 | 无需额外安装运行库 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 或更新版本，或带有 glibc 2.27 或更新版本的其他系统 | 使用显卡时需要 Vulkan 加载库，打开窗口时需要 libX11 |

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

Linux 上把 `.\vg` 写成 `./vg`：

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

前两条命令打印 `84`，第一条用 CPU，第二条用显卡。第三条打开窗口，显示光影变化的庭院。按 Esc 退出。

不带参数运行 `.\vg`，查看帮助中是否列出了 [`check`](cli.zh-CN.md#check)、[`--plan`](cli.zh-CN.md#explain) 和 [`lsp`](editor.zh-CN.md)。如果缺少其中任何一项，可以[从当前源码编译 VG](#从源码编译)。

## VS Code

VS Code 扩展可选装。如果 **Assets** 中有 `vg-language.vsix`，可单独下载。Windows 和 Linux 使用同一个文件。在 **扩展 → … → 从 VSIX 安装…** 中选中它，无需解压。也可以[从源码打包扩展](editor.zh-CN.md)。

打开你信任的项目文件夹，把 `vg.executable` 设为编译器的绝对路径（Windows 上是 `vg.exe`，Linux 上是 `vg`）。打开 `.vg` 文件后，扩展会自动启动 `vg lsp`，提供诊断、补全和跳转。设置留空或工作区不受信任时，只有语法高亮。

## 从源码编译

需要下列工具：

| 工具 | 版本 | 用途 |
|---|---|---|
| CMake、Ninja | CMake 3.25 或更新 | 构建 |
| GCC | 13 或更新。Windows 上使用 MinGW-w64 | 编译 VG |
| libpng、zlib | libpng 1.6 | 读写图片 |
| LLVM | 22.1.8，由 CMake 下载 | 生成 CPU 代码 |
| Vulkan SDK、GLM | Vulkan 1.3 | 只有 `vulkan` 目标需要 |
| X11 头文件 | | 只有 Linux 上的 `vulkan` 目标需要 |

缺少 Vulkan SDK 时，只编译 `native` 目标。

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

第一条命令把 LLVM 下载到 `build/llvm/22.1.8/`。Windows 使用 NuGet 包 `libLLVM.runtime.win-x64` 中的 `LLVM-C.dll`。Linux 使用 `xtc-llvm-dev` 22.1.8.2 的 wheel 包中的静态库链接生成 `libLLVM.so`。两个平台都无需安装 Python。

编译结果在 `build/vg/`，由根目录的 `vg.cmd` 和 `vg` 启动。[检查安装](#检查安装)中的命令也在根目录执行。只编译了 `native` 目标时，执行其中第一条即可，后两条需要 `vulkan`。

### 打包

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` 包含编译器、运行时、标准库、示例和文档，可以复制到其他机器上使用。那台机器需要的运行库与下载的版本相同。Linux 上还需要 libpng，并且它的 glibc 和 GCC 运行库不能比编译 VG 的机器旧。脚本 `.github/linux-package.sh` 在 Ubuntu 18.04 的容器中生成供下载的版本，并把 libpng 和 GCC 运行库装进程序。

## 常见问题

| 现象 | 处理 |
|---|---|
| CMake 提示 `LLVM is missing` | 配置构建前先执行 `cmake -P cmake/llvm.cmake` |
| 运行时提示 `launchers/vulkan` 不存在 | 编译时没有找到 Vulkan。安装 Vulkan SDK 后重新执行最后两条 `cmake` 命令 |
| 程序提示 `Vulkan is missing` 或 `No Vulkan driver was found` | 安装显卡驱动，Linux 上还要安装 Vulkan 加载库 |
| 程序提示显卡只有 Vulkan 1.2 或更旧的版本 | 安装更新的驱动。电脑上有另一块显卡时，用 `--device` 选择它 |
| 电脑上缺少支持 Vulkan 1.3 的显卡 | 用 `--target native` 运行计算程序。Ubuntu 22.04 或更新版本上可以安装 llvmpipe（`mesa-vulkan-drivers` 包），加 `--device llvmpipe` 在 CPU 上绘制 |
| 找到多块显卡，用错了一块 | 加 `--device` 和名称的一部分，例如 `-- --device RTX` |
