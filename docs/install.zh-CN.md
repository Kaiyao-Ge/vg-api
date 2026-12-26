# 安装

[English](install.md)

VG 支持 Windows 和 Linux（包括 WSL），处理器须为 x86-64。目前需要从源码编译一次。编译好之后，编写和运行 VG 程序只需要 `vg` 命令，使用显卡时还需要驱动。

## 需要的工具

| 工具 | 版本 | 用途 |
|---|---|---|
| CMake、Ninja | CMake 3.25 或更新 | 构建 |
| GCC | 13 或更新。Windows 上使用 MinGW-w64 | 编译 VG |
| libpng、zlib | libpng 1.6 | 读写图片 |
| LLVM | 22.1，取自 llvmlite 0.48.0 | 生成 CPU 代码 |
| Python 和 pip | 3.10 或更新 | 只用来取得 LLVM |
| Vulkan SDK、GLM | Vulkan 1.3 | 只有 `vulkan` 目标需要 |
| X11 头文件 | | 只有 Linux 上的 `vulkan` 目标需要 |

缺少 Vulkan SDK 时，只编译 `native` 目标。

在 Ubuntu 24.04 上安装依赖：

```sh
sudo apt-get install cmake ninja-build g++ libpng-dev python3-pip \
  libvulkan-dev libglm-dev libx11-dev
```

在 Windows 上安装 [Vulkan SDK](https://vulkan.lunarg.com/)，再安装带有 libpng 的 MinGW-w64，例如 MSYS2 的 UCRT64 环境。运行编译器还需要 Microsoft Visual C++ 运行库（`VCRUNTIME140.dll` 和 `VCRUNTIME140_1.dll`），LLVM 依赖它。多数 Windows 已经带有。

## 编译

在仓库根目录执行。Linux 上把 `python` 写成 `python3`：

```powershell
python -m pip install --target build/llvm llvmlite==0.48.0
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
```

第一条命令把 llvmlite 下载到 `build/llvm/`。VG 只使用其中的 LLVM 动态库，不使用它的 Python 代码。编译结果在 `build/vg/`，由根目录的 `vg.cmd` 和 `vg` 启动。

## 检查安装

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
```

前两条命令打印 `84`，第一条用 CPU，第二条用显卡。第三条打开窗口，显示光影变化的庭院。按 Esc 退出。只编译了 `native` 目标时，执行第一条即可，后两条需要 `vulkan`。

## 打包

```powershell
cmake --install build/cmake --prefix dist
cmake --install build/cmake --prefix dist --component package
```

`dist/vg/` 包含编译器、运行时、标准库、示例和文档，可以复制到其他机器上使用。那台机器使用显卡时需要驱动。Windows 上还需要上述 Visual C++ 运行库，Linux 上还需要 libpng。

## 常见问题

| 现象 | 处理 |
|---|---|
| CMake 提示 `LLVM is missing` | 先执行第一条 `pip` 命令 |
| 运行时提示 `launchers/vulkan` 不存在 | 编译时没有找到 Vulkan。安装 Vulkan SDK 后重新执行两条 `cmake` 命令 |
| 电脑上缺少支持 Vulkan 1.3 的显卡 | 用 `--target native` 运行计算程序。Linux 上可以安装 Mesa 的 llvmpipe，加 `--device llvmpipe` 在 CPU 上绘制 |
| 找到多块显卡，用错了一块 | 加 `--device` 和名称的一部分，例如 `-- --device RTX` |
