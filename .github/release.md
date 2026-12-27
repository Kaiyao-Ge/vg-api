中文说明在英文之后。

VG is an experimental programming language in which compute and graphics are written in the same program. The language is not frozen: its syntax and rules may change in later versions.

This release runs on more systems. The language and the standard library are the same as in 0.1.0.

## Changes

- The Linux version runs on Ubuntu 18.04 and later. Version 0.1.0 needed Ubuntu 24.04.
- The Linux version no longer needs libpng on the system.
- When Vulkan or the GPU driver is missing or too old, the error message says so.

## Download

| File | System |
|---|---|
| `vg-windows-x64.zip` | Windows 10 or later, x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 or later, or another system with glibc 2.27 or later, x86-64 |

Unpack the file and open a terminal in the folder `vg`. On Linux, write `./vg` instead of `.\vg`:

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

The first command prints `84` and uses only the CPU. The second one opens a window and needs a GPU with a driver that supports Vulkan 1.3. The AMD and Intel drivers of Ubuntu 18.04 and 20.04 do not support Vulkan 1.3. [Installation](https://kaiyao-ge.github.io/vg-api/md_docs_2install.html) lists the drivers and libraries that each system needs.

The programs are not signed, so Windows may show a security warning when you start them for the first time.

## Contents

- The `vg` command, which compiles and runs programs for the GPU (`vulkan`) or for one CPU thread (`native`, compute only).
- The standard library, the examples and the [documentation](https://kaiyao-ge.github.io/vg-api/).

## Current limits

- The only numeric types are 32-bit `int` and `float`, and vectors and 4×4 matrices of `float`.
- Ray tracing, geometry shaders, tessellation and mesh shaders are not supported yet.
- There is no editor plugin, debugger or package manager yet.

## 中文

VG 是一门实验性编程语言，计算和图形写在同一个程序里。语言尚未冻结，后续版本可能改变语法和规则。

这个版本支持更多系统。语言和标准库与 0.1.0 相同。

### 改动

- Linux 版可以在 Ubuntu 18.04 及更新版本上运行，0.1.0 需要 Ubuntu 24.04。
- Linux 版不再需要系统中的 libpng。
- 缺少 Vulkan 或显卡驱动，或者驱动太旧时，错误信息会说明原因。

### 下载

| 文件 | 系统 |
|---|---|
| `vg-windows-x64.zip` | Windows 10 或更新版本，x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 或更新版本，或带有 glibc 2.27 或更新版本的其他系统，x86-64 |

解压后在 `vg` 文件夹中打开终端。Linux 上把 `.\vg` 写成 `./vg`：

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

第一条命令只用 CPU，打印 `84`。第二条打开窗口，需要显卡和支持 Vulkan 1.3 的驱动。Ubuntu 18.04 和 20.04 的 AMD 与 Intel 驱动不支持 Vulkan 1.3。各系统需要的驱动和运行库见[安装](https://kaiyao-ge.github.io/vg-api/zh-CN/md_docs_2install.html)。

程序没有代码签名，第一次启动时 Windows 可能显示安全提示。

### 内容

- `vg` 命令，编译并运行程序，目标是显卡（`vulkan`）或单个 CPU 线程（`native`，只支持计算）。
- 标准库、示例和[文档](https://kaiyao-ge.github.io/vg-api/zh-CN/)。

### 目前的限制

- 数值类型只有 32 位的 `int` 和 `float`，以及 `float` 的向量和 4×4 矩阵。
- 光线追踪、几何着色器、曲面细分和网格着色器尚未支持。
- 编辑器插件、调试器和包管理器尚未提供。
