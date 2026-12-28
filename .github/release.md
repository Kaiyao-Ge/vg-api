中文说明在英文之后。

VG is an experimental programming language in which compute and graphics are written in the same program. Its syntax and rules may change in later versions.

## Changes

Use `vg check` to check multiple entry points without building the programs and add `--plan` to see the dispatch plan. The VS Code extension lets you jump between VG and C++.

## Download

| File | System |
|---|---|
| `vg-windows-x64.zip` | Windows 10 or later, x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 or later, or another system with glibc 2.27 or later, x86-64 |
| `vg-language.vsix` | Optional extension for VS Code 1.82 or later on Windows and Linux |

Under **Assets**, download the compiler archive for your system. Unpack it and open a terminal in the `vg` folder. On Linux, write `./vg` instead of `.\vg`.

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

The first command prints `84` and uses only the CPU. The second one opens a window and needs a GPU with a driver that supports Vulkan 1.3. The AMD and Intel drivers of Ubuntu 18.04 and 20.04 do not support Vulkan 1.3. [Installation](https://kaiyao-ge.github.io/vg-api/md_docs_2install.html) lists the drivers and libraries that each system needs.

The programs are not signed, so Windows may show a security warning when you start them for the first time.

## VS Code

Download `vg-language.vsix` separately from **Assets**. Select it in **Extensions → … → Install from VSIX…** without unpacking it, or run this command in the download folder.

```sh
code --install-extension ./vg-language.vsix --force
```

In a trusted workspace, set `vg.executable` to the absolute path of the extracted `vg.exe` or `vg`. Open a `.vg` file to start the compiler's built-in `vg lsp` server for diagnostics, completion and navigation.

## Compiler archive contents

- The `vg` command, which compiles and runs programs for the GPU (`vulkan`) or for one CPU thread (`native`, compute only).
- The standard library, the examples and the [documentation](https://kaiyao-ge.github.io/vg-api/).

## Current limits

- The only numeric types are 32-bit `int` and `float`, and vectors and 4×4 matrices of `float`.
- Ray tracing, geometry shaders, tessellation and mesh shaders are not supported yet.
- There is no debugger or package manager yet.

## 中文

VG 是一门实验性编程语言，计算和图形写在同一个程序里。语言尚未冻结，后续版本可能改变语法和规则。

### 改动

`vg check` 可以一次检查多个入口，无需构建程序，加上 `--plan` 还可以查看派发计划。VS Code 扩展支持在 VG 和 C++ 之间双向跳转。

### 下载

| 文件 | 系统 |
|---|---|
| `vg-windows-x64.zip` | Windows 10 或更新版本，x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 或更新版本，或带有 glibc 2.27 或更新版本的其他系统，x86-64 |
| `vg-language.vsix` | 可选的 VS Code 扩展，适用于 Windows 和 Linux 上的 VS Code 1.82 及以上版本 |

在 **Assets** 中下载对应系统的编译器压缩包，解压后在 `vg` 文件夹中打开终端。Linux 上把 `.\vg` 写成 `./vg`。

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

第一条命令只用 CPU，打印 `84`。第二条打开窗口，需要显卡和支持 Vulkan 1.3 的驱动。Ubuntu 18.04 和 20.04 的 AMD 与 Intel 驱动不支持 Vulkan 1.3。各系统需要的驱动和运行库见[安装](https://kaiyao-ge.github.io/vg-api/zh-CN/md_docs_2install.html)。

程序没有代码签名，第一次启动时 Windows 可能显示安全提示。

### VS Code

从 **Assets** 单独下载 `vg-language.vsix`，无需解压。在 **扩展 → … → 从 VSIX 安装…** 中选中它，或在下载目录中运行以下命令。

```sh
code --install-extension ./vg-language.vsix --force
```

在受信任的工作区中把 `vg.executable` 设为解压后的 `vg.exe` 或 `vg` 的绝对路径。打开 `.vg` 文件，扩展就会启动编译器内置的 `vg lsp`，提供诊断、补全和跳转。

### 编译器压缩包内容

- `vg` 命令，编译并运行程序，目标是显卡（`vulkan`）或单个 CPU 线程（`native`，只支持计算）。
- 标准库、示例和[文档](https://kaiyao-ge.github.io/vg-api/zh-CN/)。

### 目前的限制

- 数值类型只有 32 位的 `int` 和 `float`，以及 `float` 的向量和 4×4 矩阵。
- 光线追踪、几何着色器、曲面细分和网格着色器尚未支持。
- 调试器和包管理器尚未提供。
