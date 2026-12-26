中文说明在英文之后。

This is the first release of VG, an experimental programming language in which compute and graphics are written in the same program. The language is not frozen: its syntax and rules may change in later versions.

## Download

| File | System |
|---|---|
| `vg-windows-x64.zip` | Windows, x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 24.04 or a system with glibc 2.38 and GCC 13.2 libraries or later, x86-64 |

Unpack the file and open a terminal in the folder `vg`. On Linux, write `./vg` instead of `.\vg`:

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

The first command prints `84` and uses only the CPU. The second one opens a window and needs a GPU with a driver that supports Vulkan 1.3. [Installation](https://kaiyao-ge.github.io/vg-api/md_docs_2install.html) lists the other libraries that each system needs.

The programs are not signed, so Windows may show a security warning when you start them for the first time.

## Contents

- The `vg` command, which compiles and runs programs for the GPU (`vulkan`) or for one CPU thread (`native`, compute only).
- The standard library, the examples and the [documentation](https://kaiyao-ge.github.io/vg-api/).

## Current limits

- The only numeric types are 32-bit `int` and `float`, and vectors and 4×4 matrices of `float`.
- Ray tracing, geometry shaders, tessellation and mesh shaders are not supported yet.
- There is no editor plugin, debugger or package manager yet.

## 中文

这是 VG 的第一个发布版。VG 是一门实验性编程语言，计算和图形写在同一个程序里。语言尚未冻结，后续版本可能改变语法和规则。

### 下载

| 文件 | 系统 |
|---|---|
| `vg-windows-x64.zip` | Windows，x86-64 |
| `vg-linux-x64.tar.gz` | Ubuntu 24.04，或带有 glibc 2.38、GCC 13.2 运行库或更新版本的系统，x86-64 |

解压后在 `vg` 文件夹中打开终端。Linux 上把 `.\vg` 写成 `./vg`：

```powershell
.\vg run examples/compute/arrays.vg --target native
.\vg run examples/graphics/live.vg
```

第一条命令只用 CPU，打印 `84`。第二条打开窗口，需要显卡和支持 Vulkan 1.3 的驱动。各系统还需要的运行库见[安装](https://kaiyao-ge.github.io/vg-api/zh-CN/md_docs_2install.html)。

程序没有代码签名，第一次启动时 Windows 可能显示安全提示。

### 内容

- `vg` 命令，编译并运行程序，目标是显卡（`vulkan`）或单个 CPU 线程（`native`，只支持计算）。
- 标准库、示例和[文档](https://kaiyao-ge.github.io/vg-api/zh-CN/)。

### 目前的限制

- 数值类型只有 32 位的 `int` 和 `float`，以及 `float` 的向量和 4×4 矩阵。
- 光线追踪、几何着色器、曲面细分和网格着色器尚未支持。
- 编辑器插件、调试器和包管理器尚未提供。
