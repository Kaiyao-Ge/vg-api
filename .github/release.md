[中文说明](#中文)

Train a small GPT-2 on the CPU or open a skylight in a flooded voxel ruin. Both examples ship with **VG 0.3.0**, a pre-release of an experimental language for parallel programming across CPUs and GPUs. Language rules may still change.

## Try the new examples

Download a compiler archive from **Assets**. Unpack it and open a terminal in the `vg` folder. On Linux, replace `.\vg` with `./vg`.

| File | Requirements |
|---|---|
| `vg-windows-x64.zip` | Windows 10 or later, x86-64. Windows may warn that the programs are unsigned. |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 or later, or another x86-64 system with glibc 2.27 or later |
| `vg-language.vsix` | Optional extension for VS Code 1.82 or later. Download separately. |

**[Byte-level GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/examples/compute/gpt/README.md)** trains on text, saves checkpoints and generates text. Try one CPU update using the included performance guide as training data. No GPU, Python or extra files are needed.

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

The program prints validation loss before and after the update, then writes `gpt-demo.f32`, replacing any file of that name.

**[Tidal Ruins](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/examples/graphics/tide/README.md)** requires Vulkan 1.3. On Linux, install the Vulkan loader and libX11 as well. Press V to inspect the exposed voxel faces. Left-click to remove a block.

```powershell
.\vg run examples/graphics/tide/main.vg
```

## What the compiler can do

- **Matrix layout.** For loops such as GPT-2’s linear layer, VG can use a transposed copy of the weights so adjacent GPU threads read adjacent values.
- **CPU scheduling.** The `native` target can vectorize eligible two-dimensional loops and distribute rows across CPU threads. Small loops may stay on one thread.
- **Result reuse.** Moving the camera in Tidal Ruins reuses the face list. Editing a block updates nearby candidates on the GPU before filtering the full list again.
- **Unused outputs.** VG can skip storage and writes for some unread arrays and extra render targets while preserving error checks.

Inspect a plan with `.\vg check examples/compute/gpt/main.vg --plan`. The `turned` field for `linear` shows a layout option. The runtime chooses whether to use it. See the [optimization guide](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/performance.md) for the conditions.

## Upgrading and tools

- **Compatibility.** The runtime ABI changed from 17 to 20. Rebuild VG programs, modules and their C++ hosts together. [Hosting VG modules in C++](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/interop.md) requires a source build.
- **Targets.** `vulkan` is the default. `native` supports compute only and excludes vectors and matrices in `gpu` functions. The [macOS developer preview](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/install.md#macos) requires Apple silicon, macOS 26 or later and a source build.
- **VS Code.** Use **Extensions → … → Install from VSIX…**. In a trusted workspace, set `vg.executable` to the compiler’s absolute path. Opening a `.vg` file starts `vg lsp` for diagnostics, completion and navigation.

## 中文

用 CPU 训练一个小型 GPT-2，或在被水淹没的体素遗迹中打开天窗。**VG 0.3.0 预发布版**收录了这两个示例。VG 是一门面向 CPU 和 GPU 的实验性异构并行编程语言，后续版本仍可能调整语法和规则。

### 试用新示例

在 **Assets** 中下载编译器压缩包，解压后在 `vg` 文件夹中打开终端。Linux 上把 `.\vg` 换成 `./vg`。

| 文件 | 系统要求 |
|---|---|
| `vg-windows-x64.zip` | Windows 10 或更新版本，x86-64。程序未经签名，Windows 可能显示安全提示。 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 或更新版本，或其他使用 glibc 2.27 及以上版本的 x86-64 系统 |
| `vg-language.vsix` | 可选扩展，适用于 VS Code 1.82 或更新版本，需单独下载。 |

**[字节级 GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/examples/compute/gpt/README.zh-CN.md)** 支持训练、保存检查点和续写文本。先用包内的英文性能指南作为语料，在 CPU 上训练一步。无需显卡、Python 或其他文件。

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

程序打印这一步前后的验证损失，再写入 `gpt-demo.f32`，已有的同名文件会被替换。

**[潮汐遗迹](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/examples/graphics/tide/README.zh-CN.md)** 需要 Vulkan 1.3。Linux 上还需安装 Vulkan 加载器和 libX11。按 V 查看方块的外露面，单击鼠标左键移除方块。

```powershell
.\vg run examples/graphics/tide/main.vg
```

### 编译器能做什么

- **矩阵布局**　对于 GPT-2 线性层这样的循环，VG 可以使用权重的转置副本，让相邻的 GPU 线程读取相邻元素。
- **CPU 调度**　`native` 目标可以将符合条件的二维循环向量化，并把不同的行分给多个 CPU 线程。小循环可能仍由一个线程执行。
- **结果复用**　在潮汐遗迹中，只移动相机时可以复用外露面列表。编辑方块后，GPU 先更新附近的候选面，再重新筛选整张表。
- **消除无用输出**　对于部分没有后续读取的数组和额外的渲染目标，VG 可以省去存储分配和写入，同时保留错误检查。

运行 `.\vg check examples/compute/gpt/main.vg --plan` 查看执行计划。`linear` 的 `turned` 字段列出备选布局，是否使用由运行时决定。各项优化的适用条件见[性能指南](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/performance.zh-CN.md)。

### 升级与工具

- **兼容性**　运行时 ABI 从 17 升至 20。升级时请一起重新构建 VG 程序、模块和使用模块的 C++ 宿主程序。[在 C++ 中调用 VG 模块](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/interop.zh-CN.md)需要从源码编译 VG。
- **运行目标**　默认目标是 `vulkan`。`native` 只支持计算，`gpu` 函数中不能使用向量和矩阵。[macOS 开发预览版](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/install.zh-CN.md#macos)需要 Apple 芯片和 macOS 26 或更新版本，需从源码编译。
- **VS Code**　在 **扩展 → … → 从 VSIX 安装…** 中选中扩展文件。在受信任的工作区中把 `vg.executable` 设为编译器的绝对路径。打开 `.vg` 文件后，扩展会启动 `vg lsp`，提供诊断、补全和跳转。
