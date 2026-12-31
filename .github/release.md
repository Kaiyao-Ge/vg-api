[中文说明](#中文)

In **VG 0.4.0**, you choose which results to keep between calls. When you move the camera in Tidal Ruins, VG can skip both the face search and the lighting calculation. VG is an experimental parallel programming language for CPUs and GPUs. This is a pre-release.

## Try the examples

Download a compiler archive from **Assets**. Unpack it and open a terminal in the `vg` folder. On Linux, replace `.\vg` with `./vg` and use `export VG_PROFILE=1` in place of the PowerShell environment setting.

| File | Requirements |
|---|---|
| `vg-windows-x64.zip` | Windows 10 or later, x86-64. Windows may warn that the programs are unsigned. |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 or later, or another x86-64 system with glibc 2.27 or later |
| `vg-language.vsix` | Optional extension for VS Code 1.82 or later. Download separately. |

**[Byte-level GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/README.md)** trains for one step on the CPU using the included performance guide. This command prints validation loss before and after the update and overwrites `gpt-demo.f32` if it exists.

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

**[Tidal Ruins](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/graphics/tide/README.md)** renders two frames offscreen. This requires Vulkan 1.3 and, on Linux, the Vulkan loader. The last frame replaces any existing `preview.png`.

```powershell
$env:VG_PROFILE = '1'
.\vg run examples/graphics/tide/main.vg -- --headless --frames 2
```

Look for `vg_steady name=surfaceIds requests=2 hits=1` and `vg_steady name=light requests=2 hits=1` on standard error. Both calls ran on the first frame and were skipped on the second.

## What's changed

- **Return values.** Mark a global or CPU local variable [`steady`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.md#steady). For `x = f(...)`, VG can skip the whole call if `x` still holds the last result from `f` and its arguments and global inputs are unchanged. VG still evaluates the arguments and runs calls with side effects. If the marker can never take effect, the compiler issues warning `W0101`.
- **[Records and subarrays](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.md#s5).** Records can nest and hold images or depth buffers. If you define a `Linear` record with weight and bias arrays, a CPU `Array<Linear>` can hold layers of different shapes. CPU code can also borrow a matrix row with `fill(&a[i])`. The row must keep its shape.
- **Storage.** Even without `steady`, assigning a returned array to an existing variable can reuse its storage. The capacity and stride must fit, the variable must own the storage exclusively, and neither arguments nor values read later may refer to it.
- **[Call analysis](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/cli.md#explain).** When a function returns a record containing arrays, `vg check --plan` lists the fields each analyzed CPU call may read under `demand`. The `steady` entries list global inputs found along the call chain and explain why a call must run.

## Upgrading from v0.3.0

**Rebuild VG programs, modules and their [C++ hosts](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/interop.md) together.** The runtime ABI changed from 20 to 26.

- VG no longer automatically reuses results across calls or limits updates to the affected region. Mark the result you want to keep. Tidal Ruins [declares](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/graphics/tide/faces.vg) `steady Array<int> surfaceIds(6*128*64*128);` and requests `surfaceIds = extract();` each frame. A possible GPU write to `world` can force a full recomputation even if no block changed.
- VG no longer creates transposed matrix copies automatically. If you need one, keep it yourself. [GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/gpt.vg) calls `prepare`, which uses [`vgTurn`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/lib/layout.vg) to transpose five groups of weights before training and after each update. Generation prepares them once after loading.
- Passing an image layer by value now checks its index before evaluating the next argument. In `read(m[i],tick())`, an invalid `i` stops the call before `tick()` runs.
- Remove `VG_REUSE`, `VG_LAYOUT` and `VG_LAYOUT_BYTES` from scripts. `--plan` no longer reports `turned`, `kept`, `reuse` or `reuse_rejected`. Each `vg check --json` diagnostic now has a `severity` of `error` or `warning`. Warnings alone leave `ok` true.

## Measured costs

These Windows x64 measurements on an RTX 5070 with Vulkan compare two development builds, `9bb14b4` (automatic) and `8859fac` (explicit). They do **not** compare the v0.3.0 and v0.4.0 releases.

**Tidal Ruins** ran at 640×360 for 64 frames per run. We interleaved four runs of each variant and took the median GPU frame time for each run. The table shows the median of those four values.

| Scene | Automatic | Explicit |
|---|---:|---:|
| Moving the camera | 396 µs | 393.5 µs |
| Editing and undoing | 835.5 µs | 889.5 µs |
| Repeated clicks on empty space | 638 µs | 863.5 µs |

In the last two scenes, the image pool held 52.90 MiB before exit with the automatic version and 90.90 MiB with the explicit version. The application keeps the previous lighting until its replacement is ready, even with `steady` removed.

Both builds trained **GPT-2** with the `main` configuration on the same text, `docs/performance.md` from `9bb14b4`. Over five runs after warm-up, median program time for five updates with validation rose from 93.410 to 94.960 ms. GPU time rose from 38.064 to 41.827 ms, while peak array pool use fell from 64.57 to 57.36 MiB. Generating 12 bytes took 23.728 and 24.324 ms of program time, respectively.

## Targets and tools

- `vulkan` is the default. `native` supports compute only and excludes vectors and matrices in `gpu` functions. The [macOS developer preview](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/install.md#macos) requires Apple silicon, macOS 26 or later and a source build.
- In VS Code, use **Extensions → … → Install from VSIX…**. In a trusted workspace, set `vg.executable` to the compiler’s absolute path to enable diagnostics, completion and navigation.

## 中文

**VG 0.4.0 预发布版**允许你选择哪些结果留给下一次调用。在《潮汐遗迹》中，只移动相机时，查找外露面和计算光照的两次调用都可以跳过。VG 是一门面向 CPU 和 GPU 的实验性并行编程语言。

### 试用示例

在 **Assets** 中下载编译器压缩包，解压后在 `vg` 文件夹中打开终端。Linux 上把 `.\vg` 换成 `./vg`，用 `export VG_PROFILE=1` 设置环境变量。

| 文件 | 系统要求 |
|---|---|
| `vg-windows-x64.zip` | Windows 10 或更新版本，x86-64。程序未经签名，Windows 可能显示安全提示。 |
| `vg-linux-x64.tar.gz` | Ubuntu 18.04 或更新版本，或其他使用 glibc 2.27 及以上版本的 x86-64 系统 |
| `vg-language.vsix` | 可选扩展，适用于 VS Code 1.82 或更新版本，需单独下载。 |

**[字节级 GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/README.zh-CN.md)** 用包内的英文性能指南作为语料，在 CPU 上训练一步。程序打印更新前后的验证损失，再写入 `gpt-demo.f32`，覆盖已有的同名文件。

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

**[潮汐遗迹](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/graphics/tide/README.zh-CN.md)** 离屏绘制两帧，需要 Vulkan 1.3。Linux 上还需安装 Vulkan 加载器。最后一帧写入 `preview.png`，覆盖已有的同名文件。

```powershell
$env:VG_PROFILE = '1'
.\vg run examples/graphics/tide/main.vg -- --headless --frames 2
```

在标准错误输出中查找 `vg_steady name=surfaceIds requests=2 hits=1` 和 `vg_steady name=light requests=2 hits=1`。这两次调用都在第一帧执行，第二帧跳过。

### 新增功能

- **返回值**　给全局变量或 CPU 局部变量加上 [`steady`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.zh-CN.md#steady)。执行 `x = f(...)` 时，如果 `x` 仍保存着 `f` 上次的结果，实参和依赖的全局值也没变，VG 可以跳过整次调用。实参仍会求值，有副作用的调用仍会执行。标记不可能生效时，编译器给出 `W0101` 警告。
- **[记录与子数组](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.zh-CN.md#s5)**　记录可以嵌套，也可以包含图像和深度图。例如，自定义的 `Linear` 记录含权重和偏置数组，CPU 上的 `Array<Linear>` 就能容纳形状不同的层。CPU 代码还可以用 `fill(&a[i])` 借用并修改矩阵的一行，写回时须保持原形状。
- **存储**　即使没有 `steady`，把函数返回的数组赋给已有变量时，也可能沿用目标原有的存储。前提是容量和步长合适，目标独占这份存储，实参和后续还要读取的值都不指向它。
- **[跨函数分析](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/cli.zh-CN.md#explain)**　函数返回的记录含数组时，`vg check --plan` 的 `demand` 列出各处 CPU 调用可能读取的字段，范围限于编译器能分析的调用。`steady` 列出沿调用链找到的全局输入，以及调用不能跳过的原因。

### 从 v0.3.0 升级

**请一起重新编译 VG 程序、模块和调用模块的 [C++ 宿主](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/interop.zh-CN.md)。** 运行时 ABI 从 20 升至 26。

- VG 不再自动跨调用复用结果，也不再将重算范围自动缩小到受影响的区域。请标记希望保留的结果。《潮汐遗迹》[声明](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/graphics/tide/faces.vg) `steady Array<int> surfaceIds(6*128*64*128);`，每帧执行 `surfaceIds = extract();`。只要 GPU 可能写入 `world`，即使最后没有方块改变，也可能重算整张面表。
- VG 不再自动制作矩阵的转置副本。需要时请自行保存。[GPT-2](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/gpt.vg) 的 `prepare` 用 [`vgTurn`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/lib/layout.vg) 转置五组权重。训练开始前和每次更新后各准备一次，生成时只在加载后准备一次。
- 按值传入图像的一层时，VG 会先检查层号，再对下一个实参求值。执行 `read(m[i],tick())` 时，如果 `i` 越界，`tick()` 不会执行。
- 请从脚本中移除 `VG_REUSE`、`VG_LAYOUT` 和 `VG_LAYOUT_BYTES`。`--plan` 不再输出 `turned`、`kept`、`reuse` 和 `reuse_rejected`。`vg check --json` 的每条诊断都增加了 `severity`，取值为 `error` 或 `warning`。只有警告时，`ok` 仍为 `true`。

### 实测开销

以下数据测于 Windows x64、RTX 5070、Vulkan。比较的是 `9bb14b4`（自动）和 `8859fac`（显式）两次开发构建，**不是 v0.3.0 和 v0.4.0 两个发行版**。

**《潮汐遗迹》** 使用 640×360 分辨率，各种写法交错测四轮，每轮 64 帧。先取每轮 GPU 帧耗时的中位数，再取四轮的中位数。

| 场景 | 自动 | 显式 |
|---|---:|---:|
| 移动相机 | 396 µs | 393.5 µs |
| 编辑与撤销 | 835.5 µs | 889.5 µs |
| 连续点击空处 | 638 µs | 863.5 µs |

后两种场景中，退出前图像池持有量从 52.90 MiB 增至 90.90 MiB。新光照算完之前，程序仍要保留旧光照，去掉 `steady` 也一样。

**GPT-2** 在两次构建中都采用 `main` 配置，训练语料取自 `9bb14b4` 的 `docs/performance.md`。预热后测五轮，取中位数。训练五步并验证，程序耗时从 93.410 增至 94.960 ms，GPU 耗时从 38.064 增至 41.827 ms，数组池峰值从 64.57 降至 57.36 MiB。生成 12 字节的程序耗时分别为 23.728 和 24.324 ms。

### 运行目标与工具

- 默认目标是 `vulkan`。`native` 只支持计算，`gpu` 函数中不能使用向量和矩阵。[macOS 开发预览版](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/install.zh-CN.md#macos)需要 Apple 芯片和 macOS 26 或更新版本，需从源码编译。
- 在 VS Code 的 **扩展 → … → 从 VSIX 安装…** 中选中扩展文件。在受信任的工作区中把 `vg.executable` 设为编译器的绝对路径，即可使用诊断、补全和跳转。
