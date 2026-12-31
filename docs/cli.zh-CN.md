# 命令行

[English](cli.md)

`vg` 编译并运行 `.vg` 文件。Windows 的 PowerShell 中写 `.\vg`，Linux、WSL 和 macOS 中写 `./vg`。不带参数运行会显示帮助。

| 命令 | 作用 |
|---|---|
| `vg run 源文件 [选项] [-- 参数]` | 编译并运行。`--` 之后的参数交给程序 |
| `vg build 源文件 [选项]` | 编译成独立程序，打印可执行文件的路径 |
| `vg check 路径... [选项]` | [分别检查各入口及其导入](#check)。可指定一个或多个文件或目录，默认不写文件 |
| `vg lsp` | 启动[语言服务器](editor.zh-CN.md)，通过标准输入输出通信 |
| `vg module 源文件 --export 函数... --out 文件夹` | 生成 C++ 程序可以调用的模块，见[与 C 和 C++ 互相调用](interop.zh-CN.md) |
| `vg emit 源文件 --out 文件夹 [选项]` | 写出编译产物，供查看和测试。源文件写 `-` 时从标准输入读取。[会直接覆盖同名文件](#output) |
| `vg --version` | 打印版本号 |

## 编译选项

| 选项 | 适用于 | 作用 |
|---|---|---|
| `--target 目标` | 全部 | 选择并行循环的[运行目标](#目标)，可选 `vulkan`（默认）或 `native` |
| `--out 文件夹` | `run`、`build`、`module`、`emit` | 输出位置。`run` 和 `build` 默认使用 VG 目录下的 `dist/<目标>/<源文件主名>/` |
| `--native 文件` | `run`、`build`、`check` | 加入实现 `extern cpu` 函数的 C 或 C++ 源文件，可以重复。`check` 逐个检查这些文件，不链接 |
| `--abi` | `emit` | 为源文件及其导入中的每个 `extern cpu` 声明写出 [C 原型和符号列表](interop.zh-CN.md#abi)。不能与 `--export`、`--after`、`--no-fuse` 或 `--reference` 同用 |
| `--dump-plan` | `run`、`build` | 列出每次派发的位置、读写、调度和存储决定 |
| `--export 函数...` | `module`、`emit`、`check` | 可从 C++ 调用的函数 |
| `--json` | `check` | 向标准输出写一份 JSON 报告 |
| `--plan` | `check` | 报告中加入[静态派发计划](#explain)。自动启用 `--json` |
| `--after 位置` | `emit` | 在 `typed`、`access`、`streams`、`logical`、`target` 或 `plan` 后停止，在输出文件夹写入 `位置.ir` |
| `--no-fuse` | `emit` | 不把循环识别为 `map` 运算，也不合并循环和绘制 |
| `--reference` | `emit` | 用库中的顺序定义计算整数求和与扫描，也保留能够证明安全的下标检查 |

<a id="check"></a>
## 检查程序

把入口文件交给 `vg check`，VG 会沿着导入关系检查整个程序。改了共用文件时，可以列出导入它的各个入口，或直接指定所在目录。

```powershell
.\vg check examples/simulation/thermal/main.vg
.\vg check examples/simulation/thermal/main.vg examples/simulation/thermal/viewer.vg --json
.\vg check examples/simulation/thermal
```

`main.vg` 和 `viewer.vg` 都导入 `simulation.vg`，各自定义了不同的 `afterFrame`。VG 分别检查这两个入口。试着在最后一条命令后加上 `--target native`。`main.vg` 能通过，`viewer.vg` 会报 [E0102](errors.zh-CN.md#e0102-目标不支持用到的能力)，指向 `plate.vg` 中用到图形的 `display` 函数。

VG 递归查找目录中含 `cpu` 主函数或顶层并行循环的 `.vg` 文件，也包括未纳入版本控制的文件。跳过 `.git`、`build`、`dist`、`node_modules` 和 `archive` 子目录，按解析后的路径去重。遇到无法判定是否为入口的词法错误也会报告。

检查供 C++ 调用的模块时，在 `--export` 前写源文件，后面列出要检查的导出函数。

```powershell
.\vg check examples/simulation/thermal/plate.vg --target native --export measure advance
```

`check` 与 `build` 共用从源码到派发计划的各步，包括类型、访问和目标检查。它不加载 LLVM，不链接外部定义，不验证打包资源，也不运行程序。每个入口只报首个错误，然后继续检查其他入口。检查失败返回 1，目录里没有入口也算失败。

只有显式指定 `check --native 文件` 才会调用外部编译器。每个入口通过 VG 检查后，VG 生成临时头文件，供编译器检查指定的 C 或 C++ 源文件，随后删除临时头。原生编译器的诊断写到标准错误。`--json` 报告出错的文件和编译器失败信息，不解析编译器输出。`files` 只记录 VG 源文件。

JSON 报告的 `version` 为 1。`ok` 表示在指定的 `requestedTarget` 和 `exports` 下，所有 `entries` 是否通过。每个入口列出 `source`、尝试读取的 `files`、选定的 `target`（失败时为 null）和 `diagnostics`。诊断包含 `code`、`message`、绝对路径 `path`、行号 `line`、起始列 `column` 和不含在范围内的结束列 `endColumn`。行列从 1 开始，列按 Unicode 码点计数。没有对应的源码记号时，范围为空。命令用法错误仍写到标准错误。

<a id="explain"></a>
## 解读派发计划（explain）

用 `vg check 文件 --plan` 可以在构建前查看编译器怎样安排派发。VG 没有单独的 `vg explain` 命令。JSON 报告中，每个通过检查的入口都有一份派发计划 `plan`。下面用 PowerShell 查看[压力迭代示例](../examples/compute/pressure.vg)中第一项的数组版本。

```powershell
$report = .\vg check examples/compute/pressure.vg --plan | ConvertFrom-Json
$report.entries[0].plan[0].versions
```

```text
input output   policy
----- ------   ------
p     vgNext_p overwrite
```

按这一项的 `loops[0].site` 可以找到 `relax` 中的循环。每个格子都要读取相邻格子原来的压力。从 `arrays` 可以看到，循环读取 `p`，把新值写入 `vgNext_p`。循环会写满新数组，所以省去了事先复制旧内容的步骤。

| `policy` | 决定 |
|---|---|
| `overwrite` | 覆盖全部元素，省去整份复制。循环内部仍可能逐项补写旧元素 |
| `preserve` | 派发前复制旧内容 |
| `conditional` | 运行时比较范围，没有覆盖整个数组时才复制 |

为什么 `relax` 出现了两次？`plan[0]` 的 `checks` 包含对 `source[y,x]` 的下标检查，`fast` 的值为 `1`，指向备选的 `plan[1]`。当 `source` 的行数和列数都不小于 `p` 的对应值时，`plan[1]` 的两项 `tests` 都成立，可以省去这次下标检查。每次调用只执行两个方案中的一个。

当返回的记录内含数组时，`entry.demand` 会列出能分析的 CPU 调用。在 [GPT 示例](../examples/compute/gpt/main.vg)中，`nextByte` 读一行 logits，`validate` 读概率。`mayRead` 列出该调用可能用到的字段，`otherReaders` 列出只有其他调用需要的字段。直接读取时还可能列出下标和所在循环。`checkedBatches` 列出调用可达且含检查的批次，包含有条件才选择的方案。`combined` 表示仍保留合并后的需求。不能据此推断实际走了哪条分支，或未读取的行已被省去。

如果一个批次跨行读取矩阵，`turned` 会说明它可以改读的[副本](performance.zh-CN.md#跨行读取的矩阵)：数组、`base`、`step`、`rows`、`columns`、派发前比较的条件，以及 `variant` 给出的读取副本的批次编号。`kept` 列出同样跨行读取、但始终读取原数组的情况和原因。报告列出的是可能的方案，是否制作副本由程序在运行时决定。

加上 `--target native`，可以查看编译器准备怎样在 CPU 上分配同一个循环的工作。

```powershell
$report = .\vg check examples/compute/pressure.vg --target native --plan | ConvertFrom-Json
$report.entries[0].plan[0].schedule
```

这里的 `interior` 表示把内点和边缘分开处理。`swapped` 为假，说明源码中的第二个轴变化最快。其他 native 策略有逐点计算（`pointwise`）和并排计算最多四个相邻输出、保持各自累加次序（`reduction4`）。`guards` 列出候选方案的算术条件。派发范围还须非空，原地写入的数组也须通过别名检查。条件不满足时执行原循环。

在 Vulkan 上，`shader` 表示这一版着色器交换了两个轴。有 `fast` 时也要查看它指向的批次。两种目标下，`original` 都表示保留原循环，原因见 `reason`。`schedule` 为 `null` 表示这个批次没有单独的调度决定。

同一计算可以服务多组实参。`bindings[]` 列出每组已知的 `arguments`、复用条件和是否有间接命令。`reuse` 概述第一组。`conditional region` 允许局部更新，`conditional full` 表示只要有写入就全量更新。`via` 指出生成命令的上游函数。`expand` 是相对原始写入范围向左、向右扩展的元素数，`temporary` 标出调用内的临时值。

如果批次有 `result`，复用取决于输出值携带的记录。`inputs` 比较内容版本和形状，`shapes` 只比较形状与有效长度来源，`scalars` 逐位比较，`outputs` 必须来自同一次完整计算。`binding_rejected` 只解释为何不能采用固定绑定。`reuse_rejected` 则表示没有可用的复用路径。源码位置见 `loops[].site`。

在 `build` 或 `run` 时加上 `--dump-plan` 可以查看文本摘要。运行时设置 `VG_TRACE=1` 可以看到 native 每次实际按行执行时的行数、列数和线程数。要看派发次数、传输量和耗时，见[测量](performance.zh-CN.md#测量)。

## 目标

| 目标 | `gpu` 函数的执行方式 | 需要 |
|---|---|---|
| `vulkan` | 在显卡上计算和绘制 | 支持 Vulkan 1.3 的显卡驱动 |
| `native` | 在 CPU 上执行，不支持图形。`gpu` 函数不能使用向量和矩阵 | 无 |

独立程序的可达代码中没有派发、图像、网格和绘制时，按 `native` 构建。C++ 模块保留所选目标。两种目标的 `cpu` 函数都能使用向量和矩阵。系统要求见[平台支持与限制](support.zh-CN.md)。

## 程序的选项

这些选项写在 `--` 之后，或直接交给编译好的程序：

| 选项 | 作用 |
|---|---|
| `--device 名称` | 选择名称中含有这段文字的 Vulkan 设备，例如 `RTX`、`llvmpipe` |
| `--headless` | 让窗口程序离屏运行。最后一次 `present` 的图像默认写入当前目录的 `preview.png`，程序可用 `previewPath` 修改路径。纯计算程序不会自动生成预览图 |
| `--frames N` | 把 `nextFrame()` 的帧数上限设为正整数 `N`。离屏运行时启动器默认限制为 1 帧 |
| `--size 宽x高` | 设置窗口初始尺寸（默认 960×720）或离屏时程序查询到的尺寸（默认 1440×1080）。显式指定的图像尺寸保持不变 |
| `--storage 策略` | 数组的存储位置，见[性能与存储](performance.zh-CN.md#数组的存储位置) |

`--device`、`--storage` 和 `--headless` 总由启动器处理。使用 `argumentCount()` 或 `argument()` 的程序会收到其他所有参数，包括 `--frames` 和 `--size`，并自行决定默认值。例如[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)用 `--size` 指定内部渲染分辨率，用 `--preview` 指定图片输出路径。

前两条命令使用 Vulkan 绘制。后两条构建热扩散程序并在 CPU 上运行。Linux 和 macOS 上最后一条命令中的可执行文件写作 `./dist/thermal/main`。

```powershell
.\vg run examples/graphics/room/main.vg
.\vg run examples/graphics/room/main.vg -- --headless --frames 30
.\vg build examples/simulation/thermal/main.vg --target native --out dist/thermal
.\dist\thermal\main.exe assets/coffee.png --frames 42
```

<a id="output"></a>
## 输出文件夹

`run` 和 `build` 把程序库放在可执行文件旁边的 `resources/` 中。Windows 上是 `app.dll`，Linux 上是 `app.so`，macOS 上是 `app.dylib`。`module` 把它放在 `vg_module.hpp` 旁边。

这三条命令用 `vg-files.txt` 记录自己管理的文件。再次构建时替换清单中的文件，移除不再需要的旧产物。首次构建请选择新文件夹或空文件夹。

- `run` 和 `build` 用去掉扩展名的源文件名区分程序。两个都叫 `main.vg` 的程序在同一文件夹中会互相替换。所有模块都用 `vg module` 标识，即使名称不同也会互相替换。需要同时保留时，用 `--out` 指定不同的文件夹。
- 文件夹属于另一个程序，或构建会覆盖清单以外的文件时，VG 拒绝写入。请用 `--out` 另选文件夹。
- 构建失败时 VG 会尝试恢复原来的文件。构建被强行终止时，再构建一次即可。

**请给 `emit` 单独指定输出文件夹。** 它直接写入 `--out` 指定的位置，覆盖同名文件，不检查 `vg-files.txt`。完整的 `emit` 会写出 `app.ll` 和程序库。`emit --abi` 和 `emit --after` 都无需 LLVM 和链接器。

### 分发程序

分发程序时复制整个文件夹。可执行文件从旁边的 `resources/` 读取代码。目标机器不用安装 VG，操作系统和处理器架构须与构建环境一致，使用显卡的程序还需要显卡驱动，Linux 上还需要 Vulkan 加载库。Windows 所需的 PNG 和 zlib 动态库已经收集在文件夹中。Linux 上，下载的 VG 已经把 libpng 装进程序，从源码编译的 VG 使用系统的 libpng。

macOS 开发预览版另见[签名和分发限制](install.zh-CN.md#macos)。

## 环境变量

`CC`、`CXX` 和 `VG_REUSE` 在编译 VG 程序前设置。其他变量在运行时生效，直接启动已编译的可执行文件时也可以设置。

只要设置了 `VG_TRACE` 或 `VG_PROFILE`，即使值为 `0` 也会启用。要在下次运行前关闭这两项，在 PowerShell 里执行 `Remove-Item Env:VG_TRACE, Env:VG_PROFILE -ErrorAction SilentlyContinue`，在 POSIX shell 里执行 `unset VG_TRACE VG_PROFILE`。

| 变量 | 作用 |
|---|---|
| `CC`、`CXX` | 编译 `--native` 文件的 C 和 C++ 编译器。需要接受 GCC 的选项，C++ 编译器还要支持 C++20 |
| `VG_REUSE` | 编译时读取。`off` 关闭[跨调用复用](performance.zh-CN.md#再次调用时复用结果)，`whole` 只允许整项复用。两个目标的默认设置 `auto` 都允许局部更新。Vulkan 还可以使用间接派发。`region` 在能证明安全时优先局部更新。更改后须重新构建 |
| `VG_LAYOUT=off` | 循环始终读取原数组，不读取[行列互换的副本](performance.zh-CN.md#跨行读取的矩阵)。测试时可设为 `VG_LAYOUT=force` 降低制作副本的门槛，副本仍须满足内存限制 |
| `VG_LAYOUT_BYTES` | 供 Vulkan 测试使用，按字节限制转置副本的总存储量，只能调低默认的 256 MiB 上限。设为 `0` 时不留副本空间 |
| `VG_TRACE=1` | `vulkan` 打印每次派发使用的数组、依赖的派发，以及行列互换的副本是新建、沿用还是未使用。`native` 对参与调度的循环打印行数、列数和线程数。单次派发（`vg_rows`）还打印每点代价，跨步共用线程组（`vg_steps`）还打印步数。`vg_binding` 和 `vg_result` 显示实际执行、复用或选择间接命令。间接命令的实际工作量可能为零。`vg_slice` 记录选中部分的保存、写回、失效和淘汰。`vg_change` 显示缩小后的直接派发的起始下标和元素数 |
| `VG_THREADS=1` | `native` 只用调用线程执行参与调度的循环。循环变换和向量化仍然生效。只有值恰为 `1` 时才生效。未设置或设为其他值时自动选择，最多 6 个线程，含调用线程 |
| `VG_PROFILE=1` | `vulkan` 在设备支持时间戳时输出 GPU 时间和帧间隔。`native` 把 `peak_pool_bytes` 和 `program_us` 写到标准错误。见[性能与存储](performance.zh-CN.md#测量) |

## 退出码

成功时为 0。VG 错误为 1。除请求 JSON 报告外，诊断写到标准错误。编译器自身的错误为 3，请附上源文件报告。
