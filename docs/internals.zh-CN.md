# 内部结构

[English](internals.md)

本页面向想要阅读或修改 VG 源码的人。

## 从源码到程序

```text
main.vg ──► 编译器 build/vg/vg ──┬─► app.*        LLVM 生成的 CPU 代码，链接为本机程序库
  lib/*.vg                       ├─► *.spv        计算、顶点和片元着色器模块
                                 ├─► plan.txt     派发顺序、资源读写和版本
                                 └─► globals.bin、meshes.bin
                                          │
预先编译的启动器（含运行时）──────────────┴─► 可执行文件 + resources/
```

- **编译器**（`compiler/`）是 C++20 程序，解析、优化和 SPIR-V 生成都在其中完成。CPU 代码以 LLVM 文本形式交给 LLVM 动态库。
- **运行时**（`runtime/`）预先编译进启动器。它打开程序库，执行派发计划，管理显存、数据版本、同步、窗口和错误。
- **标准库**（`lib/`）主要用 VG 编写，随用户程序一起编译。图像文件、窗口输入和文件读写由少量 C++ 实现。

`vg build` 复制一份启动器，把产物放进旁边的 `resources/`。图中展示的是 Vulkan 程序。构建 `native` 程序时，并行循环与宿主代码一起编译进 `app.*`，无需生成着色器和 Vulkan 计划。

### 装载程序

LLVM 按宿主目标机的数据布局生成位置无关代码，链接器将临时目标文件链接为 `app.dll`、`app.so` 或 `app.dylib`。操作系统负责装载、重定位和异常展开。独立启动器和 C++ 宿主都先检查内部描述符 `vg_program` 的版本和长度，再读取目标、接口和函数表。C++ 宿主在初始化前核对导出函数与可达外部函数的签名。

这些检查用来发现版本和接口不兼容。文件格式由操作系统识别。若程序库截断后仍能装载，访问缺失的数据页时进程可能直接终止。

两个会话可以同时使用同一程序库。生成函数的首参指向当前会话的状态、全局区和函数表。VG 内部函数直接互调，宿主只在装载时绑定一次运行库、标准库和用户函数。出错后宿主重建临时状态，保留已初始化的全局区和绑定。最后一帧及其诊断信息释放后，宿主才关闭程序库。

## 编译的步骤

可以从 [compiler/compile.cpp](https://github.com/Kaiyao-Ge/vg-api/blob/main/compiler/compile.cpp) 的 `compile()` 读起。`vg emit SOURCE --out FOLDER --after PLACE` 在指定步骤完成后停止，写出 `FOLDER/PLACE.ir`。

| 位置 | 这一步完成后 | 主要文件 |
|---|---|---|
| `typed` | 解析源码和导入，确定名称、重载和类型，展开泛型，绑定程序 | `lexer`、`parser`、`calls`、`vgtypes` |
| `access` | `checkProgram` 查找可达代码，推断长度，内联标量表达式，在需要的地方插入 GPU 访问检查 | `logical`、`domains`、`access` |
| `streams` | 展开流操作，合并相容的循环，在安全时去掉无人读取的数组写入和绘制附件 | `streams`、`join`、`elements` |
| `logical` | `share` 准备整数求和与扫描的串行定义，保留共享的数组值，检查绘制和导数 | `logical`、`versions`、`access` |
| `target` | `adapt` 选择目标，绑定符合条件的数组实参，分析结果复用，再绑定标量和长度。Vulkan 还会转发数值、拆分集合运算并规划局部更新 | `targets`、`reuse`、`results`、`domains`、`forward`、`collectives`、`regions` |
| `plan` | `finalize` 将绘制分组，检查并行写入，决定循环的读写版本，展平下标，记录绑定、调度和带条件的备选方案 | `plan`、`versions`、`shapes`、`schedule`、`turns` |

`borrows.cpp` 按声明顺序把组合记录分解为普通字段。CPU 上的数组前缀保留为 `Slice`，`flow.cpp` 跟踪哪些形参会收到它，包括条件表达式和转借。`versions.cpp` 先保留可写实参的坐标，在最后一个实参求值后才解析位置。计算核用局部形状检查下标。Vulkan 用父缓冲做绑定，在展平下标后加元素偏移，native 把起点移到选中位置。`runtime/frames.hpp` 按根数组、剩余维数和起点区分结果，写入使相交的记录失效。

CPU 上的组合记录数组按字段存成列。`ObjectField` 选中一行的一列。保存集合时共享表，第一次修改共享表时复制列，数组内容按原有值语义继续共享。已观察过的数组或选区可以保留前一个版本及相对本地起点的改动范围。`vg_needed` 在缩小循环前核对调用上次使用的版本。查询不消耗这条记录。

`shareValues` 和 `versionLoop` 处理两类问题。`logical` 阶段把数组赋给另一个变量后，两个句柄可以共享同一个值。后续写入时可能需要单独复制一份。到了 `plan` 阶段，`versionLoop` 才决定一次并行循环中的新旧值是否需要分开存放。例如[压力迭代](../examples/compute/pressure.vg)中，每格都要读取邻格在上一轮的压力。

`reuse.cpp` 沿 CPU 调用传递已知的数组绑定。函数保留原来的形参，每组固定绑定各有一个状态。`results.cpp` 对能写满一维数组的简单计算另有一种选择，输出值可以携带输入版本和标量记录。`aot.cpp` 在实参求值和入口检查之后查询记录。`forward.cpp` 把标量改为设备缓冲时，其依赖也改为缓冲中的值版本。

在 Vulkan 上，`regions.cpp` 先沿读取关系推导变化会影响哪些输出，再为需要重建的私有临时值反推读取范围。写入函数一次生成有界数量的间接命令，调用时选择实际的命令缓冲。消费者错过一次写入就全量更新。

`codegen.cpp` 生成的 `plan.txt` 中，计算步骤末尾的 `=N` 表示沿用编号 N 的计算管线。共享条件是步骤类型相同，去掉调试名 `OpName` 后的 SPIR-V 一致。每步仍有自己的资源绑定、依赖和诊断。运行时服务表已变更，原有应用和 C++ 宿主模块需要用配套的工具链重新构建。

`compiler/schedule.cpp` 用展平前保存的原始坐标分析二维循环，选择遍历方向，为 native 按行执行的内核生成检查条件。在 Vulkan 上，它可以调整着色器从调用编号到坐标的映射。可在[派发计划](cli.zh-CN.md#explain)中查看这些决定。

文本先列出类型、源码位置和节点。节点末尾的 `@` 编号指向源码位置。每行以 `plan` 开头的记录描述一个批次。计划中也包含备选批次，因此无法仅凭这些行数推算运行时的派发次数。

完成 `plan` 后，`products()` 安排派发布局。`aot.cpp` 为两个目标生成 `app.ll`。Vulkan 还需要 `spirv.cpp` 生成的着色器模块和上图列出的其他资源。

[`vg check`](cli.zh-CN.md#check) 复用 `vg build` 的编译流程，完成 `plan` 后就停下。`compiler/check.cpp` 中的 `check()` 以 `Place::Plan` 为终点调用 `compile()`，指定 [`--plan`](cli.zh-CN.md#explain) 时把计划写入 JSON 报告。[语言服务器](editor.zh-CN.md)（`compiler/lsp.cpp`）用 `compiler/index.cpp` 中的增量索引响应跳转和补全请求，在后台运行 `check()`，丢弃已经过时的检查结果。

[compiler/ir.hpp](https://github.com/Kaiyao-Ge/vg-api/blob/main/compiler/ir.hpp) 定义六个阶段共用的中间表示。`Program` 最初保存带类型的函数、数组和源码位置。后续阶段逐步写入目标 `target`、复用决定 `reuse`、`results` 和 `reuseRejected`，以及 `plan` 中的批次。每个 `Batch` 还可以记录快速版本、循环调度或转置矩阵副本。

## 设计原则

- 图形和计算的专门功能尽量写在标准库里。`map`、`filter`、`sum`、`max` 和 `scan` 由编译器生成并行代码。`exclusive`、实例绘制、相机和阴影是标准库里的 VG 函数。`scatterAdd` 介于两者之间：循环写在标准库里，编译器按名字识别它，并提供合并重复键的操作。
- 数组是值。复制、就地更新、换用新存储和同步都是编译器与运行时的决定，不影响结果。
- 能证明安全的检查在编译时去掉，其余的留到运行时。
- 错误在结果可见之前报告。

## 运行时

| 文件 | 内容 |
|---|---|
| `device`、`queue`、`frames` | Vulkan 设备、提交、时间线信号、每帧的资源 |
| `arrays` | 数组的分配、复用、版本和 CPU 访问 |
| `images`、`pipelines`、`launch`、`render` | 图像、管线、派发和绘制 |
| `plan.hpp`、`schedule.hpp` | 读取 Vulkan 批次描述，按每次调用的实际资源推导提交之间的依赖 |
| `compute.cpp`、`rows.hpp` | 管理 native 的宿主缓冲池，给工作线程分配连续的行，在相邻两步之间同步 |
| `diagnostics` | 收集 GPU 上的错误并定位到源码 |
| `vk` | 加载 Vulkan 库 |
| `window`、`presenter` | Win32、X11 和 AppKit 窗口、显示、离屏输出 |
| `platform`、`program`、`aot` | 打开程序库，核对描述符，提供运行库服务 |
| `session`、`native` | C++ 模块接口、`extern cpu` 函数的接口 |

`native` 目标的启动器不使用 Vulkan。`vulkan` 目标的启动器在打开显卡时加载它。

## 目录

| 目录 | 内容 |
|---|---|
| `compiler/`、`runtime/`、`lib/` | 编译器、运行时、标准库 |
| `CMakeLists.txt` | 构建 VG，并为 C++ 工程提供 `vg_add_module` |
| `docs/` | 本文档 |
| `editors/vscode/` | 启动 `vg lsp` 的 VS Code 扩展 |
| `examples/` | [示例](../examples/README.zh-CN.md)，分为计算、图形和模拟三组 |
| `tests/` | 测试、参考实现，以及 `bench/` 和 `ports/` 中的对照程序 |
| `assets/` | 示例用的图片和文档的截图 |
| `build/` | 构建结果，不进入版本控制 |
