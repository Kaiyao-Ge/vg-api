# 内部结构

[English](internals.md)

本页面向想要阅读或修改 VG 源码的人。

## 从源码到程序

```text
main.vg ──► 编译器 build/vg/vg ──┬─► app.*        LLVM 生成的 CPU 代码，链接为本机程序库
  lib/*.vg                       ├─► *.spv        每个计算和绘制的 SPIR-V 模块
                                 ├─► plan.txt     派发顺序、资源读写和版本
                                 └─► globals.bin、meshes.bin
                                          │
预先编译的启动器（含运行时）──────────────┴─► 可执行文件 + resources/
```

- **编译器**（`compiler/`）是 C++20 程序，解析、优化和 SPIR-V 生成都在其中完成。CPU 代码以 LLVM 文本形式交给 LLVM 动态库。
- **运行时**（`runtime/`）预先编译进启动器。它打开程序库，执行派发计划，管理显存、数据版本、同步、窗口和错误。
- **标准库**（`lib/`）主要用 VG 编写，随用户程序一起编译。图像文件、窗口输入和文件读写由少量 C++ 实现。

`vg build` 复制一份启动器，把产物放进旁边的 `resources/`。

### 装载程序

LLVM 按宿主目标机的数据布局生成位置无关代码，链接器将临时目标文件链接为 `app.dll`、`app.so` 或 `app.dylib`。操作系统负责装载、重定位和异常展开。独立启动器和 C++ 宿主都先检查内部描述符 `vg_program` 的版本和长度，再读取目标、接口和函数表。C++ 宿主在初始化前核对导出函数与可达外部函数的签名。

这些检查用来发现版本和接口不兼容。文件格式由操作系统识别。若程序库截断后仍能装载，访问缺失的数据页时进程可能直接终止。

两个会话可以同时使用同一程序库。生成函数的首参指向当前会话的状态、全局区和函数表。VG 内部函数直接互调，宿主只在装载时绑定一次运行库、标准库和用户函数。出错后宿主重建临时状态，保留已初始化的全局区和绑定。最后一帧及其诊断信息释放后，宿主才关闭程序库。

## 编译的步骤

`vg emit 源文件 --out 文件夹 --after 位置` 在每一步之后写出程序的文本：

| 位置 | 这一步完成后 | 主要文件 |
|---|---|---|
| `typed` | 名称、重载和类型已经确定，泛型函数已经展开 | `lexer`、`parser`、`calls`、`vgtypes` |
| `access` | 数组形参的读写范围、长度、容量和下标检查已经确定 | `flow`、`borrows`、`access` |
| `streams` | 能够合并的 `map`、`filter` 和循环已经合并 | `streams`、`collectives`、`elements` |
| `logical` | 与目标无关的程序已经完成。所有目标从这里分开 | `domains`、`disjoint`、`versions`、`logical` |
| `target` | 按目标决定存储和标量的传递方式 | `targets`、`reuse`、`regions`、`forward`、`host`、`shapes` |
| `plan` | 派发和绘制的顺序、并行版本、写冲突检查、绑定的版本、循环调度和读取矩阵副本的备选方案已经确定 | `plan`、`schedule`、`turns`、`codegen` |

`elements.cpp` 沿调用关系查找数组和绘制附件的读者。`reuse.cpp` 在拆分扫描之前确定可复用的计算、输入和输出，记录拒绝原因。拆分后，`regions.cpp` 为 Vulkan 生成条件派发和局部更新所需的间接命令。`aot.cpp` 为每份结果维护状态，处理实际执行的 CPU 写入和 GPU 调用。

`compiler/schedule.cpp` 用展平前的坐标分析二维循环，选择遍历方向，为 native 按行执行的内核生成检查条件。在 Vulkan 上，它可以调整着色器从调用编号到坐标的映射。可在[派发计划](cli.zh-CN.md#explain)中查看这些决定。

文本先列出类型、源码位置和节点，然后是程序的各个部分。节点末尾的 `@` 编号指向源码位置。以 `plan` 开头的每一行是一个批次，即一起执行的若干个循环或绘制。

最后 `aot` 写出 CPU 代码，`spirv` 写出着色器。

[`vg check`](cli.zh-CN.md#check) 复用 `vg build` 的编译流程，完成 `plan` 后就停下。`compiler/check.cpp` 中的 `check()` 以 `Place::Plan` 为终点调用 `compile()`，指定 [`--plan`](cli.zh-CN.md#explain) 时把计划写入 JSON 报告。[语言服务器](editor.zh-CN.md)（`compiler/lsp.cpp`）用 `compiler/index.cpp` 中的增量索引响应跳转和补全请求，在后台运行 `check()`，丢弃已经过时的检查结果。

中间表示（`ir.hpp`）只描述带类型的计算，与目标语言、资源槽位和设备无关。计算和图形使用同一种循环表示，区别在于执行域。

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
| `runtime/schedule.hpp`、`plan` | 读取 `plan.txt`，执行其中的步骤 |
| `rows.hpp` | 给 native 线程分配连续的行，在相邻两步之间同步线程 |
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
