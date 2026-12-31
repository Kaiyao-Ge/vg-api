# 版本记录

[English](releases.md)

运行 `vg --version` 确认编译器版本。编译器和编辑器扩展可以从 [GitHub Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 下载。使用旧版本时，请查阅对应标签下的文档。

## v0.4.0

[完整说明与下载](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.4.0) · [该版本源码](https://github.com/Kaiyao-Ge/vg-api/tree/v0.4.0)

**请一起重新编译程序、模块和调用模块的 C++ 宿主。** 运行时 ABI 从 20 升至 26。

- 给全局变量或 CPU 局部变量加上 [`steady`](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/performance.zh-CN.md#steady)，输入和上次结果都没变时，VG 可以跳过整次调用。标记不可能生效时，编译器给出 `W0101` 警告。
- [CPU 代码](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/docs/spec.zh-CN.md#s5)可以嵌套记录，把含数组字段的记录存入一维数组，也可以用 `&a[i]` 借用并修改矩阵的一行。
- VG 不再自动跨调用复用结果、只更新受影响的区域或制作矩阵转置副本。[GPT-2 示例](https://github.com/Kaiyao-Ge/vg-api/blob/v0.4.0/examples/compute/gpt/gpt.vg)现在自行准备权重的转置副本。

## v0.3.0

[完整说明与下载](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.3.0) · [该版本源码](https://github.com/Kaiyao-Ge/vg-api/tree/v0.3.0)

**请一起重新编译程序、模块和调用模块的 C++ 宿主。** 运行时 ABI 从 17 升至 20。

- 可以训练[字节级 GPT-2](../examples/compute/gpt/README.zh-CN.md)、从存档续训，或编辑[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)中的体素场景。
- 编译器可以在部分显卡上选用矩阵转置副本，把符合条件的循环分给多个 CPU 线程，并复用未发生变化的结果。适用条件和开销见 [v0.3.0 的性能与存储说明](https://github.com/Kaiyao-Ge/vg-api/blob/v0.3.0/docs/performance.zh-CN.md)。
- Windows 和 Linux 安装包包含编译器与示例。Apple 芯片的开发预览版需要[从源码编译](install.zh-CN.md#macos)。

## v0.2.0

[完整说明与下载](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0) · [该版本文档](https://github.com/Kaiyao-Ge/vg-api/tree/v0.2.0/docs)

请重新编译旧版生成的程序和模块。这个版本增加了跨函数循环融合、中间数组消除、多文件检查、VS Code 扩展和 Apple 芯片开发预览版。原生程序库改由操作系统加载。

## 早期版本

[v0.1.1](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.1.1) · [v0.1.0](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.1.0)
