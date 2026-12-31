# VG 文档

[English](index.md) · [入门](#入门) · [示例](#运行示例) · [编程](#编程) · [查阅与开发](#查阅与开发)

VG 是一门面向 CPU 和 GPU 的实验性异构并行编程语言。`cpu` 函数可以调用 `gpu` 函数更新一百万个粒子，再用同一个数组把它们画出来。两步都用 `parallel for` 循环，数据传输和同步由 VG 负责。

<a id="开始"></a>
## 入门

在 x86-64 的 Windows 或 Linux 上可以直接[安装 VG v0.4.0](install.zh-CN.md)。使用 Apple 芯片且运行 macOS 26 或更新版本的 Mac，请[编译开发预览版](install.zh-CN.md#macos)。

使用下载版时，在解压得到的 `vg` 文件夹中打开终端。macOS 预览版使用 `build/macos/vg` 目录，开发构建使用仓库根目录。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

```powershell
.\vg run examples/compute/arrays.vg --target native
```

这条命令在 CPU 上运行 [arrays.vg](../examples/compute/arrays.vg)，打印 `84`。去掉 `--target native`，可以在支持 Vulkan 1.3 的设备上运行同一个示例。选择运行目标时可参考[平台支持与限制](support.zh-CN.md)。

### 写第一个并行循环

把下面的程序保存为 `squares.vg`。每次迭代写一个元素，循环结束后 `main` 读取 12 的平方。

```cpp
Array<int> numbers(1000);

gpu void fill(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] = i * i;
}

cpu void main() {
    fill(&numbers);
    print(numbers[12]);
}
```

```text
144
```

```powershell
.\vg run squares.vg --target native
```

`fill(&numbers)` 中的 `&` 允许 `fill` 修改数组。阅读[编程模型](model.zh-CN.md)，看看迭代读取相邻元素时会得到什么值。接下来可以[配置 VS Code](editor.zh-CN.md)，或直接跟着[教程](tutorial.zh-CN.md)写一个粒子动画。

## 运行示例

可以按主题[浏览示例](../examples/README.zh-CN.md)。有 Vulkan 时，试试下面的[百万粒子模拟](../examples/simulation/flow/main.vg)，按 Esc 退出。

```powershell
.\vg run examples/simulation/flow/main.vg
```

- [字节级 GPT-2](../examples/compute/gpt/README.zh-CN.md) 用文本文件训练模型，再续写文本。
- [潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)展示地形变化怎样影响光照和倒影。
- [流体模拟](../examples/simulation/fluid/README.zh-CN.md)可以录制并回放你用鼠标搅动染料的过程。

![潮汐遗迹中的光影和水面倒影](../assets/tide.png)

<a id="使用"></a>
## 编程

- 阅读[计算](compute.zh-CN.md)，了解怎样读取邻居、归约和筛选。再看[图形](graphics.zh-CN.md)，了解网格如何变成像素。绘制需要 Vulkan，离屏绘制也一样。
- 用 [`vg check`](cli.zh-CN.md#check) 检查文件或目录，根据诊断编号查阅[错误与排查](errors.zh-CN.md)。
- 加上 [`--plan`](cli.zh-CN.md#explain) 查看计划中的读写和派发。[编译过程](process.zh-CN.md)逐步解释它们和源码的关系。
- 在 Vulkan 上[测量一次运行](performance.zh-CN.md#测量)，查看派发次数、传输的字节数和等待 GPU 的调用次数。

<a id="查阅"></a>
## 查阅与开发

- 查找[库函数](library.zh-CN.md)、[命令行选项](cli.zh-CN.md)或[语言规范](spec.zh-CN.md)。
- [从 VG 调用 C 和 C++，或在 C++ 工程中使用 VG](interop.zh-CN.md)。
- <a id="开发-vg"></a>了解[编译器和运行时的内部结构](internals.zh-CN.md)，学习[构建、测试和生成文档](contributing.zh-CN.md)。

<a id="当前状态"></a>
[版本记录](releases.zh-CN.md)列出已经发布的功能，[路线图](roadmap.zh-CN.md)介绍还在考虑的方向。

[GitHub](https://github.com/Kaiyao-Ge/vg-api) · [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) · [Issues](https://github.com/Kaiyao-Ge/vg-api/issues)
