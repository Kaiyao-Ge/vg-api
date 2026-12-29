# VG 文档

[English](index.md) · [入门](#入门) · [示例](#运行示例) · [编程](#编程) · [查阅与开发](#查阅与开发)

VG 是一门面向并行计算和图形绘制的实验性语言。`cpu` 函数可以启动 `gpu` 循环，再读取计算结果。VG 负责传输数据，并在需要结果时等待计算完成。

<a id="开始"></a>
## 入门

在 x86-64 的 Windows 或 Linux 上可以直接[安装 VG](install.zh-CN.md)。使用 Apple 芯片的 Mac 请[编译 macOS 开发预览版](install.zh-CN.md#macos)。这份文档对应 `main` 分支，[v0.2.0 下载包](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0)附带该版本的文档。要试用 GPT-2、潮汐遗迹和新的编译优化，请[从源码编译](install.zh-CN.md#从源码编译)。

在解压得到的 `vg` 文件夹或编译过的仓库根目录打开终端。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。下面的命令只用 CPU，运行后会打印 `84`。

```powershell
.\vg run examples/compute/arrays.vg --target native
```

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

去掉 `--target native`，就可以在支持 Vulkan 1.3 的设备上运行 `fill`。两种目标打印的结果相同。

[配置 VS Code](editor.zh-CN.md) 可以获得诊断、补全和跳转功能。也可以直接跟着[教程](tutorial.zh-CN.md)学习怎样更新和绘制粒子。

## 运行示例

可以按主题[浏览示例](../examples/README.zh-CN.md)，也可以选择一个完整项目。

![潮汐遗迹中的光影和水面倒影](../assets/tide.png)

- [字节级 GPT-2](../examples/compute/gpt/README.zh-CN.md) 用文本文件训练模型，再续写文本。
- [潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)展示地形变化怎样影响光照和倒影。
- [流体模拟](../examples/simulation/fluid/README.zh-CN.md)可以录制并回放你用鼠标搅动染料的过程。

<a id="使用"></a>
## 编程

- 阅读[计算](compute.zh-CN.md)，了解怎样读取邻居、归约和筛选。再看[图形](graphics.zh-CN.md)，了解网格如何变成像素。绘制需要 Vulkan，离屏绘制也一样。
- 用 [`vg check`](cli.zh-CN.md#check) 检查文件或目录，根据诊断编号查阅[错误与排查](errors.zh-CN.md)。
- 加上 [`--plan`](cli.zh-CN.md#explain) 查看计划中的读写和派发。[编译过程](process.zh-CN.md)逐步解释它们和源码的关系。
- 了解 VG 何时能调整[矩阵布局](performance.zh-CN.md#跨行读取的矩阵)、[把循环分给多个 CPU 线程](performance.zh-CN.md#native-怎样执行二维循环)或[复用已有结果](performance.zh-CN.md#再次调用时复用结果)。通过[测量](performance.zh-CN.md#测量)确认程序运行时实际做了多少工作。

<a id="查阅"></a>
## 查阅与开发

- 查找[库函数](library.zh-CN.md)、[命令行选项](cli.zh-CN.md)或[语言规范](spec.zh-CN.md)。
- [从 VG 调用 C 和 C++，或在 C++ 工程中使用 VG](interop.zh-CN.md)。
- <a id="开发-vg"></a>了解[编译器和运行时的内部结构](internals.zh-CN.md)，学习[构建、测试和生成文档](contributing.zh-CN.md)。

<a id="当前状态"></a>
语言的语法和规则可能改变。[运行目标对照表](cli.zh-CN.md#目标)列出了哪些程序可以只用 CPU 运行。
