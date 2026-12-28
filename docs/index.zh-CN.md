# VG 文档

[English](index.md)

VG 是一门实验性编程语言，计算和图形写在同一个程序里。你用 `cpu` 和 `gpu` 写明代码在哪里执行，两种函数共用数组、图像和结构体。数组放在哪里、何时传输、怎样同步，由编译器和运行时决定。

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

`fill` 在显卡上运行，`print` 在 CPU 上读取结果，中间的等待和传输由 VG 处理。

## 开始

- [安装](install.zh-CN.md)：下载或编译 VG，检查安装。
- [安装 VS Code 扩展](editor.zh-CN.md)，连接编译器内置的语言服务器 `vg lsp`。
- [教程](tutorial.zh-CN.md)：从第一个数组到由 GPU 更新和绘制的粒子，九节，八个完整程序。
- [编译过程](process.zh-CN.md)：用四个程序说明编译器怎样安排存储、派发、绘制和等待。
- [示例](../examples/README.zh-CN.md)：按计算、图形和模拟分组。

## 使用

- 用 `vg check` [检查程序](cli.zh-CN.md#check)。传入多个入口文件或一个目录即可逐个检查，无需构建。
- 用 `vg check 文件 --plan` [查看派发计划](cli.zh-CN.md#explain)。JSON 报告列出计划中每次派发的源码位置、数组读写和存储策略。
- [计算](compute.zh-CN.md)：数组、并行循环、整组运算、有效长度。
- [图形](graphics.zh-CN.md)：图像、网格、绘制、深度、混合、实例。
- [性能与存储](performance.zh-CN.md)：编译器的优化、测量方法、与手写程序的比较。
- [与 C 和 C++ 互相调用](interop.zh-CN.md)：调用原生函数，把 VG 用在 C++ 工程中。
- [错误与排查](errors.zh-CN.md)：错误编号、常见原因和改法。

## 查阅

- [库参考](library.zh-CN.md)：全部内建函数和标准库函数。
- [命令行](cli.zh-CN.md)：命令、选项、环境变量、输出文件夹。
- [语言规范](spec.zh-CN.md)：每条规则的精确定义。

## 开发 VG

- [内部结构](internals.zh-CN.md)：编译步骤、运行时、目录。
- [开发与测试](contributing.zh-CN.md)：构建、测试、生成文档、代码约定。

## 当前状态

VG 是实验性语言，语法和规则可能改变。支持 x86-64 的 Windows 和 Linux。[macOS arm64 开发预览版](install.zh-CN.md#macos)需从源码编译。使用显卡时需要支持 Vulkan 1.3 的驱动。`native` 目标在单个 CPU 线程上运行，只支持计算。包管理器和调试器尚未提供。
