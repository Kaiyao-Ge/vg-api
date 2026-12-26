# VG 文档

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

这里没有缓冲区、描述符、着色器文件和同步命令。`fill` 在显卡上运行，`print` 在 CPU 上读取结果，等待和传输由 VG 处理。

## 开始

- [安装](install.md)：准备工具，编译 VG，检查安装。
- [教程](tutorial.md)：从第一个数组到由 GPU 更新和绘制的粒子，九节，八个完整程序。
- [编译过程](process.md)：用四个程序说明编译器怎样安排存储、派发、绘制和等待。
- [示例](../examples/README.md)：按计算、图形和模拟分组。

## 使用

- [计算](compute.md)：数组、并行循环、整组运算、有效长度。
- [图形](graphics.md)：图像、网格、绘制、深度、混合、实例。
- [性能与存储](performance.md)：编译器做了什么，怎样测量，与手写程序的比较。
- [与 C 和 C++ 互相调用](interop.md)：调用原生函数，把 VG 用在 C++ 工程中。
- [错误与排查](errors.md)：错误编号、常见原因和改法。

## 查阅

- [库参考](library.md)：全部内建函数和标准库函数。
- [命令行](cli.md)：命令、选项、环境变量、输出文件夹。
- [语言规范](spec.md)：每条规则的精确定义。

## 开发 VG

- [内部结构](internals.md)：编译步骤、运行时、目录。
- [开发与测试](contributing.md)：构建、测试、生成文档、代码约定。

## 当前状态

VG 是实验性语言，语法和规则可能改变。支持 Windows 和 Linux，x86-64。GPU 只通过 Vulkan 1.3 使用。`native` 目标在单个 CPU 线程上执行计算，不支持图形。目前没有包管理器、调试器和编辑器插件。
