# VG

[English](README.md)

VG 是一门实验性编程语言，计算和图形写在同一个程序里。你用 `cpu` 和 `gpu` 写明代码在哪里执行。数组放在哪里、何时传输、怎样同步，由编译器和运行时决定。

默认的目标是 `vulkan`：GPU 上的计算和绘制编译成 SPIR-V，通过 Vulkan 在显卡上运行。不含并行循环和整组运算的 `gpu` 函数也可以由 CPU 代码直接调用，这时在 CPU 上执行。支持 Windows 和 Linux。另有 [Apple 芯片 Mac 开发预览版](docs/install.zh-CN.md#macos)。

[安装](docs/install.zh-CN.md) · [VS Code](docs/editor.zh-CN.md) · [教程](docs/tutorial.zh-CN.md) · [编译过程](docs/process.zh-CN.md) · [文档](docs/index.zh-CN.md)（[网页版](https://kaiyao-ge.github.io/vg-api/zh-CN/)） · [示例](examples/README.zh-CN.md) · [语言规范](docs/spec.zh-CN.md)

| | | |
|:---:|:---:|:---:|
| <img src="assets/fluid.png" width="270"><br>[二维流体](examples/simulation/fluid/README.zh-CN.md) | <img src="assets/room.png" width="270"><br>[材质、阴影与 96 盏灯](examples/graphics/room/main.vg) | <img src="assets/flow.png" width="270"><br>[水面与一百万个光点](examples/simulation/flow/main.vg) |

更多画面和程序见[示例](examples/README.zh-CN.md)。

## 三个短程序

### CPU 和 GPU 使用同一个数组

```cpp
gpu void twice(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] *= 2;
}

cpu void main() {
    Array<int> a(100);
    a[42] = 42;
    twice(&a);
    print(a[42]);
}
```

```text
84
```

`twice` 在显卡上运行，`main` 在 CPU 上运行，两者使用同一个 `a`。`&a` 允许函数修改它。传输和同步由 VG 安排。`print` 需要结果，因此 CPU 在这里等待 GPU。

### 每个元素读取邻居

```cpp
gpu void soften(Array<float>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0 && i + 1 < a.length()) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
}

cpu void main() {
    Array<float> a(5);
    a[2] = 9;
    soften(&a);
    for (int i = 0; i < 5; ++i) print(a[i]);
}
```

```text
0
3
3
3
0
```

一次迭代能读到自己刚写入的内容，看不到其他迭代在本轮的写入。这里的 `a[i-1]` 和 `a[i+1]` 由其他迭代更新，读到的是循环开始时的值，因此程序里只写一个数组。编译器会为结果另开一份存储，占用的显存与自己写两个数组轮流交换相同。流体的压力计算用同样的写法，编译器的处理见[编译过程](docs/process.zh-CN.md#流体的压力迭代)。

### 绘制也是一种循环

```cpp
struct Corner { vec2 at; vec3 color; };
Mesh<Corner> triangle = {
    { vec2( 0.0,-0.7), vec3(0.9,0.3,0.2) }, { vec2(-0.7,0.6), vec3(0.2,0.6,0.4) }, { vec2(0.7,0.6), vec3(0.2,0.4,0.9) }
};

gpu vec4 place(Corner c) { return vec4(c.at, 0, 1); }

gpu void draw(Image<vec4>& picture) {
    parallel for (auto f : rasterize(triangle, place, target(picture))) f.emit(f.color);
}

cpu void main() {
    while (nextFrame()) {
        Image<vec4> picture(480, 640);
        clear(picture, vec4(0.05, 0.05, 0.08, 1));
        draw(&picture);
        present(picture);
    }
}
```

`place` 计算每个顶点的位置，循环对三角形覆盖的每个像素执行一次。`f.color` 是三个顶点的颜色在这个像素处的插值。光栅化由显卡的硬件完成。

## 特点

- **数据是值。** 数组、图像和网格可以赋值、传参和返回，之后互相独立。赋值和传参本身不复制内容，等到修改其中一个时才按需要复制。
- **自动绑定和同步。** 描述符、屏障和命令缓冲区由 VG 处理。CPU 读取 GPU 的结果时会等待，在哪里读、读几次由程序决定。
- **计算和绘制的写法相同。** 两者都是 `parallel for`，顶点和像素的计算是普通的 `gpu` 函数。
- **检查错误。** 下标越界、长度不符和两次迭代写同一个元素都报告错误，并指出源码位置。编译器能证明安全的访问省去检查，其余的在运行时检查，速度会变慢，见[性能](#性能)。
- **整组运算。** `map`、`filter`、`scan`、`sum` 和 `scatterAdd` 可以组合。后续的计算和实例绘制在 GPU 上直接使用筛选结果的长度。一部分步骤合并成一次派发，见[合并的规则](docs/performance.zh-CN.md#哪些步骤会合并)。
- **标准库主要用 VG 编写。** 相机、阴影和实例绘制都用 VG 写成，源码见 [lib/graphics.vg](lib/graphics.vg)。`map`、筛选、归约、扫描、按键累加和光栅化需要编译器支持。
- **可以放进 C++ 工程。** CMake 函数 `vg_add_module` 编译 VG 代码并生成 C++ 接口。VG 程序也可以调用 C 和 C++ 函数。用法见[互相调用](docs/interop.zh-CN.md)。
- **也能在 CPU 上计算。** 只用标量和数组的计算代码可以原样编译为 CPU 程序。部分二维 `parallel for` 循环可以使用多个 CPU 线程。

## 性能

在 RTX 5070 上与手写程序比较。倍数是 VG 的时间除以手写版的时间，小于 1 表示 VG 用时较短。

| 与手写 C++ Vulkan 比较，GPU 时间 | 倍数 | 与手写 CUDA 比较，含提交和等待 | 倍数 |
|---|---:|---|---:|
| [材质与灯光](examples/graphics/room/main.vg) | 1.08 | 二维矩阵乘 | 0.95 |
| [水面与光点](examples/simulation/flow/main.vg) | 0.99 | 二维四邻域 | 1.03 |
| [延迟渲染](examples/graphics/deferred/main.vg) | 1.09 | 扫描 | 1.29 |
| [烟雾与火花](examples/graphics/sparks/main.vg) | 1.02 | 求和并读回 CPU | 2.7 至 3.1 |

- 四个图形程序相邻两帧的间隔是手写版的 1.02 至 1.14 倍。
- 用一维数组手算下标时，编译器证明不了访问安全，要保留检查：矩阵乘是 2.13 倍，四邻域是 1.74 倍。改用二维数组可以省去检查。
- 对 1,048,576 项求和用时 65 至 70 微秒，其中 GPU 计算约 17.5 微秒，其余是提交、同步和读回等开销。
- 手写版由本项目编写，源码在 [tests/bench](tests/bench/README.zh-CN.md)。测量日期是 2026 年 12 月 26 日，完整的表格和条件见[性能与存储](docs/performance.zh-CN.md#与手写程序比较)。

## 开始使用

在 [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 页面展开 **Assets**，Windows 用户下载 `vg-windows-x64.zip`，Linux 用户下载 `vg-linux-x64.tar.gz`。解压后在 `vg` 文件夹中打开终端，运行示例。Linux 上把 `.\vg` 换成 `./vg`。

```powershell
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
.\vg run examples/simulation/fluid/viewer.vg
```

第一条打印 `84`，后两条打开窗口。这三条都使用显卡。电脑上没有支持 Vulkan 1.3 的显卡时，执行第一条并加上 `--target native`。[安装说明](docs/install.zh-CN.md)列出了各系统需要的运行库，以及从源码编译的方法。

编写和运行 VG 程序只需要 `vg` 命令，调用 C 或 C++ 函数时还需要相应的编译器。`.\vg build` 生成的文件夹可以复制到使用相同操作系统的电脑上运行。

| 目标 | `gpu` 函数在哪里运行 | 需要 |
|---|---|---|
| `vulkan`（默认） | 显卡，支持计算与图形 | 支持 Vulkan 1.3 的驱动 |
| `native` | 在 CPU 上运行，只支持计算 | 无 |

只含 CPU 函数的程序按 `native` 构建，不启动显卡。

### 检查程序和查看派发计划

不带参数运行 `.\vg`，查看编译器是否支持 `check`、`--plan` 和 `lsp`。如果缺少其中任何一项，可以[从源码编译 VG](docs/install.zh-CN.md#从源码编译)。

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --plan
```

第一条命令[检查目录里的两个程序](docs/cli.zh-CN.md#check)，分别为 `main.vg` 和 `viewer.vg` 输出 `OK`，无需构建或运行。第二条以 JSON 格式输出[派发计划](docs/cli.zh-CN.md#explain)。在 `relax` 的计划里可以看到，每次迭代都从 `p` 读取上一轮的压力值，把新值写入 `vgNext_p`。

使用 [VS Code](docs/editor.zh-CN.md) 时，如果 **Assets** 中有 `vg-language.vsix`，可单独下载，在 **扩展 → … → 从 VSIX 安装…** 中选中它，无需解压。在受信任的工作区中把 `vg.executable` 设为编译器的绝对路径，扩展就会启动编译器内置的 `vg lsp`，提供诊断、补全和跨文件跳转。

## 文档

| | |
|---|---|
| [教程](docs/tutorial.zh-CN.md) | 九节，八个可以运行的程序 |
| [编译过程](docs/process.zh-CN.md) | 四个程序，看编译器怎样安排存储、派发和绘制 |
| [计算](docs/compute.zh-CN.md)、[图形](docs/graphics.zh-CN.md) | 按主题说明语言的能力 |
| [库参考](docs/library.zh-CN.md) | 每个函数的签名、含义和要求 |
| [与 C 和 C++ 互相调用](docs/interop.zh-CN.md) | 原生函数，C++ 模块 |
| [命令行](docs/cli.zh-CN.md)、[错误与排查](docs/errors.zh-CN.md)、[性能与存储](docs/performance.zh-CN.md) | 日常使用 |
| [语言规范](docs/spec.zh-CN.md) | 每条规则的精确定义 |
| [内部结构](docs/internals.zh-CN.md)、[开发与测试](docs/contributing.zh-CN.md) | 修改 VG 本身 |

安装 Doxygen 并重新执行 `cmake -S . -B build/cmake` 之后，`cmake --build build/cmake --target docs` 把文档生成为带搜索的网页，中文页面的入口是 `build/docs/zh-CN/index.html`。生成时会编译图形示例，因此 VG 要带有 `vulkan` 目标。这一步只编译示例，不需要显卡。

## 状态

VG 是实验性项目，语法和规则在正式版之前可能改变。目前的限制：

- 下载版适用于 x86-64 的 Windows 10 或更新版本及 Linux。供下载的 Linux 版可以在 Ubuntu 18.04 及更新版本上运行。使用 `vulkan` 目标时，显卡须支持 Vulkan 1.3。
- 数值类型只有 32 位的 `int` 和 `float`，以及 `float` 的向量和 4×4 矩阵。
- `native` 目标只支持计算，`gpu` 函数中不能使用向量和矩阵。
- 光线追踪、几何着色器、曲面细分和网格着色器尚未支持。
- 调试器和包管理器尚未提供。

## 许可证

VG 按 [MIT 许可证](LICENSE)发布。下列内容来自他人，保留各自的许可：

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) 改写自 NVIDIA CUDA Samples。
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) 改写自 Andrej Karpathy 的 micrograd。
- [examples/compute/gpt](examples/compute/gpt/LICENSE) 参照 Andrej Karpathy 的 llm.c 编写。
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) 移植自 Pavel Dobryakov 的 WebGL Fluid Simulation。
- Windows 和 Linux 版使用 LLVM 22.1.8 生成 CPU 代码。Windows 使用 LLD 链接，Linux 使用 mold。相关许可在包内的 `llvm/licenses/` 中。
- 编译器压缩包还包含 libpng、zlib 和 Vulkan-Hpp，Windows 版另外包含 MinGW-w64 运行库。它们的许可在包内的 `licenses/` 中。
- `assets/coffee.png` 是 Rachel Michetti 拍摄的照片，取自 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)，以 CC0 发布。
