# VG

VG 是一门实验性编程语言，计算和图形写在同一个程序里。你用 `cpu` 和 `gpu` 写明代码在哪里执行。数组放在哪里、何时传输、怎样同步，由编译器和运行时决定。

`gpu` 函数直接编译成 SPIR-V，通过 Vulkan 在显卡上运行。支持 Windows 和 Linux。

[安装](docs/install.md) · [教程](docs/tutorial.md) · [编译过程](docs/process.md) · [文档](docs/index.md)（[网页版](https://kaiyao-ge.github.io/vg-api/)） · [示例](examples/README.md) · [语言规范](docs/spec.md)

| | | |
|:---:|:---:|:---:|
| <img src="assets/fluid.png" width="270"><br>[二维流体](examples/simulation/fluid/README.md) | <img src="assets/room.png" width="270"><br>[材质、阴影与 96 盏灯](examples/graphics/room/main.vg) | <img src="assets/flow.png" width="270"><br>[水面与一百万个光点](examples/simulation/flow/main.vg) |

更多画面和程序见[示例](examples/README.md)。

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

`twice` 在显卡上运行，`main` 在 CPU 上运行，两者使用同一个 `a`。`&a` 允许函数修改它。程序中没有传输和同步，由 VG 安排。`print` 需要结果，因此 CPU 在这里等待 GPU。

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

每次迭代读到的都是循环开始时的值，因此只写一个数组就够了，不必准备两个数组轮流交换。编译器看到各次迭代互相读取，会为结果另开一份存储。这样省下的是代码，不是显存。流体的压力计算用的是同一种写法，[编译过程](docs/process.md#流体的压力迭代)里可以看到编译器怎样处理它。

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

- **数据是值。** 数组、图像和网格可以赋值、传参和返回，之后互相独立。赋值和传参不复制内容。之后修改其中一个，而另一个仍然存在时，可能需要复制。
- **不写绑定和同步。** 程序中没有描述符、屏障和命令缓冲区。CPU 读取 GPU 的结果时仍要等待，读取的位置和次数由程序决定。
- **计算和绘制的写法相同。** 两者都是 `parallel for`，顶点和像素的计算是普通的 `gpu` 函数。
- **检查错误。** 下标越界、长度不符和两次迭代写同一个元素都报告错误，并指出源码位置。能够证明安全的访问不检查，其余的要在运行时检查，会变慢，见[性能](#性能)。
- **整组运算。** `map`、`filter`、`scan`、`sum` 和 `scatterAdd` 可以组合。筛选结果的长度不取回 CPU，直接决定后续的计算量和实例数量。一部分步骤合并成一次派发，见[合并的规则](docs/performance.md#哪些步骤会合并)。
- **标准库主要用 VG 编写。** 相机、阴影和实例绘制都是可以阅读的 [VG 代码](lib/graphics.vg)。`map`、筛选、归约、扫描、按键累加和光栅化需要编译器支持。
- **可以放进 C++ 工程。** CMake 函数 `vg_add_module` 编译 VG 代码并生成 C++ 接口，也可以从 VG 调用 C 和 C++ 函数。用法见[互相调用](docs/interop.md)。
- **没有显卡也能计算。** 只用标量和数组的计算代码可以不加修改地编译为 CPU 程序，在单个线程上运行。

## 性能

在 RTX 5070 上与手写程序比较。倍数是 VG 的时间除以手写版的时间，小于 1 表示 VG 用时较短。

| 与手写 C++ Vulkan 比较，GPU 时间 | 倍数 | 与手写 CUDA 比较，含提交和等待 | 倍数 |
|---|---:|---|---:|
| [材质与灯光](examples/graphics/room/main.vg) | 1.08 | 二维矩阵乘 | 0.95 |
| [水面与光点](examples/simulation/flow/main.vg) | 0.99 | 二维四邻域 | 1.03 |
| [延迟渲染](examples/graphics/deferred/main.vg) | 1.09 | 扫描 | 1.29 |
| [烟雾与火花](examples/graphics/sparks/main.vg) | 1.02 | 求和并读回 CPU | 2.7 至 3.1 |

- 四个画面程序相邻两帧的间隔是 1.02 至 1.14 倍。
- 手算一维下标的写法不能证明安全，要保留检查：矩阵乘是 2.13 倍，四邻域是 1.74 倍。用二维数组可以避免。
- 求和慢在 CPU 等待结果，不在计算本身。
- 手写版也由本项目编写，源码在 [tests/bench](tests/bench/README.md)。测量日期是 2026 年 12 月 26 日，完整的表格和条件见[性能与存储](docs/performance.md#与手写程序比较)。

## 开始使用

需要 CMake 3.25、Ninja、GCC 13 或更新的版本（Windows 上为 MinGW-w64）、libpng，以及用来取得 LLVM 的 Python 3.10。在显卡上运行还需要 GLM 和 Vulkan SDK 1.3。没有 Vulkan SDK 时只编译 `native` 目标。[安装说明](docs/install.md)列出了各系统的安装方法。下面的命令在 Windows 上使用。Linux 上把 `python` 换成 `python3`，把 `.\vg` 换成 `./vg`。

```powershell
python -m pip install --target build/llvm llvmlite==0.48.0
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --target install
```

运行示例：

```powershell
.\vg run examples/compute/arrays.vg
.\vg run examples/graphics/live.vg
.\vg run examples/simulation/fluid/viewer.vg
```

第一条打印 `84`，后两条打开窗口。只用 VG 写的程序不需要 CMake、C++ 编译器或着色器工具。`.\vg build` 生成的文件夹可以复制到使用相同操作系统的电脑上运行，Linux 上还需要 libpng。

| 目标 | `gpu` 函数在哪里运行 | 需要 |
|---|---|---|
| `vulkan`（默认） | 显卡，支持计算与图形 | 支持 Vulkan 1.3 的驱动 |
| `native` | 单个 CPU 线程，只支持计算 | 无 |

只含 CPU 函数的程序不会启动显卡。

## 文档

| | |
|---|---|
| [教程](docs/tutorial.md) | 九节，八个可以运行的程序 |
| [编译过程](docs/process.md) | 四个程序，看编译器怎样安排存储、派发和绘制 |
| [计算](docs/compute.md)、[图形](docs/graphics.md) | 按主题说明语言的能力 |
| [库参考](docs/library.md) | 每个函数的签名、含义和要求 |
| [与 C 和 C++ 互相调用](docs/interop.md) | 原生函数，C++ 模块 |
| [命令行](docs/cli.md)、[错误与排查](docs/errors.md)、[性能与存储](docs/performance.md) | 日常使用 |
| [语言规范](docs/spec.md) | 每条规则的精确定义 |
| [内部结构](docs/internals.md)、[开发与测试](docs/contributing.md) | 修改 VG 本身 |

安装 Doxygen 并重新执行 `cmake -S . -B build/cmake` 之后，`cmake --build build/cmake --target docs` 把文档生成为带搜索的网页，入口是 `build/docs/index.html`。

## 状态

VG 是实验性项目，语法和规则在正式版之前可能改变。目前的限制：

- GPU 只通过 Vulkan 使用。处理器须为 x86-64，不支持 macOS。
- 没有光线追踪、几何着色器、曲面细分和网格着色器。
- 数值类型只有 32 位的 `int` 和 `float`，以及 `float` 的向量和 4×4 矩阵。
- `native` 目标不并行，不支持图形，`gpu` 函数中也不能使用向量和矩阵。
- 没有编辑器插件、调试器和包管理器。

VG 程序以本机代码运行，请只运行可信的源码。

## 许可证

VG 按 [MIT 许可证](LICENSE)发布。下列内容来自他人，保留各自的许可：

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) 改写自 NVIDIA CUDA Samples。
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) 改写自 Andrej Karpathy 的 micrograd。
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) 移植自 Pavel Dobryakov 的 WebGL Fluid Simulation。
- 构建时使用 llvmlite 附带的 LLVM，它的许可随发布包一起安装。
- `assets/coffee.png` 是 Rachel Michetti 拍摄的照片，取自 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)，以 CC0 发布。
