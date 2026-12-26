# VG

VG 是一门把计算和图形写在同一个程序里的编程语言。`cpu` 函数和 `gpu` 函数在同一个文件中，直接共用数组、图像和结构体。程序描述数据怎样变化，编译器和运行时决定数据放在哪里、何时复制、怎样同步。

VG 有自己的编译器，把 `gpu` 函数直接编译成 SPIR-V，通过 Vulkan 在显卡上运行。支持 Windows 和 Linux。

[安装](docs/install.md) · [教程](docs/tutorial.md) · [文档](docs/index.md) · [示例](examples/README.md) · [语言规范](docs/spec.md)

| | | |
|:---:|:---:|:---:|
| <img src="assets/room.png" width="270"><br>[材质、阴影与 96 盏灯](examples/graphics/room/main.vg) | <img src="assets/deferred.png" width="270"><br>[延迟渲染的城市](examples/graphics/deferred/main.vg) | <img src="assets/flow.png" width="270"><br>[水面与一百万个光点](examples/simulation/flow/main.vg) |
| <img src="assets/sparks.png" width="270"><br>[烟雾与火花](examples/graphics/sparks/main.vg) | <img src="assets/fluid.png" width="270"><br>[二维流体](examples/simulation/fluid/README.md) | <img src="assets/reflections.png" width="270"><br>[屏幕空间反射](examples/graphics/reflections.vg) |
| <img src="assets/fog.png" width="270"><br>[级联阴影与体积雾](examples/graphics/gbuffer.vg) | <img src="assets/soft-shadows.png" width="270"><br>[软阴影](examples/graphics/soft-shadows.vg) | <img src="assets/courtyard.png" width="270"><br>[庭院](examples/graphics/live.vg) |

## 一个完整的程序

下面的程序在显卡上模拟热量扩散，再把温度画成图像：

```cpp
gpu void spread(Array<float,2>& heat, vec2 burner) {
    int h = heat.length(0);
    int w = heat.length(1);
    parallel for (int y, int x : range(h, w)) {
        if (y > 0 && y+1 < h && x > 0 && x+1 < w)
            heat[y,x] = 0.249 * (heat[y-1,x] + heat[y+1,x] + heat[y,x-1] + heat[y,x+1]);
        if (distance(vec2(x, y), burner) < 6) heat[y,x] = 1;
    }
}

gpu void paint(Array<float,2> heat, Image<vec4>& picture) {
    parallel for (int y, int x : range(picture.length(0), picture.length(1)))
        picture[y,x] = vec4(sqrt(heat[y,x]) * vec3(1.6, 0.5, 0.15) + pow(heat[y,x], 3) * vec3(0, 0.6, 1), 1);
}

cpu void main() {
    Array<float,2> heat(270, 480);
    Image<vec4> picture(270, 480);
    while (nextFrame()) {
        for (int i = 0; i < 8; ++i)
            spread(&heat, vec2(240 + 170*sin(1.3*seconds()), 135 + 90*sin(2.6*seconds())));
        paint(heat, &picture);
        present(picture);
    }
}
```

<img src="assets/trail.png" width="480">

- `heat` 是普通的二维数组。`spread` 直接在原数组上更新，每次迭代读到的都是循环开始时的值，不需要手动准备两份缓冲区轮流交换。
- `spread` 写入 `heat`，`paint` 读取它。先后顺序和同步由读写关系得出，数据一直留在显存中。
- 下标越界、长度不符和两次迭代写同一个元素都会报告错误，并指出源码位置。能够证明安全的访问不检查。

把它保存为 `trail.vg`，用 `.\vg run trail.vg` 运行。

## 特点

- **数据是值。** 数组、图像和网格可以赋值、传参和返回，赋值后互相独立。编译器只在旧内容还有用时才复制。
- **没有绑定和同步代码。** 不需要描述符、屏障、命令缓冲区和资源状态。
- **一种循环。** 计算、图像处理和绘制都写成 `parallel for`。顶点和像素计算是普通的 `gpu` 函数。
- **整组运算。** `map`、`filter`、`scan`、`sum` 和按键累加可以组合，编译器把能合并的步骤合成一次派发。筛选结果的长度留在 GPU 上，直接决定后续的计算量和绘制数量。
- **标准库用 VG 编写。** 相机、阴影、实例绘制、按键累加都是可以阅读的 VG 代码，编译器中没有它们的特例。
- **可以放进 C++ 工程。** 一行 CMake 生成类型安全的接口，也可以从 VG 调用 C 和 C++ 函数。
- **没有显卡也能计算。** 只用标量和数组的计算代码可以不加修改地编译为 CPU 程序。

## 性能

在 RTX 5070 和 AMD 核显上，四个画面程序的 GPU 时间是手写 C++ Vulkan 版本的 0.87 至 1.10 倍，相邻两帧的间隔是 0.89 至 1.19 倍，代码少 29% 至 55%。

与手写 CUDA 相比，二维矩阵乘、二维四邻域和数组更新的时间是 0.95 至 1.03 倍。扫描是 1.30 倍。求和并读回结果是 2.8 至 3.2 倍，主要是 CPU 等待的时间。

这些数字测于 2026 年 12 月 24 日。完整的表格和条件见[性能与存储](docs/performance.md#与手写程序比较)。

## 开始使用

需要 CMake 3.25 和 GCC 13 或更新的版本（Windows 上为 MinGW-w64）、Ninja、Python 3.10、libpng、GLM 和 Vulkan SDK 1.3。[安装说明](docs/install.md)列出了各系统的安装方法。下面的命令在 Windows 上使用。Linux 上把 `python` 换成 `python3`，把 `.\vg` 换成 `./vg`。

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

第一条打印 `84`，后两条打开窗口。用户的程序不需要 CMake、C++ 编译器或着色器工具。`.\vg build` 生成的文件夹可以直接复制给别人运行。

| 目标 | `gpu` 函数在哪里运行 | 需要 |
|---|---|---|
| `vulkan`（默认） | 显卡，支持计算与图形 | 支持 Vulkan 1.3 的驱动 |
| `native` | 单个 CPU 线程，只支持计算 | 无 |

只含 CPU 函数的程序不会启动显卡。

## 文档

| | |
|---|---|
| [教程](docs/tutorial.md) | 九节，八个可以运行的程序 |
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
