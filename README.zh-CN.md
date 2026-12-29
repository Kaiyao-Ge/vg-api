# VG

[English](README.md) · [安装](docs/install.zh-CN.md) · [教程](docs/tutorial.zh-CN.md) · [示例](examples/README.zh-CN.md) · [VS Code](docs/editor.zh-CN.md) · [在线文档](https://kaiyao-ge.github.io/vg-api/zh-CN/)

VG 是一门面向并行计算和图形绘制的实验性语言。你可以在同一个程序里模拟流体，再把它画出来。计算和绘制都用 `gpu` 函数里的 `parallel for` 循环来写，由 `cpu` 代码调用。内存分配、数据传输和同步由 VG 处理。

**没有显卡也能试。** [下载 VG](https://github.com/Kaiyao-Ge/vg-api/releases) 的 Windows 或 Linux x86-64 版，解压后在 `vg` 文件夹中运行下面的命令。Linux 上把 `.\vg` 换成 `./vg`。使用 Apple 芯片的 Mac 请先[编译 macOS 预览版](docs/install.zh-CN.md#macos)，再在仓库根目录运行 `./vg`。

```powershell
.\vg run examples/compute/arrays.vg --target native
```

程序会打印 `84`。如果显卡驱动支持 Vulkan 1.3，去掉 `--target native` 就能在 GPU 上运行同一段计算。

![潮汐遗迹中的断环与水中倒影](./assets/tide.png)

在 `main` 分支的[潮汐遗迹](examples/graphics/tide/README.zh-CN.md)里拆掉天窗上的方块，阳光立刻照到祭台上。等碎石落进水里，涟漪才一圈圈散开。

## 接下来可以试什么

[v0.2.0 下载包](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0)中有[庭院](examples/graphics/live.vg)和[流体模拟](examples/simulation/fluid/README.zh-CN.md)。两个程序都需要 Vulkan，运行后会打开窗口，按 Esc 退出。

```powershell
.\vg run examples/graphics/live.vg
.\vg run examples/simulation/fluid/viewer.vg
```

**源码版**　[从 `main` 编译 VG](docs/install.zh-CN.md#从源码编译) 后，就可以试用潮汐遗迹、[字节级 GPT-2](examples/compute/gpt/README.zh-CN.md) 和下文介绍的编译优化。下面的命令在仓库根目录运行，第一条需要 Vulkan。

```powershell
.\vg run examples/graphics/tide/main.vg
.\vg check examples/compute/gpt/main.vg --target native
```

第一条命令打开潮汐遗迹，按 V 可以查看体素的外露面。第二条命令只检查 GPT 程序，不启动训练。可以先[用 CPU 训练一步](examples/README.zh-CN.md#完整项目)，也可以用 GPU 训练，再[对照 PyTorch 和 llm.c 的结果](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.zh-CN.md)。

## 三个短程序

### CPU 和 GPU 共用数组

第一条命令运行的 [arrays.vg](examples/compute/arrays.vg) 只有几行。

```cpp
Array<float> a(1024);
Array<float> b(1024);

gpu float twice(float x) { return x * 2; }

gpu void compute() { b = map(a, twice); }

cpu void main() {
    a[0] = 42;
    compute();
    print(b[0]);
}
```

```text
84
```

`map` 对 `a` 的每个元素调用一次 `twice`。使用默认的 `vulkan` 目标时，GPU 计算 `b`，CPU 读取 `b[0]` 时等待结果。换成 `native`，两部分都在 CPU 上运行。

### 读取邻居的值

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

每次迭代能读到自己刚写入的值，读取邻居时则看到循环开始时的值。因此中间三个元素计算平均值时都用到了原来的 `9`。VG 把新旧值分开存放。[流体的压力迭代](docs/process.zh-CN.md#流体的压力迭代)在二维网格上用的也是这条规则。

### 画一个三角形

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

`place` 计算每个顶点的位置，GPU 负责光栅化。循环处理每个片元时，`f.color` 是顶点颜色的插值，`f.emit` 把颜色写入图像。这个程序需要 Vulkan。

## 查看编译器的决定

可以[检查目录下的各个入口](docs/cli.zh-CN.md#check)，也可以查看某个程序的[派发计划](docs/cli.zh-CN.md#explain)。两条命令都不会运行程序。

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --target native --plan
```

第一条命令分别检查 `main.vg` 和 `viewer.vg`。在第二条命令输出的 JSON 里找到 `relax`，可以看到循环读取 `p`，写入 `vgNext_p`。在 `main` 分支上，`interior` 调度把边界与内部的计算分开。

- **[循环调度](docs/performance.zh-CN.md#native-怎样执行二维循环)**　对于部分二维循环，CPU 可以一次计算几个相邻的结果，也可以把不同的行分给多个线程。
- **[矩阵布局](docs/performance.zh-CN.md#跨行读取的矩阵)**　在 Vulkan 上，VG 可以使用矩阵的转置副本，让相邻的 GPU 线程读取相邻的元素。何时建立副本由运行时决定。
- **[结果复用](docs/performance.zh-CN.md#再次调用时复用结果)**　潮汐遗迹每帧都请求体素的外露面列表。只要网格没变，VG 就可以沿用这份列表。对于另一些循环，VG 可以只重算受修改影响的区域。

[编译过程](docs/process.zh-CN.md)用实际程序解释这些决定。要测量自己构建的版本，可以照着[性能对照](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.zh-CN.md)操作。[与 CUDA 和 C++ Vulkan 的对照数据](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.zh-CN.md)只反映当时测试的版本和机器。

## 使用 VG

- 安装 [VS Code 扩展 `vg-language.vsix`](docs/editor.zh-CN.md)，在受信任的工作区中把 `vg.executable` 设为编译器的绝对路径。扩展会启动 `vg lsp`，提供诊断、补全和跳转。
- 从[教程](docs/tutorial.zh-CN.md)入门，按主题了解[计算](docs/compute.zh-CN.md)和[图形](docs/graphics.zh-CN.md)，或查阅[库函数](docs/library.zh-CN.md)和[错误说明](docs/errors.zh-CN.md)。
- 用 [`vg build`](docs/cli.zh-CN.md) 生成独立程序。在 C++ 工程里调用 VG 时，可以用 [`vg_add_module`](docs/interop.zh-CN.md) 生成 C++ 接口。VG 也能调用 C 和 C++ 函数。
- [文档目录](docs/index.zh-CN.md)还收录了[语言规范](docs/spec.zh-CN.md)、[内部结构](docs/internals.zh-CN.md)和[开发与测试](docs/contributing.zh-CN.md)。

## 状态

VG 的语法和规则可能改变。Windows 和 Linux 版要求 x86-64 处理器。[macOS 开发预览版](docs/install.zh-CN.md#macos)需要 Apple 芯片和 macOS 26 或更新版本。

`native` 目标只支持计算，`gpu` 函数中不能使用向量和矩阵。`vulkan` 目标支持计算和光栅图形。VG 提供 32 位的 `int` 和 `float`、浮点向量和 4×4 浮点矩阵。目前还没有调试器和包管理器。

## 许可证

VG 按 [MIT 许可证](LICENSE)发布。以下部分保留各自的许可。

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) 改写自 NVIDIA CUDA Samples。
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) 改写自 Andrej Karpathy 的 micrograd。
- [examples/compute/gpt](examples/compute/gpt/LICENSE) 参照 Andrej Karpathy 的 llm.c 编写。
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) 移植自 Pavel Dobryakov 的 WebGL Fluid Simulation。
- Windows 和 Linux 版使用 LLVM 22.1.8 生成 CPU 代码。Windows 使用 LLD 链接，Linux 使用 mold。相关许可在包内的 `llvm/licenses/` 中。
- 编译器压缩包还包含 libpng、zlib 和 Vulkan-Hpp，Windows 版另外包含 MinGW-w64 运行库。它们的许可在包内的 `licenses/` 中。
- `assets/coffee.png` 是 Rachel Michetti 拍摄的照片，取自 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)，以 CC0 发布。
