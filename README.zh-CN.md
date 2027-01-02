# VG

[English](README.md) · [快速开始](#快速开始) · [示例](examples/README.zh-CN.md) · [教程](docs/tutorial.zh-CN.md) · [VS Code](docs/editor.zh-CN.md) · [在线文档](https://kaiyao-ge.github.io/vg-api/zh/)

**VG 是一门面向 CPU 和 GPU 的实验性异构并行编程语言。** 用 `cpu` 函数安排任务，在 `gpu` 函数里用同一种 `parallel for` 循环遍历矩阵元素、网格单元或片元。编译器根据各函数读写的数据生成执行计划，运行时负责存储、传输和同步。

| [字节级 GPT-2](examples/compute/gpt/README.zh-CN.md) | [流体模拟](examples/simulation/fluid/README.zh-CN.md) |
|:---:|:---:|
| [<img src="assets/gpt.svg" width="410" alt="GPT-2 训练 1,000 步的验证损失曲线">](examples/compute/gpt/README.zh-CN.md)<br>手写反向传播，用 AdamW 更新权重。 | [<img src="assets/fluid.png" width="410" alt="二维流体中旋转的彩色染料">](examples/simulation/fluid/README.zh-CN.md)<br>用鼠标搅动染料，录制并回放操作。 |
| **[百万光点](examples/simulation/flow/main.vg)** | **[潮汐遗迹](examples/graphics/tide/README.zh-CN.md)** |
| [<img src="assets/flow.png" width="410" alt="光点勾勒出水面的波纹">](examples/simulation/flow/main.vg)<br>波浪推动粒子，光点在水面上留下轨迹。 | [<img src="assets/tide.png" width="410" alt="体素遗迹中的断环与水中倒影">](examples/graphics/tide/README.zh-CN.md)<br>打开天窗，观察光照和水中倒影的变化。 |

<details>
<summary>GPT-2 训练 1,000 步的验证损失 · 5.55 → 2.13 nat/字节</summary>

[查看大图](assets/gpt.svg) · [CSV](assets/gpt.csv) · [与 PyTorch 和 llm.c 的对照](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.zh-CN.md)

这次本机训练使用 VG `149ac7f` 和 GPT-2 的 `main` 配置，在 RTX 5070 上通过 Vulkan 运行。模型从固定的初始权重开始，用 Tiny Shakespeare 训练。从第 0 步起，每 100 步记录一次验证损失，共 11 次。验证损失从 5.54889 降至 2.13136 nat/字节。这个小模型续写时仍会重复词句。

要复现这次训练，请[从 `149ac7f` 版本的源码编译支持 Vulkan 的 VG](docs/install.zh-CN.md#从源码编译)。准备输入的脚本在[源码仓库](https://github.com/Kaiyao-Ge/vg-api/tree/149ac7f7fffc1323fee37db792c3b83dcbd4fd96/tests/ports/gpt)中。在仓库根目录打开 PowerShell，用装有 NumPy 和 PyTorch 的 Python 下载 Tiny Shakespeare 和 llm.c 源文件并生成固定的初始权重。已有相同输入可跳过这一步。

```powershell
python -B tests/ports/gpt/prepare.py --fetch
```

输入准备好后再开始训练。如需保留已有的 `build/stage27/chart.f32`，请为新检查点另取文件名。

```powershell
.\vg run examples/compute/gpt/main.vg --target vulkan --out build/stage27/bin/chart -- `
    train main 1000 build/stage27/upstream/input.txt `
    build/stage27/chart.f32 build/stage27/main/init.f32
```

</details>

## 快速开始

- **Windows 或 Linux x86-64**　[下载 v0.4.0](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.4.0)，解压后在 `vg` 文件夹中打开终端。
- **Apple 芯片 Mac，macOS 26 或更新版本**　[安装所需工具和库](docs/install.zh-CN.md#macos)，在 [v0.4.0 源码](https://github.com/Kaiyao-Ge/vg-api/tree/v0.4.0)的根目录运行 `sh cmake/macos.sh`，再执行 `cd build/macos/vg`。

Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

```powershell
.\vg run examples/compute/arrays.vg --target native
```

这条命令只用 CPU，打印 `84`。去掉 `--target native`，就能在支持 Vulkan 1.3 的设备上运行同一段计算。有 Vulkan 时还可以试试下面的交互示例，按 Esc 退出。

```powershell
.\vg run examples/simulation/fluid/viewer.vg
.\vg run examples/simulation/flow/main.vg
.\vg run examples/graphics/tide/main.vg
```

也可以用随包提供的英文版《性能与存储》在 CPU 上训练一步 [GPT-2](examples/compute/gpt/README.zh-CN.md)。程序会打印更新前后的验证损失，把检查点写入当前目录的 `gpt-demo.f32`，覆盖已有的同名文件。

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

## CPU 和 GPU 共用一个数组

把下面的程序保存为 `twice.vg`。运行 `.\vg run twice.vg` 使用 Vulkan，运行 `.\vg run twice.vg --target native` 只用 CPU。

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

`&a` 允许 `twice` 修改数组。使用 Vulkan 时，`twice` 返回后 GPU 可能还在计算。CPU 读取 `a[42]` 时，如果结果还没准备好，就会等待。程序里不用显式写数据传输或同步屏障。

## 从矩阵元素到片元

以下三个循环摘自上面的示例。留意每次迭代处理的对象。

**[GPT-2 线性层](examples/compute/gpt/layers.vg)**　`w` 存放多层的权重和偏置，`l` 是层号。每次迭代计算位置 `n` 上的一个输出通道 `o`。先读出偏置，再加上输入与权重的点积。

```cpp
parallel for (int n, int o : range(y.length(1),y.length(2))) {
    int O = y.length(2);
    int I = x.length(2);
    float s = w[at+(y.length(0)*I+l)*O+o];
    for (int i=0; i<I; ++i) s += x[l,n,i]*w[at+(l*O+o)*I+i];
    y[l,n,o] = s;
}
```

**[流体压力迭代](examples/simulation/fluid/solver.vg)**　每个格子读取邻居在本轮开始时的压力。源码中只写一个压力数组，VG 把新值另存一份。

```cpp
parallel for (int y, int x : range(p.length(0),p.length(1))) {
    Cell n = grid[y,x];
    p[y,x] = 0.25*(p[y,n.l]+p[y,n.r]+p[n.b,x]+p[n.t,x]-rhs[y,x]);
}
```

**[粒子绘制](examples/simulation/flow/main.vg)**　程序调用 `drift(&motes)` 更新粒子，再把数组交给 `drawMotes`，中途无需把粒子读回 CPU。GPU 为每个粒子光栅化一个四边形，每个片元把亮度叠加到画面上。

```cpp
parallel for (auto f : instances(quad, motes, facing, shine, target(scene, in z))) {
    float w = max(1.0 - dot(f.at,f.at), 0);
    f.add(f.light*w*w);
}
```

| [材质与 96 盏灯](examples/graphics/room/main.vg) | [延迟渲染](examples/graphics/deferred/main.vg) | [烟雾与火花](examples/graphics/sparks/main.vg) |
|:---:|:---:|:---:|
| [<img src="assets/room.png" width="260" alt="不同材质的圆环和球体">](examples/graphics/room/main.vg) | [<img src="assets/deferred.png" width="260" alt="夜晚的城市灯光">](examples/graphics/deferred/main.vg) | [<img src="assets/sparks.png" width="260" alt="发亮的火花和半透明烟雾">](examples/graphics/sparks/main.vg) |

## 查看执行计划

[`vg check`](docs/cli.zh-CN.md#check) 逐个检查程序入口，不运行程序。加上 [`--plan`](docs/cli.zh-CN.md#explain) 可以用 JSON 查看编译器的决定。

```powershell
.\vg check examples/simulation/thermal
.\vg check examples/compute/pressure.vg --plan
```

第一条命令分别检查 `main.vg` 和 `viewer.vg`。在第二份报告中查找 `relax`，可以看到压力求解器的读写安排。各示例的计划中还能看到以下优化。

| 示例 | 编译器能做什么 |
|---|---|
| [压力求解器](docs/process.zh-CN.md#流体的压力迭代) | 读 `p`，写 `vgNext_p`。循环会写满每个格子，因此可以用 `overwrite` 省去事先复制旧值的步骤。 |
| [两个循环](docs/process.zh-CN.md#倒序读取中间数组) | 第二个循环按相同下标读取 `scratch[j]` 时，把两个循环合并成一次 `map`，省去中间数组的存储。 |
| [灯笼](docs/process.zh-CN.md#筛选可见的灯笼) | 把 `map` 合并到 `filter` 中。`compact` 循环写出可见灯笼和它们的数量，GPU 直接用这个数量绘制。 |
| [大厅](docs/process.zh-CN.md#大厅的绘制) | 把目标相同的三次连续绘制放在一个渲染通道中。绘制之间插入计算循环读取深度，就会拆开这个通道。 |

[编译过程](docs/process.zh-CN.md)把执行计划和源码逐项对照。[`native` 循环调度](docs/performance.zh-CN.md#native-怎样执行二维循环)还可以把不同的行分给多个 CPU 线程。关于性能，可以查看[与 CUDA 和 C++ Vulkan 的历史对照](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.zh-CN.md)及当时的测试条件，也可以[测量自己的构建版本](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.zh-CN.md)。

给接收结果的变量加上 [`steady`](docs/performance.zh-CN.md#steady)，输入和已保存的结果都没变时，VG 就可以跳过这次调用。例如，在[《潮汐遗迹》](examples/graphics/tide/README.zh-CN.md#查看哪些结果得到了复用)中只移动相机时，`surfaceIds = extract();` 可以沿用上一帧的面表。执行计划会列出调用依赖的输入。设置 `VG_TRACE=1` 可以看到每个结果沿用了多少次。

## 使用 VG

- 安装 [VS Code 扩展 `vg-language.vsix`](docs/editor.zh-CN.md)，在受信任的工作区中把 `vg.executable` 设为编译器的绝对路径。扩展会启动 `vg lsp`，提供诊断、补全和跳转。
- 按[安装说明](docs/install.zh-CN.md)准备好 VG，从[教程](docs/tutorial.zh-CN.md)入门，按主题了解[计算](docs/compute.zh-CN.md)和[图形](docs/graphics.zh-CN.md)，或查阅[库函数](docs/library.zh-CN.md)和[错误说明](docs/errors.zh-CN.md)。
- 用 [`vg build`](docs/cli.zh-CN.md) 生成独立程序。在 C++ 工程里调用 VG 时，可以用 [`vg_add_module`](docs/interop.zh-CN.md) 生成 C++ 接口。VG 也能调用 C 和 C++ 函数。
- 另见[编程模型](docs/model.zh-CN.md)、[平台限制](docs/support.zh-CN.md)、[版本记录](docs/releases.zh-CN.md)、[语言规范](docs/spec.zh-CN.md)、[内部结构](docs/internals.zh-CN.md)和[开发与测试](docs/contributing.zh-CN.md)。

## 状态

VG 的语法和规则可能改变。Windows 和 Linux 版要求 x86-64 处理器。[macOS 开发预览版](docs/install.zh-CN.md#macos)需要 Apple 芯片和 macOS 26 或更新版本。

`native` 目标只支持计算。`main` 分支允许在它的 `gpu` 函数中使用 `vec2`、`vec3` 和 `vec4`，v0.4.0 仍需用 Vulkan。两个版本的 `gpu` 函数使用 `mat4` 或 `ivec2` 都需要 Vulkan。`vulkan` 目标支持计算和光栅图形。VG 提供 32 位的 `int` 和 `float`、浮点向量和 4×4 浮点矩阵。目前还没有调试器和包管理器。

## 许可证

VG 按 [MIT 许可证](LICENSE)发布。以下部分保留各自的许可。

- [examples/compute/cuda-samples](examples/compute/cuda-samples/LICENSE) 改写自 NVIDIA CUDA Samples。
- [examples/compute/micrograd](examples/compute/micrograd/LICENSE) 改写自 Andrej Karpathy 的 micrograd。
- [examples/compute/gpt](examples/compute/gpt/LICENSE) 参照 Andrej Karpathy 的 llm.c 编写。
- [examples/simulation/fluid](examples/simulation/fluid/LICENSE) 移植自 Pavel Dobryakov 的 WebGL Fluid Simulation。
- Windows 和 Linux 版使用 LLVM 22.1.8 生成 CPU 代码。Windows 使用 LLD 链接，Linux 使用 mold。相关许可在包内的 `llvm/licenses/` 中。
- 编译器压缩包还包含 libpng、zlib 和 Vulkan-Hpp，Windows 版另外包含 MinGW-w64 运行库。它们的许可在包内的 `licenses/` 中。
- `assets/coffee.png` 是 Rachel Michetti 拍摄的照片，取自 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)，以 CC0 发布。
