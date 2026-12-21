# VG

VG 是一门实验性的 GPU 编程语言。你在同一个 `.vg` 文件里写 CPU 控制逻辑、并行计算和绘制，用函数的 `cpu`、`gpu` 标记决定代码在哪里执行。编译器和运行时根据读写关系安排数据绑定、传输和同步。

![VG 灯笼示例，暮色中升起的灯笼与远山](assets/lanterns.png)

[灯笼示例](examples/lanterns.vg) 每帧从 130 盏灯中筛选可见项。同一份结果决定画哪些灯，以及后处理时怎样调节亮度。绘制过程中，灯笼数量和总权重都留在 GPU 上。上图是离屏运行的第 12 帧。

## 第一个程序

[examples/arrays.vg](examples/arrays.vg) 把一个数组中的数翻倍。CPU 写入 `42`，调用 GPU 函数，然后读出 `84`。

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

`compute()` 可以在 GPU 工作完成前返回。当 CPU 读取 `b[0]` 时，运行时会等待产生这个值的写入完成。若下一步仍由 GPU 使用 `b`，程序可以直接继续提交计算。

## 运行

**只看编译结果**需要 Python 3.10 或更高版本和标准库。从仓库根目录运行以下命令即可检查类型、定义与使用关系以及执行批次。

```sh
python demo.py arrays.vg --dump-ir
```

**执行程序**还需要 CMake 3.25+、Ninja、C++20 编译器、GLM 和 Vulkan 1.3 开发环境。请确保 `cmake`、`ninja`、`glslc` 和 `spirv-val` 在 PATH 中。运行器会构建 C++ 宿主程序并编译着色器。请只运行可信的 VG 源码。

Windows 下可以直接使用 `run.cmd`。可通过环境变量 `VG_PYTHON` 指定 Python 解释器。

```powershell
.\run.cmd arrays.vg
.\run.cmd lanterns.vg --headless --frames 1
.\run.cmd live.vg
```

Linux 和 WSL 下可用 Python 入口执行计算或离屏渲染。默认按设备名中的 `RTX` 选择 Vulkan 设备。其他设备用 `--device` 指定名称子串，例如 Mesa 的 `llvmpipe`。

```sh
python3 demo.py arrays.vg
python3 demo.py lanterns.vg --device llvmpipe --headless --frames 1
```

窗口模式目前支持 Windows，按 Esc 退出。离屏运行按固定时间步长推进，默认把最后一帧写到 `build/vg/output/lanterns.png`。用 `--out` 可另选输出目录。也可以向运行器传入自己的 `.vg` 文件路径。

## 计算和绘制怎样组合

灯笼每帧升起后，`rise` 在 GPU 上执行以下计算。

```cpp
chosen = filter(seeds, visible);
lamps = map(chosen, light);
weights = map(lamps, emissionWeight);
totalWeight = sum(weights);
```

`Array<Lamp> lamps;` 的容量从 `seeds` 推导，`lamps.length()` 只计算这一帧的可见项。没有灯笼入选时，`sum` 写出 0，背景照常绘制。默认编译时，`light` 可以在筛选写出时执行，`emissionWeight` 可以在求和时执行。这样只需要保留供绘制和求和共用的 `lamps`。

图像可以在函数内创建、传参和返回。下面的函数来自灯笼示例。调用者拿到 `layer` 后就可以用它做纹理采样。

```cpp
cpu Image<vec4> illuminate(Array<Lamp> visibleLights) {
    Image<vec4> layer(vec4(0));
    Depth z(1);
    draw(visibleLights, layer, z);
    return layer;
}
```

`Array<T>`、`Image<vec4>`、`Depth` 和 `Mesh<T>` 按对象身份传递，普通数值和结构体按值传递。声明和 `clear` 决定图像的初始内容。对同一张显式声明的图像连续绘制时，跨过函数边界也能保留之前的结果。

| 想了解的行为 | 示例 |
|---|---|
| 在 CPU 与 GPU 调用之间修改同一数组 | [chain.vg](examples/chain.vg) |
| 从普通循环识别逐元素计算，合并多个输入 | [loops.vg](examples/loops.vg) · [graph.vg](examples/graph.vg) |
| 求和、最大值、点积与前缀和 | [reduce.vg](examples/reduce.vg) · [scan.vg](examples/scan.vg) |
| 用前缀和压缩数组，让后续计算使用实际长度 | [compact.vg](examples/compact.vg) · [filter.vg](examples/filter.vg) |
| 从光源和相机分别绘制，生成动态阴影 | [courtyard.vg](examples/courtyard.vg) · [live.vg](examples/live.vg) |
| 将多个物体画进同一张图，独立重置深度 | [sail.vg](examples/sail.vg) · [split.vg](examples/split.vg) |
| 筛选实例、绘制、采样和呈现 | [lanterns.vg](examples/lanterns.vg) |

## 查看编译器做了什么

```sh
python demo.py loops.vg --dump-ir
python demo.py loops.vg --dump-ir --no-fuse
```

比较两份输出中的 `definitions` 和 `batch`。前者解释每次读取依赖哪次写入，后者列出实际提交的批次。`loops.vg` 默认把两个循环合并为一次派发，省去中间数组。关闭融合后保留两个循环，结果同为 `129`。

整数 `sum` 和 `scan` 默认由工作组协作完成。`--reference` 让 GPU 按 [VG 流库](lib/streams.vg) 中的定义逐项计算，也会切换筛选内部的整数扫描。这个选项与 `--no-fuse` 相互独立。以下命令在固定时间步下生成两张可直接比较的第 12 帧图像。

```powershell
.\run.cmd lanterns.vg --headless --frames 12 --out build/default
.\run.cmd lanterns.vg --headless --frames 12 --reference --no-fuse --out build/reference
```

- [compiler/](compiler/) 解析源码、检查类型、推导有效长度和数据依赖，生成执行计划、C++ 与 GLSL。
- [lib/](lib/) 用 VG 实现数组点积、稳定压缩、排他前缀和 `exclusive(src, dst)`、相机投影、光栅化接口和实例绘制。
- [runtime/](runtime/) 将实参绑定到 Vulkan 资源，处理提交、同步、存储复用与呈现。
- [assets/](assets/) 包含庭院网格生成器和示例画面。
- [tests/](tests/) 覆盖编译器语义、GPU 计算、图像结果和生命周期。

## 测试与当前限制

Windows 上运行完整测试需要名称包含 `RTX` 的 Vulkan 设备，并安装 Khronos 验证层。

```powershell
.\run.cmd --test
```

测试会逐项显示用例名。首次遇到一段新的 CPU 代码时，VG 会编译并链接对应的宿主程序，保存在 `build/vg/hosts/`。再次运行时，Ninja 会检查源码、头文件和编译选项，复用仍有效的构建结果。GPU 测试仍会编译、验证着色器并在设备上执行。要清理宿主程序缓存，可以在程序退出后删除 `build/vg/hosts/`。

变长数组支持继续筛选、`map`、`scan`、`sum`、按有效长度遍历和实例绘制。多输入计算要求编译器能证明等长，例如两路结果都保留了同一次筛选的长度。独立筛选即使容量相同也不能直接配对。

目前要求结果容量有可推导的上界，`filter` 不能原地压缩。空集上的 `max` 尚无定义，变长 `max` 会报错。浮点运算沿用工作组实现。颜色和深度图仍为固定规格。
