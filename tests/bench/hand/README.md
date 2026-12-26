# 手写 Vulkan 版本

VG 自动安排显存、资源绑定和同步。要知道这样比手写慢多少，需要有手写的程序作比较。这个文件夹里就是用来比较的手写程序。

[示例](../../../examples/README.md)中有四个画面程序：`room`、`flow`、`deferred` 和 `sparks`。这里用 C++、GLSL 和 Vulkan API 把同样的四个画面各写了一遍，没有用到 VG。两个版本在同一台电脑上交替运行，VG 的时间除以手写版的时间，就是[性能与存储](../../../docs/performance.md#画面程序)中的倍数。

这些程序只用于测量，学习和使用 VG 都不需要它们。它们由本项目编写，不是第三方的实现，也不能保证是最快的写法。

## 四个程序

| 画面 | 内容 | 源码 |
|:---:|---|---|
| <img src="../../../assets/room.png" width="200"> | `room`：大厅里有 576 个旋转的物体、8 种材质、一张阴影图和 96 盏灯 | [VG](../../../examples/graphics/room/main.vg)、[手写](room.cpp) |
| <img src="../../../assets/flow.png" width="200"> | `flow`：水面波动，带动一百万个光点 | [VG](../../../examples/simulation/flow/main.vg)、[手写](flow.cpp) |
| <img src="../../../assets/deferred.png" width="200"> | `deferred`：夜晚的城市，有 576 盏灯、环境光遮蔽和泛光 | [VG](../../../examples/graphics/deferred/main.vg)、[手写](deferred.cpp) |
| <img src="../../../assets/sparks.png" width="200"> | `sparks`：五个火盆，有烟雾、火花和文字 | [VG](../../../examples/graphics/sparks/main.vg)、[手写](sparks.cpp) |

着色器在同一个文件夹，文件名以程序名开头。四个程序公用的代码在 [setup.hpp](setup.hpp)，例如创建设备、分配内存、建立管线和计时。

## 构建和运行

需要 CMake、Ninja、C++20 编译器、libpng、GLM 和 Vulkan SDK。在仓库根目录执行：

```sh
cmake -S tests/bench/hand -B build/hand -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/hand
build/hand/room --passes
```

程序不打开窗口。它画 300 帧，把最后一帧存成当前文件夹中的 `room.png`，再输出时间。下面是在 RTX 5070 上运行一次的结果：

```text
gpu        1.410 ms, p95 1.623
frame      1.414 ms, p95 1.627
shadow     0.089 ms, p95 0.090
shade      1.189 ms, p95 1.402
copy       0.132 ms, p95 0.132
```

每行先是中位数，再是第 95 百分位，即 95% 的帧不超过这个时间。开始的四分之一用来预热，不计入。

- `gpu` 是显卡处理一帧的时间。
- `frame` 是相邻两帧完成的间隔，显卡空闲的时间也计算在内。
- 其余各行是一帧中的每一步，加上 `--passes` 才输出。`room` 先画阴影图，再画出画面。最后的 `copy` 把画面复制到 CPU 可以读取的内存，VG 不开窗口时每帧也做这一步。

| 选项 | 作用 |
|---|---|
| `--device 名称` | 选择显卡，默认 `RTX` |
| `--frames N` | 画多少帧，默认 300 |
| `--passes` | 输出每一步的时间 |
| `--wait` | 显卡做完一帧之后，才准备下一帧。默认提前准备一帧 |
| `--out 文件` | 最后一帧存到哪里。扩展名为 `.rgba` 时只存像素，每个像素 4 字节 |
| `--validate` | 打开 Vulkan 验证层，有告警就以失败结束 |

[scenes.py](../scenes.py) 交替运行两个版本，算出倍数并比较画面。用法见[性能对照](../README.md#四个画面程序)。

## 怎样比较

**画面相同。** 两个版本的模型、灯光、绘制次序、图像格式和分辨率（1280×720）都相同，第 `n` 帧画的都是第 `n/60` 秒。画面有少量像素不同，数目见[实测记录](../results.md#与手写-vulkan-比较)。

**等待方式。** VG 显示画面之前，要确认这一帧没有下标越界。`room`、`flow` 和 `deferred` 有一些下标要在运行时检查，因此每帧都等显卡做完。手写版没有这种检查，默认不等。

- 比较 `gpu` 时，手写版加上 `--wait`，与 VG 一样等待。连续不断地画时，同一帧的 `gpu` 会变长，不这样做就不能直接比较。`sparks` 不需要等，两个版本都用默认方式。
- 比较 `frame` 时，手写版用默认方式。VG 因等待而多用的时间计算在差距里。

**写法上的差别。** 以下几处两个版本不同，画的内容一样：

- 用计算循环处理图像时，VG 每 16×8 个像素一组。手写版每组 16×16 或 8×8，换成 16×8 后时间没有变化。
- VG 把顶点的全部数据放在一起。手写的 `room` 把位置另外存放，画阴影图时只读位置。
- `deferred` 最后显示画面，再画出灯的标记。VG 用两个渲染通道，手写版用一个。
- VG 的 `sparks` 为每个粒子存下所属的火盆，手写版由序号算出。
- 画完之后，VG 保留 `flow` 和 `sparks` 的深度图像，手写版丢弃。
