# 手写 Vulkan 版本

[English](README.md)

这里有四个用 C++、GLSL 和 Vulkan API 手写的图形程序，用来测量 VG 的性能。它们画的内容与[示例](../../../examples/README.zh-CN.md)中的 `room`、`flow`、`deferred` 和 `sparks` 相同。

测量时，两个版本在同一台电脑上交替运行。VG 的时间除以手写版的时间，就是[性能与存储](../../../docs/performance.zh-CN.md#图形程序)中的倍数。手写版由本项目编写。

## 四个程序

| 画面 | 内容 | 源码 |
|:---:|---|---|
| <img src="../../../assets/room.png" width="200"> | `room`：大厅里有 576 个旋转的物体、8 种材质、一张阴影图和 96 盏灯 | [VG](../../../examples/graphics/room/main.vg)、[手写](room.cpp) |
| <img src="../../../assets/flow.png" width="200"> | `flow`：水面波动，带动一百万个光点 | [VG](../../../examples/simulation/flow/main.vg)、[手写](flow.cpp) |
| <img src="../../../assets/deferred.png" width="200"> | `deferred`：夜晚的城市，有 576 盏灯、环境光遮蔽和泛光 | [VG](../../../examples/graphics/deferred/main.vg)、[手写](deferred.cpp) |
| <img src="../../../assets/sparks.png" width="200"> | `sparks`：五个火盆，有烟雾、火花和文字 | [VG](../../../examples/graphics/sparks/main.vg)、[手写](sparks.cpp) |

着色器在同一个文件夹，文件名以程序名开头。四个程序公用的代码在 [setup.hpp](setup.hpp)，例如创建设备、分配内存、建立管线和计时。

## 构建和运行

构建需要 CMake 3.25 或更新版本、Ninja、C++20 编译器、libpng、GLM 和带 `glslc` 的 Vulkan SDK。运行需要支持 GPU 时间戳的 Vulkan 1.3 设备。在仓库根目录执行以下命令。

```sh
cmake -S tests/bench/hand -B build/hand -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/hand
build/hand/room --passes
```

`room` 默认离屏绘制 300 帧，输出时间，再把最后一帧存成当前文件夹中的 `room.png`。下面是 RTX 5070 上一次运行的结果，`--passes` 为每一步额外记录了时间戳。

```text
gpu        1.410 ms, p95 1.623
frame      1.414 ms, p95 1.627
shadow     0.089 ms, p95 0.090
shade      1.189 ms, p95 1.402
copy       0.132 ms, p95 0.132
```

程序丢弃前四分之一帧，将每项剩余的 n 个样本排序。每行依次给出 p = 50 和 95 时的值，对应从 0 开始的下标 `floor((n-1)*p/100)`。

- `gpu` 是显卡处理一帧的时间，包含复制到主机内存的时间。保存文件在计时结束后进行。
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

[scenes.py](../scenes.py) 交替运行两个版本，算出倍数并比较画面。用法见[性能对照](../README.zh-CN.md#四个图形程序)。

## 怎样比较

两个版本的模型、灯光、绘制次序、图像格式和分辨率（1280×720）相同。画面随时间变化，第一帧对应 0 秒，以后每帧推进 1/60 秒。画面有少量像素不同，数目见[实测记录](../results.zh-CN.md#与手写-vulkan-比较)。

2026 年 12 月测量时，`room`、`flow` 和 `deferred` 每帧都要等显卡完成下标检查才显示画面。手写版省去了检查，默认允许同时处理两帧，指定 `--wait` 时一次只处理一帧。实测记录采用以下两种比较方式。

- `gpu`：前三个程序与手写版加 `--wait` 的结果比较，两版都等显卡做完一帧，再准备下一帧。`sparks` 只在启动时检查下标，画每帧时不等待，两版都用默认方式。在 2026 年 12 月 26 日的测量中，前三个手写程序的 `gpu` 中位数在两种方式下相同。
- `frame`：手写版用默认方式，VG 因等待多用的时间计入差距。

两个版本的写法还有以下差别：

- 用计算循环处理图像时，VG 每 16×8 个像素一组。手写版每组 16×16 或 8×8，换成 16×8 后时间相同。
- VG 把顶点的全部数据放在一起。手写的 `room` 把位置另外存放，画阴影图时只读位置。
- `deferred` 最后画出成品画面，再画出灯的标记。VG 用两个渲染通道，手写版用一个。
- VG 的 `sparks` 为每个粒子存下所属的火盆，手写版由序号算出。
- 画完之后，VG 保留 `flow` 和 `sparks` 的深度图像，手写版丢弃。
