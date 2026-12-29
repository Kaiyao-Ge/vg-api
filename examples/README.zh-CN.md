# 示例

[English](README.md) · [完整项目](#完整项目) · [计算](#计算示例) · [图形](#图形示例) · [模拟](#模拟示例) · [教程](../docs/tutorial.zh-CN.md)

[安装 VG](../docs/install.zh-CN.md) 后，在解压得到的 `vg` 文件夹或编译过的仓库根目录运行以下 PowerShell 命令。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

## 完整项目

| 项目 | 可以试什么 | 版本和运行目标 |
|---|---|---|
| [字节级 GPT-2](compute/gpt/README.zh-CN.md) | 用文本文件训练模型，从检查点恢复训练并续写文本 | `main` · CPU 或 Vulkan |
| [潮汐遗迹](graphics/tide/README.zh-CN.md) | 拆开天窗，观察光照和倒影的变化 | `main` · Vulkan |
| [流体模拟](simulation/fluid/README.zh-CN.md) | 搅动染料，录制并回放操作 | v0.2.0 和 `main` · 模拟可用 CPU 或 Vulkan，绘制需要 Vulkan |

[v0.2.0 下载包](https://github.com/Kaiyao-Ge/vg-api/releases/tag/v0.2.0)包含流体示例。[从源码编译](../docs/install.zh-CN.md#从源码编译)后可以运行全部三个项目。绘制需要 Vulkan 1.3，即使不开窗口也一样。

**GPT-2**　用英文版《性能与存储》作为训练数据，在 CPU 上训练一步。程序会打印更新前后的验证损失，把检查点保存到 `build/gpt-demo.f32`。更长的训练见[与 PyTorch 和 llm.c 的对照](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.zh-CN.md)。

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md build/gpt-demo.f32
```

**潮汐遗迹**　按 V 查看体素的外露面。[编译过程](../docs/process.zh-CN.md#复用潮汐遗迹的面表)解释了 VG 怎样在多帧之间复用这份面表。

```powershell
.\vg run examples/graphics/tide/main.vg
```

**流体模拟**　第一条命令在 CPU 上模拟四步。第二条命令打开窗口，按住鼠标左键拖动可以搅动染料，按 Esc 退出。

```powershell
.\vg run examples/simulation/fluid/main.vg --target native -- --size 24 --dye 48 --frames 4
.\vg run examples/simulation/fluid/viewer.vg
```

<a id="compute计算"></a>
## 计算示例

下面的命令在 CPU 上筛选数组，打印 `87` 和 `259`。去掉 `--target native` 可以试用 Vulkan 版。

```powershell
.\vg run examples/compute/filter.vg --target native
```

[编译过程](../docs/process.zh-CN.md)逐步讲解了压力迭代和梯度下降。

| 程序 | 内容 | 输出 |
|---|---|---|
| [arrays.vg](compute/arrays.vg) | 用 `map` 把每个元素乘以 2 | 84 |
| [chain.vg](compute/chain.vg) | CPU 和 GPU 轮流修改同一组数组 | 129、66 |
| [loops.vg](compute/loops.vg) | 编译器把两个循环合并成一次派发 | 129 |
| [graph.vg](compute/graph.vg) | 四个循环共用输入和中间结果 | 32 |
| [reduce.vg](compute/reduce.vg) | 整个数组的和、最大值与内积 | 12299、3、8202 |
| [scan.vg](compute/scan.vg) | 前缀和 | 1、2080、2145、8515 |
| [filter.vg](compute/filter.vg) | 筛选，后续循环只处理留下的元素 | 87、259 |
| [compact.vg](compute/compact.vg) | 用前缀和手写筛选 | 5、7、3、7、1、9 |
| [pressure.vg](compute/pressure.vg) | 流体的压力迭代，每个格子读取邻居的旧值 | 约 0.822 |
| [descent.vg](compute/descent.vg) | 用梯度下降拟合一条直线，各步之间不取回参数 | 约 0.044 |
| [cuda-samples](compute/cuda-samples/main.vg) | NVIDIA CUDA Samples 中的求和、直方图与矩阵乘 | 7、3、14、32 |
| [micrograd](compute/micrograd/main.vg) | 自动微分和一个小型神经网络，在 CPU 上训练 | 见程序 |
| [gpt](compute/gpt/README.zh-CN.md) | 训练一个字节级的小型 GPT-2，再续写文本 | 见说明 |

<a id="graphics图形"></a>
## 图形示例

第一条命令打开庭院窗口，按 Esc 退出。第二条命令离屏渲染 60 帧，把最后一帧写入当前目录的 `preview.png`。`sail`、`courtyard`、`split` 和 `floor` 只画一帧，默认直接保存图片。

```powershell
.\vg run examples/graphics/live.vg
.\vg run examples/graphics/live.vg -- --headless --frames 60
```

| 程序 | 内容 |
|---|---|
| [sail.vg](graphics/sail.vg) | 绘制一艘帆船，顶点写在源码中 |
| [courtyard.vg](graphics/courtyard.vg) | 从文件读取网格，绘制阴影和画面，省略了 `main` |
| [live.vg](graphics/live.vg) | 同一座庭院，太阳和相机移动 |
| [split.vg](graphics/split.vg) | 修改网格的颜色，并排显示白天和夜晚的画面 |
| [floor.vg](graphics/floor.vg) | 读取照片作贴图，用计算循环柔化远处 |
| [lanterns.vg](graphics/lanterns.vg) | GPU 筛选可见的灯笼，按结果绘制实例 |
| [views.vg](graphics/views.vg) | 两台相机，各自保留历史和曝光 |
| [soft-shadows.vg](graphics/soft-shadows.vg) | 圆形光源的软阴影（PCSS） |
| [reflections.vg](graphics/reflections.vg) | 屏幕空间反射，用最近表面的多级图像加速 |
| [gbuffer.vg](graphics/gbuffer.vg) | 多层图像、级联阴影与体积雾 |
| [room](graphics/room/main.vg) | 八种带法线贴图的材质、576 个物体、96 盏灯、多重采样 |
| [deferred](graphics/deferred/main.vg) | 用延迟渲染、环境光遮蔽和泛光绘制夜晚的城市 |
| [sparks](graphics/sparks/main.vg) | 烟雾按次序混合、火花叠加、文字 |
| [tide](graphics/tide/README.zh-CN.md) | 在体素遗迹里拆开天窗，观察阳光、阴影和水中倒影的变化 |

| | | |
|:---:|:---:|:---:|
| ![sail](../assets/sail.png) sail | ![courtyard](../assets/courtyard.png) courtyard、live | ![lanterns](../assets/lanterns.png) lanterns |
| ![views](../assets/views.png) views | ![soft-shadows](../assets/soft-shadows.png) soft-shadows | ![reflections](../assets/reflections.png) reflections |
| ![gbuffer](../assets/fog.png) gbuffer | ![room](../assets/room.png) room | ![deferred](../assets/deferred.png) deferred |
| ![sparks](../assets/sparks.png) sparks | ![tide](../assets/tide.png) tide | |

[scene.vg](graphics/scene.vg) 是几个图形程序共用的形状和公式，由它们导入。

<a id="simulation计算与绘制"></a>
## 模拟示例

| 程序 | 内容 |
|---|---|
| [trail.vg](simulation/trail.vg) | 计算热扩散，再画出温度场 |
| [heat.vg](simulation/heat.vg) | 二维热扩散，两个移动热源 |
| [feedback.vg](simulation/feedback.vg) | CPU 每帧读取一行温度，据此调节热源 |
| [flow](simulation/flow/main.vg) | 水面波动，带动一百万个光点 |
| [fluid](simulation/fluid/README.zh-CN.md) | 可以用鼠标搅动的二维流体，支持障碍、录制与存档 |
| [thermal](simulation/thermal/main.vg) | 热量在照片中扩散。命令行 `main.vg`、窗口 `viewer.vg` 和 C++ 工程 `main.cpp` 共用同一份计算代码 |

| | | |
|:---:|:---:|:---:|
| ![trail](../assets/trail.png) trail | ![heat](../assets/heat.png) heat | ![feedback](../assets/feedback.png) feedback |
| ![flow](../assets/flow.png) flow | ![fluid](../assets/fluid.png) fluid | ![thermal](../assets/thermal.png) thermal |

```powershell
.\vg run examples/simulation/thermal/viewer.vg -- assets/coffee.png
cmake -S examples/simulation/thermal -B build/thermal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/thermal
```

第一条命令打开热扩散窗口。后两条在 VG 源码仓库中构建 [C++ 工程](../docs/interop.zh-CN.md)。只需计算版时，在 CMake 配置命令中加上 `-DVG_TARGET=native`。

## 来源与许可

`cuda-samples`、`micrograd`、`gpt` 和 `fluid` 改写自其他开源项目，各文件夹中的 `LICENSE` 是原项目的许可。
