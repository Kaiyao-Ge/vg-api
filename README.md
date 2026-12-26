# VG

VG 是一门实验性的异构编程语言。用 `cpu`、`gpu` 标记函数在哪里执行，编译器和运行时根据读写关系安排数据绑定、传输和同步。可以用 VG 编写[独立应用](examples/thermal/main.vg)，也可以[从 C++ 调用 VG 模块](examples/thermal/main.cpp)。两种入口共用同一份计算代码。

[语言规范](spec.md) 说明值、对象、有效长度、并行冲突和错误发生时哪些结果可以被观察。运行方式及示例见下文。

![同一片灯海的两个视角，各自保留曝光历史](assets/views.png)

[双视角示例](examples/views.vg) 每帧更新同一批 130 盏灯。两台相机分别筛选可见项，结合上一帧的测光值和这一帧的总权重调节曝光。上图是离屏运行的第 12 帧。也可以从[单视角示例](examples/lanterns.vg)和[它的画面](assets/lanterns.png)开始看。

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

**执行程序**还需要 llvmlite 和预编译的启动器，见[启动器和发布包](#启动器和发布包)。VG 程序以本机代码运行，请只运行可信的 VG 源码。独立应用构建器 `vg.py build` 和 `vg.py run` 可用 `--target` 选择下表中的目标。`demo.py` 和 `run.cmd` 支持 `vulkan` 和 `cpu-ref`，外部 CMake 工程用 `-DVG_TARGET=...` 在这两者之间选择。

| 目标 | 执行方式 | 额外依赖 |
|---|---|---|
| `vulkan`（默认） | GPU 计算、光栅化、呈现 | 显卡驱动 |
| `cpu-ref` | 将 GPU 计算编译为同步 C++ 循环，供数值对照 | VG 源码目录、CMake 3.25+、Ninja 和 C++20 编译器 |
| `native` | 用 LLVM 编译为 CPU 机器码，仅供独立计算程序使用 | 无 |

Windows 下可以直接使用 `run.cmd`。可通过环境变量 `VG_PYTHON` 指定 Python 解释器。

```powershell
.\run.cmd arrays.vg
.\run.cmd chain.vg --target cpu-ref
.\run.cmd chain.vg --target vulkan
.\run.cmd heat.vg --storage device
.\run.cmd feedback.vg --storage auto
.\run.cmd views.vg
.\run.cmd views.vg --headless --frames 12
.\run.cmd lanterns.vg --headless --frames 1
.\run.cmd live.vg
```

Linux 和 WSL 下可用 Python 入口执行计算或离屏渲染。默认按设备名中的 `RTX` 选择 Vulkan 设备。其他设备用 `--device` 指定名称子串，例如 Mesa 的 `llvmpipe`。

```sh
python3 demo.py arrays.vg
python3 demo.py lanterns.vg --device llvmpipe --headless --frames 1
```

窗口模式支持 Windows 和 Linux 的 X11（含 XWayland），可以改变大小，按 Esc 退出。离屏运行按固定时间步长推进，默认把最后一帧写到 `build/vg/output/` 下的同名 PNG 文件。用 `--out` 可另选输出目录。也可以向运行器传入自己的 `.vg` 文件路径。

三个目标在 [chain.vg](examples/chain.vg) 上均输出 `129` 和 `66`。Vulkan 是唯一的 GPU 目标，支持计算与图形。两个 CPU 目标都支持标量、标量字段结构体、数组、普通循环、逐元素计算、筛选、扫描和归约。遇到图形、向量或不支持的内建函数时会报告入口和原因。存储策略 `--storage` 只影响 Vulkan。

### 启动器和发布包

编译器用 LLVM 把 CPU 代码写成一个目标文件 `app.o`，由预编译的启动器加载。启动器包含运行时和 `lib/` 的原生实现，每个目标一个。用户运行和构建 VG 程序时不启动 CMake 和 C++ 编译器。

```powershell
python -m pip install --target build/llvm llvmlite==0.48.0
python package.py dist/vg
dist\vg\vg.cmd run examples/chain.vg --target native
```

`package.py` 把 Python、llvmlite、编译器、标准库和启动器放进一个目录，可以整体搬走。它不下载任何内容。Linux 的发布包使用系统的 Python。再次打包到同一目录时，只替换上次打包写入的文件，见[输出目录](#输出目录)。

直接使用源码目录时，首次运行会编译缺少的启动器，保存在 `build/launchers/`。这一步需要 CMake 3.25+、Ninja、C++20 编译器和 libpng，`vulkan` 还需要 GLM 和 Vulkan 1.3 开发环境，Linux 上另需 X11 头文件。修改运行时后，用 `python package.py` 或测试重新编译启动器。

`cpu-ref` 的独立程序仍生成 C++ 代码并在本机编译，供对照使用。它需要运行时源码，只能在源码目录中使用，发布包不支持。设置环境变量 `VG_VALIDATE=1` 会用 `spirv-val` 检查每个着色器，测试默认打开。

## 对照开源项目

[CUDA Samples](examples/cuda-samples/) 保留了求和、矩阵乘法、直方图的[首稿](examples/cuda-samples/first/)和[可运行的替代写法](examples/cuda-samples/kernels.vg)。直方图首稿只允许互不重复的键。含重复键时，替代写法让每个桶由一次迭代独占写入，也可以直接用 `scatterAdd(keys, 1, &bins)`。

[micrograd](examples/micrograd/) 用普通 VG 函数构造标量计算图并反向求导。[工厂函数](examples/micrograd/engine.vg) `tape(capacity)` 返回含节点数组和整数计数的 `Tape`。只读查询传 `t`，插入节点和反向传播传 `&t`。[首稿](examples/micrograd/first/engine.vg) 在只读参数上写入，触发 `E0103`。示例会打印表达式的值、梯度和小网络更新前后的损失。加 `cubic` 可以改变计算图。构造和遍历图均在 CPU 执行，建议用 `cpu-ref` 运行。

```powershell
.\vg.cmd run examples/cuda-samples/main.vg --target vulkan --out dist/vulkan/cuda-samples
.\vg.cmd run examples/micrograd/main.vg --target cpu-ref --out dist/cpu-ref/micrograd -- cubic
```

[复现实验](tests/ports/README.md) 包括移植限制、上游版本、三个目标的数值验证和 NVIDIA 原版对照。另有[手写 CUDA 标尺](tests/bench/README.md)可单独运行。构建 VG 应用无需安装 CUDA 工具包。

## 交互式二维流体

[流体模拟器](examples/fluid/README.md) 用 VG 写出了 [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3) 的求解过程。保留了[首次移植](examples/fluid/first/)，可以对照[加入障碍物、黏性、存档和回放的版本](examples/fluid/application.vg)。两个 CPU 目标和 Vulkan 共用计算代码，窗口由 Vulkan 提供。

![VG 流体模拟，第 270 步的五色染料](assets/fluid.png)

```powershell
.\vg.cmd run examples/fluid/viewer.vg --out dist/vulkan/fluid-viewer -- --device RTX
.\vg.cmd run examples/fluid/main.vg --target cpu-ref --out dist/cpu-ref/fluid-main -- --frames 30 --save basin.bin
```

按住左键拖动注入染料与速度，上下方向键调节黏性。按 Esc 退出。加 `--quiet` 关闭自动注入，`--mask assets/coffee.png` 将照片的明亮部分变成障碍物。[示例说明](examples/fluid/README.md) 包含录制、恢复、数值验证和原版对照方法。

## 用 VG 编写独立应用

[热扩散模拟器](examples/thermal/simulation.vg) 在 VG 里读取命令行参数，按输入图片尺寸创建数组，计算初始温度，逐帧测量、控制热源、推进模拟，最后保存 16 位温度场。启动器自带的[原生库](lib/)负责文件、PNG 编解码和窗口输入。应用不需要自己写 C++ 入口。

- [main.vg](examples/thermal/main.vg) 可用 `vulkan`、`cpu-ref` 或 `native` 运行计算，每帧在 `feedback.csv` 中记录图号、帧号、行均温和功率。
- [viewer.vg](examples/thermal/viewer.vg) 在 Vulkan 上调用同一主循环并显示每一帧。按住鼠标左键定位热源，按住上下方向键调高或调低目标功率，按 Esc 退出。离屏运行保存 `preview.png`。

`vulkan` 和 `native` 程序使用启动器中的 libpng。`cpu-ref` 会编译 C++，读写 PNG 时还需要 libpng 1.6 和 zlib 开发文件。Windows 示例使用 PowerShell。Linux 和 WSL 下把 `.\vg.cmd` 换成 `sh ./vg` 或 `python3 vg.py`，图形程序加 `--headless`。

```powershell
.\vg.cmd run examples/thermal/main.vg --target cpu-ref -- assets/coffee.png --frames 42
.\vg.cmd run examples/thermal/viewer.vg -- assets/coffee.png --device RTX
.\vg.cmd build examples/thermal/main.vg --target vulkan --out dist/thermal
.\dist\thermal\main.exe assets/views.png assets/coffee.png --frames 42 --out build/result
```

`run` 的 `--` 分隔构建选项和应用参数。分隔符前的 `--out` 选择应用目录，分隔符后的 `--out` 交给热扩散程序处理。`build` 默认写入 `dist/<目标>/<源文件主名>/`。每个应用使用独立目录。再次更换图片、帧数或输出路径时，直接启动可执行文件即可。

<a id="输出目录"></a>
**每个输出目录只属于一个应用。** 目录中的 `vg-files.txt` 记录可执行文件名和构建写入的每个文件。再次构建同名程序时只替换这些文件，其他文件保持不变。目录属于另一个程序、非空但没有清单，或新文件会覆盖清单以外的文件时，构建报错，不改动任何内容。这时用 `--out` 另选目录，或自行清空原目录。旧版本生成的目录没有清单，也需要这样处理。

**分发时复制整个应用目录。** 可执行文件是启动器的副本，从旁边的 `resources/` 加载 CPU 代码。`vulkan` 还从那里加载执行计划、网格和 SPIR-V。Windows 构建会收集所用的 PNG 和 zlib DLL。目标机仍需兼容的操作系统、运行库和所选 GPU 的驱动，Linux 还需相应的共享库。运行阶段无需 Python、CMake、C++ 编译器或着色器工具。输入路径相对启动时的工作目录。

### 从 VG 调用原生函数

写一个 `scale.vg` 文件，把外部接口和普通 VG 调用放在一起。

```cpp
extern cpu void twice(inout Array<int> a);
cpu void main() {
    Array<int> values(1);
    values[0] = 21;
    twice(values);
    print(values[0]);
}
```

在同一目录写 `scale.c`。构建器根据 VG 声明生成 `vg_native.h` 并加入头文件搜索路径。

```c
#include "vg_native.h"
int32_t vg_ext_twice(vg_context* ctx, int32_t* a, int32_t n) {
    (void)ctx;
    for (int32_t i = 0; i < n; ++i) a[i] *= 2;
    return 0;
}
```

```powershell
.\vg.cmd run scale.vg --native scale.c --target cpu-ref
```

结果为 `42`。`--native` 可以重复指定 C 或 C++ 源文件，三个目标都可使用。`vulkan` 和 `native` 用本机编译器把它们编译成 `resources/` 里的一个动态库，编译器需接受 GCC 选项，可用环境变量 `CC` 和 `CXX` 指定。外部库获得数组指针和当前有效长度。`in` 只读，`out` 从全零内容开始写，`inout` 保留原值供读写。指针只在调用期间有效。自己声明的函数总是使用自己的实现，可以与 `lib/` 中的函数同名，前提是没有导入那个库。返回非零状态或调用 `return vg_error(ctx, "message");` 会终止调用，修改不写回。字符串、返回值、别名和错误顺序见[互操作规范](spec.md#s9)。

可选的 [system.vg](lib/system.vg)、[image.vg](lib/image.vg) 和 [input.vg](lib/input.vg) 通过相对路径导入。启动器已包含对应实现，`cpu-ref` 的构建器会链接它们。使用 `vg_add_module` 时由 CMake 宿主把需要的原生源文件和依赖加入目标。

## 从 C++ 驱动热扩散

[外部 C++ 应用](examples/thermal/main.cpp) 读取 PNG，将亮度作为初始温度。每帧根据虚线所在行的平均温度调节两个移动热源，再调用 [VG 模块](examples/thermal/plate.vg) 更新温度场并绘制。模拟采用输入图像的原始尺寸。预览按比例缩放到 1440 × 1080。

![咖啡照片经过 42 帧热扩散，圆圈标记热源，虚线表示测温行](assets/thermal.png)

构建这个示例额外需要带简化读写接口的 libpng 1.6 和 zlib 开发文件。Windows 下可在仓库根目录执行以下命令。

```powershell
cmake -S examples/thermal -B build/thermal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/thermal
.\build\thermal\thermal.exe assets/coffee.png --device RTX
.\build\thermal\thermal.exe assets/views.png assets/coffee.png --device RTX --headless --frames 42 --out build/result
```

Linux 或 WSL 可用 `./build/thermal/thermal assets/coffee.png --device llvmpipe --headless --frames 42`。应用默认使用 `auto`，可以追加 `--storage device` 等选项。替换输入文件或改变尺寸时无需重新编译。

`--frames` 指定每张图的帧数。单图窗口默认持续到按 Esc，多图或离屏默认每张 90 帧。应用在输出目录中保存每张图的原尺寸 16 位温度场 `<文件名>.pgm`，离屏模式还保存最后一张图的末帧 `preview.png`。默认目录是 `thermal-output/`。输入文件请使用不同的主文件名。

[示例原图](assets/coffee.png) 来自 [scikit-image 的 coffee 数据集](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee)，由 Rachel Michetti 拍摄并以 CC0 发布。这里根据亮度模拟扩散，画面中的温度没有物理测量单位。

### 在同一份 C++ 宿主中对照 CPU 参考目标和 Vulkan

`thermal_compute` 使用同一份 [main.cpp](examples/thermal/main.cpp) 和 [plate.vg](examples/thermal/plate.vg)，只导出 `measure`、`advance`。C++ 主循环会将每帧的输入编号、帧号、测温均值和功率写入 `feedback.csv`，并为每张图保存 16 位 PGM。这个目标完全跳过绘制。原有 `thermal --headless` 仍会通过 Vulkan 绘制预览。

```powershell
foreach ($target in 'cpu-ref', 'vulkan') {
    $dir = "build/thermal-$target"
    cmake -S examples/thermal -B $dir -G Ninja -DCMAKE_BUILD_TYPE=Release "-DVG_TARGET=$target"
    cmake --build $dir --target thermal_compute
    & "$dir/thermal_compute.exe" assets/views.png assets/coffee.png --frames 42 --out "$dir/results"
}
```

可以只选用已有依赖的目标。在 42 帧对照中（初测记录见 `6436655`），双视角图的末帧均温为 22674、功率为 44866，咖啡照片分别为 20081、42664。[自动化验收](tests/test_targets.py) 将独立 VG 程序移到新目录，移除开发工具路径，再与原 C++ 宿主逐字节比较 84 帧反馈和两张末帧温度场。设置 `VG_TEST_ALL_FRAMES=1` 后还会让两份程序分别停在每一帧，逐点核对每张中间温度场。

### 在自己的工程中使用

在 `.vg` 文件开头用 `import "diffusion.vg";` 复用[扩散函数](examples/thermal/diffusion.vg)。路径相对写出导入语句的文件解析。每个文件只导入一次，所有声明共用一个名字空间。循环导入和重复声明会报错。形参类型不同的函数可以同名，也可以与库函数同名：程序中有 `gpu Material mix(Material a, Material b, float t)` 时，`mix` 对其他类型仍是原来的函数。只涉及 `float` 的 `gpu` 函数可以直接用于向量，逐分量计算。`gpu Dual operator*(Dual a, Dual b)` 这样的函数为自己的结构体定义 `+`、`-`、`*`、`/`。内置库的入口是 [prelude.vg](lib/prelude.vg)。

像[示例工程](examples/thermal/CMakeLists.txt)一样，用 CMake 指定 C++ 可以调用的函数。以下例子假设 `VG_ROOT` 指向仓库根目录。

```cmake
add_subdirectory("${VG_ROOT}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app "${VG_ROOT}/examples/thermal/diffusion.vg" diffuse)
```

```cpp
#include "vg_module.hpp"
#include <iostream>

int main() {
    vg::run({}, [](vg::Module& sim) {
        std::vector<int> src{40, 0, 0, 0}, dst(4);
        sim.diffuse(src, dst, 2);
        std::cout << dst[0] << '\n';  // 20
    });
}
```

- 构建时生成 C++ 接口 `vg_module.hpp` 和目标文件 `app.o`，Vulkan 另有着色器和执行计划。因此 CMake 使用的 Python 需要 llvmlite，装在 `build/llvm` 中也可以，见[启动器和发布包](#启动器和发布包)。程序按头文件的路径载入这些文件，请保留构建目录中的 `<目标名>.vg/`。宿主可以用 GCC 或 MSVC 编译。`extern cpu` 函数由宿主直接定义，签名见生成的 `vg_native.h`。每个目标使用一个模块，可导入多个文件。可单独运行 `python demo.py examples/thermal/plate.vg --export measure advance display --dump-ir` 检查编译结果。
- 导出函数可以是 `cpu` 函数或 `gpu void` 入口。参数支持 `int`、`float` 及其非空连续数组，CPU 可返回标量。`std::vector` 和 `std::span` 只在调用期间借用，写入结果在成功返回后可见。同一范围可同时用作输入和一个输出，输入保留调用前的值。部分重叠或重复输出会报错。
- 在一次 `vg::run` 内，可用 `auto field = sim.array(src);` 创建跨调用保存的数组。调用 `sim.values(field)` 得到当前内容的副本。普通数组与跨调用数组可以传给同一个 VG 函数。调用出错时抛出 `std::runtime_error`，之后仍可在同一次 `vg::run` 内继续调用。详见[模块测试](tests/test_modules.py)。

## 用同一份程序比较数组存储方式

默认的 `mapped` 允许 CPU 直接访问映射后的数组。`device` 让主数组缓冲留在 CPU 无法映射的设备本地内存中。切换策略时，VG 源码、宿主程序、着色器和执行计划都相同。

用 `--storage auto` 启用自动选择。编译器分析 CPU 和 GPU 怎样使用数组，运行时在创建数组时决定一次，别名沿用同一个决定。CPU 专用的数组优先映射。GPU 专用数组优先放在设备端。其他共享数组以 64 KiB 为界，较小的映射，达到或超过阈值的优先放在设备端。CPU 读写设备端数组时，运行时按段传输：首次读取只下载所需字节，之后每次下载 64 KiB。零散传输的代价累计超过整个数组时，改为一次下载整个数组并保留在 CPU，所以任意顺序的循环都不会逐元素等待 GPU。超过 64 MiB 的数组始终按 64 KiB 分段。若没有兼容的设备本地内存类型，`auto` 会回退到映射存储。

```powershell
.\run.cmd chain.vg --storage mapped
.\run.cmd chain.vg --storage device
.\run.cmd chain.vg --storage mixed
.\run.cmd chain.vg --storage mixed-reverse
.\run.cmd chain.vg --storage auto
.\run.cmd views.vg --storage device --headless --frames 12
```

`mixed` 按实际分配次序交替使用两种存储，从映射开始。`mixed-reverse` 从设备存储开始。编译器生成的临时数组也参与这个次序。这两个选项供测试使用。强制使用设备存储时，找不到兼容的内存类型会报错。

[chain.vg](examples/chain.vg) 在五种模式下都打印 `129` 和 `66`。设备模式下，CPU 最初连续写入的 65 个浮点数合并为一次 260 字节的上传，随后只修改最后一项，再上传 4 字节。可用[存储回归](tests/test_storage.py)复核。

| 运行统计 | 含义 |
|---|---|
| `arrays`、`mapped_arrays`、`device_arrays` | 报告时数组池持有的缓冲总数、映射数和设备端数量 |
| `pool_bytes`、`peak_pool_bytes` | 数组池当前和峰值分配字节数，不含图像和暂存缓冲 |
| `array_allocations`、`array_reuses`、`array_releases` | 运行期间数组主缓冲的分配、直接复用和释放次数 |
| `host_reads` | CPU 逻辑读取，包含实际查询变长数组的有效长度 |
| `upload_bytes`、`download_bytes`、`copy_bytes` | 数组数据显式上传、回读和设备内复制的字节数。写入共用存储的图像时，复制也计入 `copy_bytes` |
| `control_*`、`diagnostic_*` | 单列的长度、派发与绘制参数，以及错误状态的传输 |
| `zero_bytes`、`staging_bytes` | 设备数组的清零字节数、回读暂存缓冲请求的容量 |
| `transfer_submits`、`host_waits` | 单独提交的数组传输批次、主机等待队列时间线的次数 |
| `image_allocations`、`image_bytes` | 运行期间创建图像的次数，以及报告时图像占用的设备内存字节数 |
| `image_copy_bytes`、`readback` | 离屏图像复制的累计字节数、最终输出的图像字节数 |

这些计数描述程序调用和 Vulkan 命令。映射访问没有显式复制命令，仍然可能发生硬件数据传输或等待。存储策略目前只影响数组，包括由数组承载的标量、有效长度和网格。图像沿用自己的分配方式。

CPU 和 Vulkan 的数组池都可把较大的缓冲交给较短的数组，程序只看得到新数组的长度。分配时先选可复用的缓冲。CPU 只在没有可复用的缓冲、需要新分配时回收，Vulkan 每次分配都会回收。回收后最多保留 8 个空闲缓冲，合计不超过 4 MiB。两次回收之间的空闲缓冲、活跃对象和仍在执行的任务可以使总量高于这一预算。Vulkan 复用缓冲时还需满足存储类型和队列时序约束。

`vg.py build` 或 `run` 加 `--dump-plan` 可查看每次派发的读写、版本和写冲突检查。`overwrite` 表示完整覆盖，`preserve by copy` 表示复制旧值以保留未改动部分，`dynamic overwrite` 在运行时比较范围和长度。实际复制量还取决于是否有其他值共享存储。

`cpu-ref` 和 `native` 程序在设置 `VG_PROFILE=1` 后会向标准错误输出 `program_us` 和 `peak_pool_bytes`。Vulkan 独立应用默认将这些数据和上表的运行统计写到标准输出。设置 `VG_PROFILE=1` 后还会输出 `gpu_us` 和 `gpu_p95_us`，即每帧 GPU 工作时间的中位数和第 95 百分位，单位为微秒，不含 GPU 等待 CPU 的时间。`frame_us` 和 `frame_p95_us` 是相邻两帧在 GPU 上结束的间隔，包含等待。前四分之一的帧用于预热，不计入。窗口的最后一次缩放复制也不计入。测量时每帧单独提交命令。

## 计算图像

`Image<T> a(h,w);` 创建任意尺寸的图像，在并行循环中用 `a[y,x]` 读写像素。赋值和 `&` 借用的规则与二维数组相同。`T` 可为 `float`、`vec2` 或 `vec4`。

```cpp
Image<vec4> color(270,480);
gpu void draw(float t) {
    parallel for (int y, int x : range(270,480))
        color[y,x] = vec4(float(x)/480.0, float(y)/270.0, 0.5 + 0.5*sin(t), 1.0);
}
cpu void main() { while (nextFrame()) { draw(seconds()); present(color); } }
```

`sample(a,uv)` 在像素之间插值，`tile(a,uv)` 让图像重复，都可用于绘制和并行循环。`a = mipmaps(a);` 生成较小的级别，供远处的表面使用。`Images<vec4> m(n,h,w);` 保存 `n` 张同样大小的图像，用 `sample(m[i],uv)` 按编号选取。CPU 代码中，层 `m[i]` 和级别 `a.level(k)` 可以像图像变量一样传递和赋值，因此 `draw(&m[i]);` 直接画入一层，`shrink(a.level(k-1), &a.level(k));` 由上一级算出下一级。六张正方形图像也可作环境贴图，写 `cube(m,dir)` 按方向采样，`cubeFace` 给出画入各面所用的矩阵。[floor.vg](examples/floor.vg) 读取 PNG，把它铺在地面上，再用循环柔化远处：

```cpp
Image<vec4> photo = mipmaps(readImage("assets/coffee.png"));
```

像素默认存为 16 位浮点。`Image<vec4,unorm8>`、`Image<vec4,f32>` 可改用 8 位或 32 位。窗口会缩放图像，离屏按原尺寸写出 PNG。图像目前只能在 Vulkan 上使用，规则见[规格第 5.4 节](spec.md)。

也可以向这些图像绘制。`Depth z(h,w);` 是同样大小的深度，`&` 表示函数会改变图像：

```cpp
struct Surface { vec4 color; vec4 normal; };
gpu void scene(Image<vec4>& color, Image<vec4>& normal, Depth& z) {
    parallel for (auto f : rasterize(mesh, project, target(color,normal,z)))
        f.emit(Surface{vec4(f.color,1), vec4(f.normal,0)});
}
gpu void glow(Image<vec4>& color, Depth z) {
    parallel for (auto f : rasterize(sparks, project, target(color, in z))) f.add(f.light);
}
```

| 写法 | 作用 |
|---|---|
| `target(a,b,z)` | 写多张图像，比较并写入深度 |
| `target(a,in z)`、`target(a)`、`target(z)` | 只比较深度、不用深度、只写深度 |
| `target(smooth(a),z)` | 每像素四个样本，绘制结束时取平均 |
| `f.emit`、`f.over`、`f.add` | 替换、按预乘 alpha 覆盖、叠加颜色 |
| `clear(a, vec4(0));` | 设置全部像素 |

## 二维热扩散

[heat.vg](examples/heat.vg) 在 161 × 121 的网格上模拟两个移动热源。每一步都从一张温度表读取中心和上下左右四个点，网格外按零处理，再将结果写入另一张表。交换两个参数就能推进下一步。

```cpp
diffuse(a,&b);
b[161*y+x] = 750000;
b[161*v+u] = 550000;
diffuse(b,&a);
```

每帧共扩散六步。CPU 在第一步后修改两个点，最后由片元着色器直接读取温度并绘制等温线。[第 42 帧](assets/heat.png)中的两个圆圈标出了热源。下面的命令可以复现这张图。

```powershell
.\run.cmd heat.vg --storage device --headless --frames 42
```

设备模式下每帧上传两个整数，共 8 字节用户数据，无需回读温度场。[数值测试](tests/test_heat.py) 单独导出温度，与独立的二维计算逐点比较。

### 让 CPU 根据温度调节热源

[feedback.vg](examples/feedback.vg) 在第一步扩散后让 GPU 取出一行中的 65 至 161 个测温点。CPU 用普通循环求均值。均温越低，要求的加热功率越高。CPU 将新功率与上一帧的功率加权平均，更新两处热源后，GPU 再扩散五步。

```cpp
cpu int average(Array<int> row) {
    int sum = 0;
    for (int i=0; i<row.length(); ++i) sum += row[i];
    return sum / row.length();
}
```

![青色虚线为测温范围，底部曲线显示采样值，金色条显示功率](assets/feedback.png)

```powershell
.\run.cmd feedback.vg --storage auto --headless --frames 42
```

`cc6f5b0` 在两台支持设备存储的机器上测得相同的传输行为。`auto` 把两张温度表放在设备端，测温数组映射给 CPU。改成 `device` 后，每帧显式下载一次测温数组。两种模式每帧都只上传两个温度值。

编译器对可证明连续的单数组 `int` 或 `float` 循环按最多 64 KiB 分块读写，保留 CPU 求值顺序。条件访问、间接下标和可能改变数组的调用仍按原循环执行，由运行时按段传输。单独读一个整数只需 4 字节。详见[传输与复用测试](tests/test_movement.py)。

## 计算和绘制怎样组合

在单视角示例中，`rise` 每帧更新灯笼后，在 GPU 上执行以下计算。

```cpp
chosen = filter(seeds, visible);
lamps = map(chosen, light);
weights = map(lamps, emissionWeight);
totalWeight = sum(weights);
```

`Array<Lamp> lamps;` 的容量从 `seeds` 推导，`lamps.length()` 只计算这一帧的可见项。没有灯笼入选时，`sum` 写出 0，背景照常绘制。默认编译时，`light` 可以在筛选写出时执行，`emissionWeight` 可以在求和时执行。这样只需要保留供绘制和求和共用的 `lamps`。

图像可以在函数内创建、传参和返回。下面的函数来自灯笼示例。调用者拿到 `layer` 后就可以对它采样。

```cpp
cpu Image<vec4> illuminate(Array<Lamp> visibleLights) {
    Image<vec4> layer(vec4(0));
    Depth z(1);
    draw(visibleLights, &layer, &z);
    return layer;
}
```

`Array<T>` 按值传递。CPU 上 `Array<int> b = a;` 之后修改 `b` 不影响 `a`，长度也随值保存。数组形参默认只读，可写形参和对应实参都标 `&`。图像、深度和网格的规则与数组相同。声明和 `clear` 决定图像的初始内容，绘制保留之前的结果。

二维和三维数组写作 `Array<float,2>`、`Array<float,3>`，形状跟着数组走，不用再传宽度，也不用手算 `y*w+x`。[heat.vg](examples/heat.vg) 的扩散步骤这样写：

```cpp
gpu void diffuse(Array<int,2> src, Array<int,2>& dst) {
    parallel for (int y, int x : range(src.length(0), src.length(1))) {
        int left  = x > 0 ? src[y,x-1] : 0;
        int right = x+1 < src.length(1) ? src[y,x+1] : 0;
        int up    = y > 0 ? src[y-1,x] : 0;
        int down  = y+1 < src.length(0) ? src[y+1,x] : 0;
        dst[y,x] = (4*src[y,x] + left + right + up + down) / 8;
    }
}
```

每一维各自检查越界，`src[1,-1]` 不会悄悄读到上一行的末尾。上面五次读取由编译器证明不越界，没有检查。写入 `dst[y,x]` 取决于两个数组的形状，运行时在派发前比较一次，`dst` 够大就用不检查的着色器，否则逐次检查。`reshape(a,h,w)` 和 `flatten(p)` 在一维与多维之间转换。规则见[规范 5.3 节](spec.md#s5)。

## 两台相机，各自保留历史

在 [views.vg](examples/views.vg) 中，`prepare` 返回一个新数组，`measure` 返回一个整数。两次调用可以共用输入和函数。

```cpp
gpu Array<Lamp> prepare(Array<Seed> world, Camera c) {
    Array<Lamp> projected = map(world, project, c);
    return filter(projected, visible, c);
}
gpu int measure(Array<Lamp> items) { return sum(map(items, weight)); }
```

在主循环外声明 `Array<int> history(2);`。每帧先准备左图，再准备右图，绘制时故意反过来。

```cpp
Array<Lamp> a = prepare(seeds, west);
int wa = measure(a);
Array<Lamp> b = prepare(seeds, east);
int wb = measure(b);

int prevA = history[0];
int prevB = history[1];
adapt(wa, wb);
Image<vec4> right = render(b, east, prevB, history[1]);
Image<vec4> left = render(a, west, prevA, history[0]);
```

`adapt` 在 GPU 上用四分之三的旧值和四分之一的新权重更新各自的历史，取最接近的整数。更新后，`prevA` 仍是更新前的左路读数，`history[0]` 已经是新读数。片元用两者的平均值计算本帧曝光。

函数实参从左到右各求值一次。只把 `int` 或 `float` 转交给 GPU 时，即使经过 CPU 局部变量、参数或返回值，也可以保留在 GPU 上。正常运行的 `host_reads=0` 表示 CPU 没有读取这些数据。运行时仍可能在设备上复制旧值。在循环里加一行 `print(prevA);`，每帧就会多一次读取。CPU 运算和条件判断同样需要实际的值。

同样的规则适用于 `parallel for (int i : range(n))`。当 `n` 来自筛选长度时，GPU 复用已有的派发参数。当它来自整数归约或数组元素时，GPU 先检查次数，再生成间接派发参数。负数、超过设备上限的次数和越界访问都会报错。可运行的对照见[值传递测试](tests/test_values.py)。

| 想了解的行为 | 示例 |
|---|---|
| 在 CPU 与 GPU 调用之间修改同一数组 | [chain.vg](examples/chain.vg) |
| 从普通循环识别逐元素计算，合并多个输入 | [loops.vg](examples/loops.vg) · [graph.vg](examples/graph.vg) |
| 求和、最大值、点积与前缀和 | [reduce.vg](examples/reduce.vg) · [scan.vg](examples/scan.vg) |
| 用前缀和压缩数组，让后续计算使用实际长度 | [compact.vg](examples/compact.vg) · [filter.vg](examples/filter.vg) |
| 从光源和相机分别绘制，生成动态阴影 | [courtyard.vg](examples/courtyard.vg) · [live.vg](examples/live.vg) |
| 将多个物体画进同一张图，独立重置深度 | [sail.vg](examples/sail.vg) · [split.vg](examples/split.vg) |
| 筛选实例、绘制、采样和呈现 | [lanterns.vg](examples/lanterns.vg) |
| 读取 PNG 作为纹理，再用循环处理画面 | [floor.vg](examples/floor.vg) |
| 贴图、阴影、多重采样和 96 盏灯 | [room](examples/room/main.vg) |
| 圆形灯的柔和阴影，离物体越远越宽 | [soft-shadows.vg](examples/soft-shadows.vg) |
| 水面模拟带动一百万个光点，保留跨帧历史 | [flow](examples/flow/main.vg) |
| 延迟渲染，用循环计算遮蔽、灯光和泛光 | [deferred](examples/deferred/main.vg) |
| 逐级计算最近表面，让屏幕空间反射跳过空处 | [reflections.vg](examples/reflections.vg) |
| 多层图像存放 G-buffer、三级阴影图和立体的雾 | [gbuffer.vg](examples/gbuffer.vg) |
| 按顺序混合的烟、叠加的火星和文字 | [sparks](examples/sparks/main.vg) |
| 保存跨帧历史，分别调节两路曝光 | [views.vg](examples/views.vg) |

`room`、`flow`、`deferred` 和 `sparks` 各有一份[手写的 C++ Vulkan 版本](tests/bench/hand/README.md)画同样的场景。VG 版的代码少三到五成。GPU 时间为手写版的 0.87 至 1.10 倍。RTX 上的帧间隔为 0.92 至 1.19 倍，因为 VG 显示每一帧前要确认没有下标越界。见[实测记录](tests/bench/results.md)。

## 查看编译器做了什么

用 `--dump-logical` 查看选择后端之前的类型、依赖和循环。用 `--dump-ir` 查看具体目标的改写和批次。在 [filter.vg](examples/filter.vg) 上，公共表示记录有效长度的来源，Vulkan 版本还会分配派发参数并拆分扫描。

```sh
python demo.py filter.vg --dump-logical
python demo.py filter.vg --target cpu-ref --dump-ir
python demo.py loops.vg --dump-ir
python demo.py loops.vg --dump-ir --no-fuse
```

比较两份输出中的 `definitions` 和 `batch`。前者解释每次读取依赖哪次写入，后者列出实际提交的批次。`loops.vg` 默认把两个循环合并为一次派发，省去中间数组。关闭融合后保留两个循环，结果同为 `129`。

Vulkan 的计算着色器每组运行 128 个线程，沿最后一维连续取迭代。`range(h,w)` 循环用到图像时，每组改为 16×8 的一块像素，因为图像在显存中按块存放。`h` 的上限因此是设备第二维的组数乘 8，常见为 524280，超出报告 `E0202`。[编译器](compiler/collectives.py) 用同一个 `GROUP_SIZE` 生成着色器和 `plan.txt` 的首行。升级运行时后，旧计划缺少这一行，需重新构建应用或模块。

当内层循环从零逐项遍历只读记录数组、上界为该数组的长度，且每次迭代多次读取同一条不超过 32 字节的记录时，编译器可一次预取 8 条记录，按原顺序计算，末尾不足 8 条的部分沿用原循环。

`sum`、`dot`、`max` 和 `scan` 接收数组参数时与使用全局数组一样快。不超过 128 项时一次派发就写出结果。较大的归约先按组计算，再用一组合并。较大的扫描在派发时按长度选择层数，各层共用同一组着色器。输入是筛选结果时，主机按容量安排派发，GPU 按有效长度停止，不必先把长度读回 CPU。性能对照见 [tests/bench](tests/bench/)。

`--reference` 让 GPU 按 [VG 流库](lib/streams.vg) 中的定义逐项计算整数 `sum` 和 `scan`，也会切换筛选内部的整数扫描，并始终使用带下标检查的着色器。这个选项与 `--no-fuse` 相互独立。以下命令在固定时间步下生成两张可直接比较的第 12 帧图像。

```powershell
.\run.cmd views.vg --headless --frames 12 --out build/default
.\run.cmd views.vg --headless --frames 12 --reference --no-fuse --out build/reference
```

[编译器](compiler/spirv.py)直接写出全部计算、顶点和片元着色器的 SPIR-V，并附上 VG 文件名和行号，不需要 `glslc`。

- [编译器](compiler/) 解析源码、检查类型、推导有效长度和数据依赖，再[按目标改写](compiler/targets.py)。[CPU 参考目标](compiler/compute.py) 生成 C++ 循环，[Vulkan](compiler/codegen.py) 生成着色器和执行计划。[LLVM 后端](compiler/aot.py) 为 `vulkan`、`native` 和全部 C++ 模块生成 CPU 机器码。
- [lib/](lib/) 用 VG 实现数学函数（[math.vg](lib/math.vg)）、数组点积、稳定压缩、排他前缀和 `exclusive(src, &dst)`、按键累加 `scatterAdd(keys, values, &bins)`、相机投影、光栅化接口和实例绘制。
- [运行时](runtime/) 管理宿主会话和实参绑定。各目标负责存储、执行和同步。
- [assets/](assets/) 包含庭院网格生成器和示例画面。
- [tests/](tests/) 覆盖编译器语义、GPU 计算、图像结果和生命周期。

## 如何定位错误

当长度为 4 的数组被访问到下标 4 时，错误会指向原始 VG 表达式。下面是一次跨文件调用中第 2 帧的诊断。迭代号从 0 开始，`i` 为 3，`delta` 为 1。

```text
VG E0201  GPU array index out of bounds (index 4, length 4)
  step.vg:3:27 in step()
            if (i>0) dst[i] = src[i+delta];
                              ^
  frame 2
  iteration 3
  called from app.vg:4:5 in run()
  called from app.vg:13:9 in main()
```

一次报告一个真实故障。多个并行迭代同时越界时，不保证哪一个先被报告。图形访问可显示出错像素或顶点。查看 `--dump-ir` 输出时，可通过 `site` 编号将 `valid` 或 `checked_count` 检查对应到 VG 源码。详见[错误类别和观察边界](spec.md#s10)。

## 测试与当前限制

[独立参考实现](tests/reference.py) 直接解释标量与数组子集的源码。[差分工具](tests/differential.py) 将它的输出和错误与 `cpu-ref`、`vulkan`、`native` 比较。计算子集的参考验证可在没有 GPU 的环境中运行。第三条命令要求安装 llvmlite 并使用支持指定存储方式的 Vulkan 设备。

```powershell
python -m tests test_reference test_diagnostics test_differential
python -m tests.differential --targets cpu-ref --seeds 0 1
python -m tests.differential --targets cpu-ref vulkan native --extended
```

默认使用 8 个固定种子和一组固定案例。更换 `--seeds` 可以复现随机程序。扩展验证还会切换 Vulkan 的融合、存储和整数集合算法。数值或错误前缀不匹配时，保留原程序和缩减程序到 `build/differential/`。比较方法及参考子集见[规范第 11 节](spec.md#s11)。

未设置 `VG_TEST_VULKAN` 时，`python -m tests test_targets` 验证编译器和 CPU 参考目标，热扩散测试额外需要 libpng 和 zlib。将该变量设为设备名子串后，热扩散和流体测试会同时运行 `cpu-ref` 和 `vulkan`。

```powershell
$env:VG_TEST_VULKAN = 'RTX'
$env:VG_TEST_ALL_FRAMES = '1'
python -m tests test_native test_app test_targets test_fluid
```

Windows 上运行完整测试需要名称包含 `RTX` 的 Vulkan 设备、Khronos 验证层，以及热扩散应用使用的 libpng 和 zlib 开发文件。设备存储测试要求数组至少有一种兼容的、主机不可见的设备本地内存类型。llvmpipe 没有这种内存，运行绘制测试时设置 `VG_TEST_STORAGE=mapped`。

```powershell
.\vg.cmd test
# 也可以继续使用 .\run.cmd --test
```

测试分给多个进程，`python -m tests -j 4` 指定进程数，`python -m tests test_shapes.ShapesTest` 只运行指定的模块、类或方法。各项用时记在 `build/test-times.json`，下次先运行最慢的。测试开始时会更新启动器。`cpu-ref` 首次遇到一段新的 CPU 代码时，会编译对应的宿主程序，保存在 `build/vg-cpu-ref/hosts/`。再次运行时，如果这段代码、运行时源码和编译命令都没有变，就直接复用。GPU 测试仍会编译、验证着色器并在设备上执行。要清理宿主程序缓存，可以在程序退出后删除 `build/vg-cpu-ref/hosts/`。

变长数组支持继续筛选、`map`、`scan`、`sum`、按有效长度遍历和实例绘制。多输入计算在执行时比较各路长度，不同则报 `E0202`。只有 GPU 知道的长度由 GPU 比较，多一次很小的派发。同一个 GPU 函数内已知同源或已经比较过的长度不再比较。

整组计算可以通过具名数组参数写出结果，也可以返回数组或标量。CPU 和完整的 GPU 入口都能调用这类函数。GPU 入口可以把返回值绑定到局部变量，再交给后续循环。临时数组和结果的容量取自输入，输入的长度可以由 CPU 在运行时决定。容量在编译时已知的临时数组只分配一次，其余的在每次调用时从数组池取用。GPU 入口内 `filter` 的输入和输出不能是同一个变量。单个元素或片元不能发起整组计算。空集上的 `max` 尚无定义，变长 `max` 会报错。浮点归约在不同目标上的求值顺序可能不同，比较时要给出误差范围。

数组下标以当前有效长度为界。在 CPU 执行 `a[nextIndex()] += value();` 时，只求一次下标。若右侧改变了数组的有效长度，写回时会重新检查该下标。无条件逐项访问可以在启动前检查范围。分支只检查实际执行的访问，例如 `if (i < dst.length()) dst[i] = src[i];` 允许目标短于循环范围。GPU 可以延迟报告错误，但会在 CPU 取得计算结果、打印、呈现、进入下一帧、宿主写回或正常结束前检查此前未确认的工作。已经完成的输出保留，失败之后的输出不会发布。

每次并行迭代从循环入口的值开始，只能看见自己的后续写入。内层顺序循环也遵守这个规则。逐项加一和可证明各行互不重叠的行内读写可以就地执行。读取邻居时，既可调用 `diffuse(a,&a)`，也可像[流体求解器](examples/fluid/solver.vg)一样直接在同一数组上更新，VG 负责保留旧版本。两个迭代写同一元素会报告 `E0203`，包括重复键的 `+=`。要按键累加，用 `scatterAdd(keys, values, &bins)`，它合并重复键，`values` 可以是等长的整数数组或一个整数。编译器无法证明写入互斥时，由运行时检查。

当一次计算确定会覆盖固定长度数组的每个完整元素，并且没有任何别名需要旧值时，设备模式可以跳过清零和已经失效的待上传内容。部分写、字段写、读取旧值的原地更新仍保留原内容。详见[访问测试](tests/test_access.py)。
