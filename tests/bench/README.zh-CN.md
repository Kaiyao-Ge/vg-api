# 性能对照

[English](README.md)

这个文件夹用来比较 VG 和手写程序的速度。同一个计算或画面各有两个版本，一个用 VG 写，一个手写，在同一台电脑上交替运行：

- 图形程序与[手写 Vulkan 版本](hand/README.zh-CN.md)比较。
- 计算程序与[手写 CUDA 版本](hand.cu)比较。

结果见[实测记录](results.zh-CN.md)。下面说明怎样重复这些测量，所有命令在仓库根目录执行。

## 手写 CUDA

[手写 CUDA](hand.cu) 由 NVRTC 编译，默认不加编译选项。[hand.py](hand.py) 只用 Python 标准库，通过 NVIDIA 驱动运行它。环境变量 `VG_NVRTC` 是 NVRTC 动态库的绝对路径，同版本的 `nvrtc-builtins` 动态库须在同一个文件夹。单独测量手写 CUDA 时只需要 Python、驱动和 NVRTC。实测记录使用 NVRTC 13.0。电脑上没有 NVRTC 时可以安装 12.9 版：

```powershell
python -m pip install --target build/bench-tools nvidia-cuda-nvrtc-cu12==12.9.86
$env:VG_NVRTC = (Resolve-Path build/bench-tools/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll).Path
python -B tests/bench/measure.py hand
```

环境变量 `VG_NVRTC_OPTIONS` 指定编译选项，多个选项用空格隔开。例如测量除法和开方不按精确舍入时的 n-body：

```powershell
$env:VG_NVRTC_OPTIONS = '-prec-div=false -prec-sqrt=false'
python -B tests/bench/measure.py hand --cases nbody
$env:VG_NVRTC_OPTIONS = ''
```

## 四个图形程序

[scenes.py](scenes.py) 交替运行 `examples` 中的 `room`、`flow`、`deferred`、`sparks` 和[手写 Vulkan 版本](hand/README.zh-CN.md)。先按那里的说明构建手写版，参数是它的目录。需要 NumPy。

```powershell
python -B tests/bench/scenes.py build/hand
python -B tests/bench/scenes.py build/hand --device AMD --scenes room flow --frames 60
```

每个场景默认交替跑 3 轮，每轮 300 帧，可以用 `--rounds` 和 `--frames` 修改。实测记录在 RTX 5070 上用了 `--rounds 5`。脚本输出 VG、手写版和手写版 `--wait` 的 `gpu` 与 `frame` 时间，包括中位数和 P95，单位毫秒，含义见手写版的说明。各轮再取中位数，并算出 VG 与两种手写版的倍数。然后比较第 1、2、10、30、60、120 帧的画面，给出最大差值，以及相差超过 1 级和 8 级（共 256 级）的像素数。RTX 5070 上约需两分钟。

`--references` 用手写版重新生成 `tests/scenes` 中的参考图，供 `tests/test_scenes.py` 使用。

## 与 VG 交替测量

每个目标各构建三个程序。只测 VG 时省去 `hand`，这时不用 NVRTC。只测 Vulkan 时，构建和测量都只写 Vulkan 一项。编译 VG 的方法见[安装](../../docs/install.zh-CN.md)。Vulkan 默认选择设备名含 RTX 的设备，可用 `VG_TEST_VULKAN` 指定。手写 CUDA 选择 NVIDIA 设备 0。计时前关闭验证层和其他 GPU 任务。

```powershell
foreach ($t in 'vulkan','native') {
    .\vg build tests/bench/kernels.vg --native tests/ports/clock.cpp --target $t --out "build/bench/$t/kernels"
    .\vg build tests/bench/temps.vg --target $t --out "build/bench/$t/temps"
    .\vg build examples/simulation/fluid/main.vg --target $t --out "build/bench/$t/fluid"
}
python -B tests/bench/measure.py hand build/bench/vulkan build/bench/native --out build/bench/results.json
python -B tests/bench/measure.py build/bench/vulkan --delta --cases small psum psum2
```

要与 VG 的旧版本比较，用 `git worktree` 取出旧版本，在那里构建同样的程序，再把两个文件夹一起交给 `measure.py`。

[对形参数组的归约和对筛选结果的扫描](reductions.vg)单独构建，默认不测。

```powershell
.\vg build tests/bench/reductions.vg --native tests/ports/clock.cpp --target vulkan --out build/bench/vulkan/reductions
python -B tests/bench/measure.py build/bench/vulkan --cases isum idot imax fsum fdot fmax pscan gscan kscan hscan
```

前六项对形参数组求 `sum`、`dot`、`max`，`i` 开头为整数，`f` 开头为浮点。后四项是 `scan`，输入依次为形参数组、全局数组、全部选中的筛选结果、约选中 43% 的筛选结果。输入都是 `i%7`，结果按公式精确核对。

脚本按参数顺序和逆序交替跑五组，`--rounds` 可修改组数。每组重置输入，预热一次并同步。[VG 程序](kernels.vg) 用 [tick](../ports/clock.cpp) 计时，手写 CUDA 用 `perf_counter_ns`。两者都包含提交和末尾等待，整数求和每轮还读回标量。手写 CUDA 中的 Python 调用开销对短任务影响较大。`--delta` 改用程序输出的 `program_us`，以运行 k+1 次和 1 次的差除以 k。

`stencil2` 和 `matmul2` 是四邻域和矩阵乘的二维写法，与同一个手写 CUDA 内核比较。逐项更新和四邻域每轮接着上一轮的结果计算，其他内核每轮读取同一份输入。矩阵 A、B 分别用 `(i%13)/4`、`(i%11)/4`。n-body 从同一组 8192 个七浮点数的粒子出发，每轮算一步。整数求和与包含当前位置的扫描用 `i%7`，直方图用 `i%256`。手写求和每块处理 1024 项，递归归约到一个标量。扫描递归计算块偏移。手写直方图每轮清零后用原子加，VG 的 `hist` 每桶扫描所有键，`hist2` 清零后调用 `scatterAdd`。

逐项更新、四邻域、矩阵乘及扫描核对六个位置，n-body 核对六个粒子的三轴速度。整数按公式精确核对，包括直方图的 256 个桶。浮点与首个同输入结果比较，相对容差 10⁻⁵、绝对容差 10⁻⁸。流体默认网格运行 120 步，以 `program_us/120` 计时，另外各写一份存档，要求同一目标的各个版本逐字节相同。临时数组用例报告全部 400 轮的 `program_us`，核对结果 796 并记录池峰值与 Vulkan 分配次数。
