# 计算标尺

[实测记录](results.md) 开头是第 19 至 21 阶段与手写 CUDA、18.4 的对照，接着是 18.4 两种生成着色器方式的对照和 18.3 与手写 CUDA、`ca931ca` 的对照，其后是 18.1 五个 VG 目标的历史数据。复测全部旧目标请使用标签 `vg-18.1-last-cuda`（`e0d60b6`）中的脚本和说明。

[手写 CUDA](hand.cu) 用 NVRTC 默认选项编译，由 [Python 标准库](hand.py) 调用 NVIDIA 驱动。指定 `VG_NVRTC` 为 NVRTC 动态库的绝对路径，确保同版本的 builtins 在旁边。可以在仓库根目录单独测量，无需 VG、LLVM 或 `nvcc`。Windows 下若尚未安装 NVRTC，可单独安装该组件。已有 NVRTC 时直接指定本机路径即可。

```powershell
python -m pip install --target build/bench-tools nvidia-cuda-nvrtc-cu12==12.9.86
$env:VG_NVRTC = (Resolve-Path build/bench-tools/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll).Path
python -B tests/bench/measure.py hand
```

## 四个画面程序

[scenes.py](scenes.py) 交替运行 `examples` 中的 `room`、`flow`、`deferred`、`sparks` 和[手写 Vulkan 版本](hand/README.md)。先按那里的说明构建手写版，参数是它的目录。需要 NumPy。

```powershell
python -B tests/bench/scenes.py build/hand
python -B tests/bench/scenes.py build/hand --device AMD --scenes room flow --frames 60
```

每个场景先跑三组，每次 300 帧，`--rounds` 和 `--frames` 可修改。输出 VG、手写版、手写版 `--wait` 的 `gpu` 和 `frame` 时间的中位数和 P95，以及 VG 与后两者之比，单位毫秒，含义见手写版的说明。各组结果再取中位数。然后比较第 1、2、10、30、60、120 帧的画面，给出最大差值，以及相差超过 1 级和 8 级（共 256 级）的像素数。RTX 5070 上约需两分钟。

`--references` 用手写版重新生成 `tests/scenes` 中的参考图，供 `tests/test_scenes.py` 使用。

## 与 VG 交替测量

每个目标各构建三个程序。只测 VG 时可省去 `hand`，无需 NVRTC。只测 Vulkan 时，构建和测量均只保留 Vulkan 一项。VG 编译依赖见[项目首页](../../README.md)。Vulkan 默认选择设备名含 RTX 的设备，可用 `VG_TEST_VULKAN` 指定。手写标尺选择 NVIDIA 设备 0。计时前关闭验证层和其他 GPU 任务。

```powershell
foreach ($t in 'vulkan','cpu-ref','native') {
    python -B vg.py build tests/bench/kernels.vg --native tests/ports/clock.cpp --target $t --out "build/bench/$t/kernels"
    python -B vg.py build tests/bench/temps.vg --target $t --out "build/bench/$t/temps"
    python -B vg.py build examples/fluid/main.vg --target $t --out "build/bench/$t/fluid"
}
python -B tests/bench/measure.py hand build/bench/vulkan build/bench/cpu-ref build/bench/native --out build/bench/results.json
python -B tests/bench/measure.py build/bench/vulkan --delta --cases small psum psum2
```

与旧版对照时，两棵源树各自构建自己的 `kernels.vg`，再用新版脚本交替测量。18.2 及更早的版本没有多维数组，18.4 及更早的版本没有 `scatterAdd`，`stencil2`、`matmul2` 和 `hist2` 只在新树上测。例如把 `ca931ca` 放到 `build/old`：

```powershell
git worktree add build/old ca931ca
```

在旧树中执行上面循环里 `vulkan` 的三条构建命令，再回到新树测量：

```powershell
python -B tests/bench/measure.py build/bench/vulkan build/old/build/bench/vulkan --cases small axpy stencil matmul psum psum2 gsum scan hist nbody temps fluid
python -B tests/bench/measure.py build/bench/vulkan --cases stencil2 matmul2 hist2
```

[参数归约和筛选后扫描](reductions.vg) 单独构建，默认不测。它只用一维数组，复制到旧树的 `tests/bench/` 后可照样构建和对照。

```powershell
python -B vg.py build tests/bench/reductions.vg --native tests/ports/clock.cpp --target vulkan --out build/bench/vulkan/reductions
python -B tests/bench/measure.py build/bench/vulkan --cases isum idot imax fsum fdot fmax pscan gscan kscan hscan
```

前六项是整数（`i`）和浮点（`f`）参数的 `sum`、`dot`、`max`，后四项依次为参数、全局、筛选后全部选中、约选中 43% 的 `scan`。输入都是 `i%7`，结果按公式精确核对。

脚本按参数顺序和逆序交替跑五组，`--rounds` 可修改组数。每组重置输入，预热一次并同步。[VG 程序](kernels.vg) 用 [tick](../ports/clock.cpp) 计时，手写 CUDA 用 `perf_counter_ns`。两者都包含提交和末尾等待，整数求和每轮还读回标量。手写标尺中的 Python 调用开销对短任务影响较大。`--delta` 改用程序输出的 `program_us`，以运行 k+1 次和 1 次的差除以 k。

`stencil2` 和 `matmul2` 是四邻域和矩阵乘的二维写法，与同一个手写 CUDA 内核比较。逐项更新与四邻域连续更新，其他内核重复读取同一输入。矩阵 A、B 分别用 `(i%13)/4`、`(i%11)/4`。n-body 从同一组 8192 个七浮点数的粒子出发，每轮算一步。整数求和与包含当前位置的扫描用 `i%7`，直方图用 `i%256`。手写求和每块处理 1024 项，递归归约到一个标量。扫描递归计算块偏移。手写直方图每轮清零后用原子加，VG 的 `hist` 每桶扫描所有键，`hist2` 清零后调用 `scatterAdd`。

逐项更新、四邻域、矩阵乘及扫描核对六个位置，n-body 核对六个粒子的三轴速度。整数按公式精确核对，包括直方图的 256 个桶。浮点与首个同输入结果比较，相对容差 10⁻⁵、绝对容差 10⁻⁸。流体默认网格运行 120 步，以 `program_us/120` 计时，另存档比较同目标的新旧字节。临时数组用例报告全部 400 轮的 `program_us`，核对结果 796 并记录池峰值与 Vulkan 分配次数。
