# 用外部项目检验 VG

从仓库根目录操作，工具链见[项目首页](../../README.md)。日常测试只构建两个独立示例，并检查预期失败的用例。可选的完整对照需要 NumPy，首次获取上游文件时需要联网。脚本校验指定版本的 SHA-256，源文件和运行产物都在 `build/stage15/`。

## 保留的首稿和限制

| 上游 | VG 首稿 | 使用现有 VG 的做法 |
|---|---|---|
| [NVIDIA reduction](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) | [直接求和](../../examples/cuda-samples/first/reduction.vg) | [先分段](../../examples/cuda-samples/kernels.vg)再求和。Vulkan 已支持数组参数的整数 `sum` 并行归约，可以直接求和 |
| [NVIDIA matrixMul](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/matrixMul/matrixMul.cu) | [每次迭代计算一个元素](../../examples/cuda-samples/first/matrixMul.vg) | 同时算两列，复用左矩阵的值。没有复刻共享内存分块 |
| [NVIDIA histogram256](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/histogram/histogram256.cu) | [按键写入](../../examples/cuda-samples/first/histogram256.vg)只对唯一键安全 | 对重复键，每个桶独占一次迭代，扫描所有键。256 个桶需要 256N 次比较。整数计数也可以直接用 `scatterAdd(keys, 1, &bins)` |
| [micrograd 引擎](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/engine.py) 和[网络](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/nn.py) | [图持有数组](../../examples/micrograd/first/engine.vg) 在只读参数上写入，报 `E0103` | [工厂函数](../../examples/micrograd/engine.vg)返回含节点数组和计数的 `Tape`，`Tape&` 允许更新节点数组和计数，[训练](../../examples/micrograd/nn.vg)每行一个样本，支持两个输入、可变隐藏宽度和一个输出 |

NVIDIA 源码固定在 `0ec046d5`，micrograd 固定在 `7bc720e9`。分发相应示例时请保留 [NVIDIA 许可](../../examples/cuda-samples/LICENSE) 和 [micrograd 许可](../../examples/micrograd/LICENSE)。

`first/histogram256.vg` 使用普通读改写，运行前须保证键在 0 到 255 内、互不重复且桶已清零。[冲突规则](../../spec.md#s6) 仍适用于间接索引。重复键会触发 `E0203`，允许重复的输入请使用按桶扫描的实现。

每个 micrograd 节点有两个父槽，相同父节点可贡献两次。编号只在所属图内有效，用户负责区分不同图的整数编号。容量在建图时设定，超出时报错。每次反向计算清空梯度并重新播种，和上游连续调用时的累积行为有区别。使用显式函数，覆盖加、乘、ReLU、倒数和组合运算，未实现任意实数幂、运算符重载或通用网络容器。局部导数在前向时保存，更新参数后重建图。

## 快速回归

```powershell
$env:VG_TEST_VULKAN = 'RTX'
python -B -m unittest -v tests.test_ports
```

只测试 CPU 参考目标时可不设置 `VG_TEST_VULKAN`。[离线回归](../test_ports.py)使用独立分发目录。CUDA Samples 示例输出 `7, 3, 14, 32`。micrograd 在 `x=3` 时默认计算两次平方之和，加 `cubic` 后计算立方加平方，分别输出 `18, 12` 和 `36, 33`，随后打印训练前后损失。

## 三个 VG 目标和原版 micrograd

以下命令需要安装 [LLVM 原生构建依赖](../../README.md#可选的-llvm-原生构建)。省去构建和测试命令中的 `native` 即可只测 CPU 参考目标和 Vulkan。已有上游源码缓存时可省去 `--fetch`。

```powershell
python -B tests/ports/upstream.py --fetch
foreach ($target in 'cpu-ref','vulkan','native') {
    foreach ($test in 'measure','graphs') {
        .\vg.cmd build "tests/ports/$test.vg" --native tests/ports/clock.cpp --target $target --out "build/stage15/$target/$test"
    }
}
python -B tests/ports/samples.py cpu-ref vulkan native
python -B tests/ports/gradients.py cpu-ref vulkan native --rounds 31
```

[样例脚本](samples.py) 使用固定随机种子，整数和直方图逐项比较。矩阵包括 31 × 33 乘 33 × 17、32、256、512 方阵。小规模用精确二进制分数，大矩阵用一般 FP32 输入和独立 FP64 计算，要求最大绝对误差小于 0.001 且相对 L2 小于 0.00001。每次都检查完整结果，计时区间内只观察一个结果。

[梯度脚本](gradients.py) 运行[上游两组测试](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/test/test_engine.py)中的 micrograd 表达式，另用上游 MLP 复核两组参数、损失和梯度，以中心差分独立复核。无须 PyTorch。[交叉验证](graphs.vg) 从已完成反传的一层乘法提取父节点编号和真实贡献，以全唯一、单热点和五热点三组键比较频数、加权和以及反传梯度。贡献选用有正负号且能精确表示的二进制分数。

## NVIDIA 原版对照

在 Linux 或 WSL 中，`nvcc` 只用于编译 NVIDIA 原版标尺。VG 端用 Vulkan。请确认 Vulkan 与 CUDA 访问同一块 NVIDIA GPU，可用 `VG_TEST_VULKAN` 指定 Vulkan 设备名子串，默认 `RTX`。若系统只提供软件 Vulkan，可单独运行 `samples.py nvidia` 校验原版结果。另一个[手写 CUDA 标尺](../bench/README.md) 使用 NVRTC，可独立运行。

```sh
python3 -B tests/ports/upstream.py --fetch
d=build/stage15
nvcc -std=c++17 -O3 -arch=native -Xcompiler=-Wall,-Wextra -isystem "$d/upstream" tests/ports/nvidia.cu -o "$d/nvidia"
python3 -B vg.py build tests/ports/measure.vg --native tests/ports/clock.cpp --target vulkan --out "$d/vulkan/measure"
OPENBLAS_NUM_THREADS=1 python3 -B tests/ports/samples.py vulkan nvidia --rounds 31
```

[适配器](nvidia.cu) 调用原版 `reduce6` 两轮、`MatrixMulCUDA<32>` 或直方图的计数与合并内核。矩阵另有一份同循环的朴素 CUDA 对照。原版矩阵只运行完整的 32 × 32 分块，矩形尾块用朴素 CUDA 和 VG 验证。直方图原版每个键占一个字节，VG 占四个字节。

同一进程内预热一次，每轮从发起计算到 CPU 取得首个结果，含同步和必要的诊断检查。排除构建、进程初始化、输入准备、完整结果回读和文件输出。计时器分辨率为 1 微秒。CSV 含逐轮时间、中位数和 P95。

## 首次移植实测（第十五阶段）

提交 `0cd95df` 一并收录了第十四至十六阶段的改动和以下记录。测量使用第十五阶段的工作区，早于整数并行归约、CPU 驻留和 `Tape` 值语义。表中的 VG 一侧使用当时的 CUDA 目标。

2026-12-22，Windows 上的 CPU 参考、Vulkan 和 CUDA 各通过 23 组数值对照。整数结果完全相同。矩阵相对 L2 误差最大为 4.068 × 10⁻⁷。两组网络共 22 个参数，VG 和上游的梯度最大绝对差为 9.10 × 10⁻⁸。三种键分布的计数、加权和与反传结果逐项吻合。

下表为 WSL 同一块 RTX 5070 上的耗时中位数，单位为微秒。应用列取当时 31 轮测试的中位数，先运行 VG。GPU 列用 Nsight Systems 单独采集，预热后取 9 轮，每轮仅累加相应计算内核的时间。

| 输入 | VG 写法 | 应用 VG / NVIDIA | GPU VG / NVIDIA |
|---|---|---:|---:|
| 1,048,576 个整数 | 直接求和 | 20449 / 46 | 19781 / 5.57 |
| 同上 | 4096 个部分和再归约 | 198 / 46 | 114.80 / 5.57 |
| 512 方阵 | 每次算一个输出 | 390 / 178 | 305.90 / 112.28 |
| 同上 | 每次算两列 | 382 / 178 | 254.09 / 112.28 |
| 65,536 个均匀分布的键 | 逐桶扫描 | 1504 / 235 | 1381.10 / 3.26 |

当时 VG 使用默认 PTX 目标，NVIDIA 使用本机架构。朴素 CUDA 的矩阵内核为 153.62 微秒。短任务对调度尤其敏感，换序后 NVIDIA 归约的应用中位数从 46 变为 214 微秒。直方图的键宽与算法均不同，不能据此推算语言本身的固定开销。

另用 Nsight Systems 对照同一程序的 `train` 模式，唯一变化是 9 参数网络多做一次前向和反向传播。在两个进程都没有启动 CUDA 内核的情况下，多出 244 次上传、369 次下载，合计 4,452 字节。该用例可以直接检验运行时能否让纯 CPU 数据留在主机。
