# 与原版项目比较

[English](README.md)

这里检查 `examples/compute` 中两组改写自开源项目的示例：[cuda-samples](../../examples/compute/cuda-samples/main.vg) 与 [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878)，[micrograd](../../examples/compute/micrograd/main.vg) 与 [karpathy/micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c)。所有命令在仓库根目录执行。

示例 `gpt` 的对照见 [gpt](gpt/README.zh-CN.md)。

日常测试运行示例并核对输出，可以离线进行：

```powershell
python -m tests test_ports
```

## 完整对照

需要 NumPy。第一条命令下载指定版本的上游文件并核对 SHA-256，文件和结果都在 `build/ports/`。

```powershell
python -B tests/ports/upstream.py --fetch
foreach ($target in 'vulkan','native') {
    foreach ($test in 'measure','graphs') {
        .\vg build "tests/ports/$test.vg" --native tests/ports/clock.cpp --target $target --out "build/ports/$target/$test"
    }
}
python -B tests/ports/samples.py vulkan native
python -B tests/ports/gradients.py vulkan native --rounds 31
```

- [samples.py](samples.py) 用固定的随机输入检查求和、矩阵乘和直方图的完整结果。整数逐项相等。较大的矩阵与双精度结果比较，最大绝对误差须小于 0.001，相对 L2 误差小于 0.00001。
- [gradients.py](gradients.py) 运行上游的表达式测试和两个小型网络，比较损失、梯度和更新后的参数，并用中心差分独立复核梯度。

## NVIDIA 原版

在 Linux 或 WSL 中可以同时运行 NVIDIA 的原版内核。`nvcc` 用来编译原版，VG 使用 Vulkan。

```sh
python3 -B tests/ports/upstream.py --fetch
d=build/ports
nvcc -std=c++17 -O3 -arch=native -Xcompiler=-Wall,-Wextra -isystem "$d/upstream" tests/ports/nvidia.cu -o "$d/nvidia"
./vg build tests/ports/measure.vg --native tests/ports/clock.cpp --target vulkan --out "$d/vulkan/measure"
OPENBLAS_NUM_THREADS=1 python3 -B tests/ports/samples.py vulkan nvidia --rounds 31
```

[nvidia.cu](nvidia.cu) 调用原版的 `reduce6`、`MatrixMulCUDA<32>` 和直方图内核，另有一份普通写法的矩阵乘。两边都预热一次，再测量从发起计算到 CPU 取得第一个结果的时间。确认 Vulkan 和 CUDA 使用同一块显卡，可以用 `VG_TEST_VULKAN` 指定 Vulkan 设备。

## 与原版的差别

- 原版的矩阵乘使用共享内存分块，VG 版每次迭代计算一个元素。
- 直方图的原版每个键占一个字节，VG 占四个字节。
- micrograd 的 VG 版把节点存放在数组中，用编号代替对象引用。它支持加、乘、ReLU、倒数及其组合，原版还支持任意实数幂。VG 版每次反向计算先清空梯度，原版会累积。

分发这些示例时保留各文件夹中的 `LICENSE`。
