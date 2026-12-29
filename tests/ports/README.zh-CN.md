# 与原版项目比较

[English](README.md)

这里检查 `examples/compute` 中两组改写自开源项目的示例：[cuda-samples](../../examples/compute/cuda-samples/main.vg) 与 [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878)，[micrograd](../../examples/compute/micrograd/main.vg) 与 [karpathy/micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c)。所有命令在仓库根目录执行。

[GPT-2 对照](gpt/README.zh-CN.md)用 PyTorch 和 llm.c 核对字节模型的前向和反向结果、优化器状态及训练速度。

从源码构建 VG 后，可离线运行日常测试，核对示例输出。此项测试无需 NumPy 和上游项目。

```powershell
python -m tests test_ports
```

## 完整对照

请先从源码构建 VG，准备 NumPy 和编译 `clock.cpp` 的 C++ 编译器。第一条命令把指定版本的上游文件下载到 `build/ports/`，核对 SHA-256 并准备 NVIDIA 头文件。后面的命令运行 VG 程序和作为对照的 micrograd。要运行 [NVIDIA 原版](#nvidia-原版)，还需按下一节的说明构建。

只用 CPU 时，在构建循环和最后两条 Python 命令中都去掉 `vulkan`。用 Vulkan 时，`VG_TEST_VULKAN` 按设备名选择显卡，默认值为 `RTX`。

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

- [samples.py](samples.py) 用固定输入与 Python 和 NumPy 算出的结果逐项核对。求和、直方图所有桶和两个小矩阵乘积都须精确相等。两个较大矩阵的乘积与双精度结果比较，最大绝对误差须小于 0.001，相对 L2 误差小于 0.00001。上面的命令只核对结果，计时请加 `--rounds 31`。两种方式都会在 `build/ports/` 下写入按目标命名的 CSV 文件。
- [gradients.py](gradients.py) 运行上游两个表达式测试中使用 `Value` 的部分，无需 PyTorch。对两个小型网络，脚本将损失、梯度和更新后的权重与 micrograd 比较，再用中心差分复核参考梯度。预热后，每轮计时在相同权重下重复前向和反向计算。更新权重在计时结束后进行。

## NVIDIA 原版

在 Linux 或 WSL 中可以同时运行 NVIDIA 的原版内核。`nvcc` 用来编译原版，VG 使用 Vulkan。

```sh
python3 -B tests/ports/upstream.py --fetch
d=build/ports
nvcc -std=c++17 -O3 -arch=native -Xcompiler=-Wall,-Wextra -isystem "$d/upstream" tests/ports/nvidia.cu -o "$d/nvidia"
./vg build tests/ports/measure.vg --native tests/ports/clock.cpp --target vulkan --out "$d/vulkan/measure"
OPENBLAS_NUM_THREADS=1 python3 -B tests/ports/samples.py vulkan nvidia --rounds 31
```

[nvidia.cu](nvidia.cu) 每次求和调用两次原版 `reduce6`，直方图也使用原版内核。矩阵各维度都能被 32 整除时，同时运行原版 `MatrixMulCUDA<32>` 和普通 CUDA 循环。31×33×17 用例在 CUDA 上只运行普通循环。

63、64、65 项求和、31×33×17 矩阵乘和所有键互异的直方图只核对结果。计时用例两边都预热一次，从发起计算计到 CPU 取得第一个输出值。完整输出的保存和核对在计时后进行。请用 `VG_TEST_VULKAN` 确保 Vulkan 和 CUDA 使用同一块显卡。

## 与原版的差别

- 原版的矩阵乘使用共享内存分块，VG 版每次迭代计算一个元素。
- 直方图的原版每个键占一个字节，VG 占四个字节。
- micrograd 的 VG 版把节点存放在数组中，用编号代替对象引用。它支持加、乘、ReLU、倒数及其组合，原版还支持任意实数幂。VG 版每次反向计算先清空梯度，原版会累积。

分发这些示例时保留各文件夹中的 `LICENSE`。
