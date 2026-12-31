# GPT-2 对照

[English](README.md)

这里把示例 [examples/compute/gpt](../../../examples/compute/gpt/README.zh-CN.md) 与 PyTorch 和 [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) 比较。各实现从相同的权重和批次出发，比较每层的输出、梯度、优化器状态、1,000 步训练的损失、速度和代码量。所有命令在仓库根目录执行，下载的文件和全部结果都在 `build/stage27/`。

## 目录

| 路径 | 内容 |
|---|---|
| [first](first)、[runnable](runnable) | 手写版在首次编译之前的完整首稿，以及第一次能运行的版本。两份都不再修改，`snapshot.py` 核对它们的 SHA-256 |
| [manual](manual) | 核对过数值的手写版，结构接近 `train_gpt2.c` |
| [library](library) | 示例的核对程序。示例本身是从手写版整理出的库 |
| [reference.py](reference.py)、[reference.c](reference.c)、[reference.cu](reference.cu) | 三份参考：PyTorch、llm.c 的 C 版和 CUDA 版的驱动 |
| [repro](repro) | 移植中遇到的限制，每项一个最小程序。同名的 `.ok.vg` 是能通过的写法。`attempts.txt` 按次序记录编译和运行 |
| [experiments](experiments) | 对数组布局、循环次序、分行 softmax、按键累加、旧值保留和两个模型交替运行的单项测量 |
| [maintenance](maintenance) | 增加一层、输出权重独立和两次历史矩阵布局实验的补丁 |
| [measure](measure) | 带时钟的测量程序 |

## 数值

先[从源码构建 VG](../../../docs/install.zh-CN.md#从源码编译)。下面的 PowerShell 示例使用 Windows 和 MinGW GCC，Python 环境需能在 `python -I` 下导入 PyTorch 和 NumPy。llm.c 的 C 版不启用 OpenMP。`prepare.py --fetch` 下载指定版本的源码和 Tiny Shakespeare，核对 SHA-256，生成权重和批次。

将 `VG_TEST_VULKAN` 设为 Vulkan 设备名的一部分（默认 `RTX`），例如在使用 MoltenVK 的 Mac 上运行 `export VG_TEST_VULKAN="Apple M5"`。历史计时结果仅适用于当时的测试平台。在 macOS 上请跳过 CUDA 对照和 Windows 显存采样。

只检查 CPU 时，第一个循环只保留 `native`，第二个循环去掉两个 `vulkan/` 项。`torch` 在 CPU 上运行 PyTorch。若显卡支持 CUDA 且安装了支持 CUDA 的 PyTorch，可另行运行 `python -B tests/ports/gpt/verify.py cuda`。

```powershell
python -B tests/ports/gpt/prepare.py --fetch
gcc -Ofast -march=native -DTESTING -Ibuild/stage27/upstream/llm.c tests/ports/gpt/reference.c -o build/stage27/bin/llmc.exe -lws2_32 -lm
foreach ($target in 'vulkan','native') {
    .\vg build tests/ports/gpt/manual/main.vg --target $target --out "build/stage27/bin/$target/manual"
    .\vg build tests/ports/gpt/manual/check.vg --target $target --out "build/stage27/bin/$target/manual-check"
    .\vg build examples/compute/gpt/main.vg --target $target --out "build/stage27/bin/$target/library"
    .\vg build tests/ports/gpt/library/check.vg --target $target --out "build/stage27/bin/$target/library-check"
}
foreach ($name in 'torch','llmc','vulkan/manual','native/manual','vulkan/library','native/library') {
    python -B tests/ports/gpt/verify.py $name
}
```

[verify.py](verify.py) 以 CPU 上的 PyTorch 为参考。从第 1 步和第 10 步开始前的相同状态分别运行一步，比较中间值和梯度，再用各实现自己的梯度和参考梯度分别核对权重与 AdamW 的两组矩。llm.c 的 CUDA 版会覆盖激活值，因此只比较损失、参数梯度和更新结果，跳过中间激活值和生成检查。

另一次运行从初始权重连续训练，核对第 1 步和第 10 步的训练损失。`main` 还核对这十次更新前后的验证损失。脚本将第 1 步和第 10 步之后的差异记入 `build/stage27/runs/` 下的 `drift.txt`，不以权重漂移判定是否通过。`smoke` 配置还用中心差分核对部分梯度。

`python -B tests/ports/gpt/verify.py vulkan/library --long` 对 `main` 训练 1,000 步。脚本输出验证损失，以及训练损失与 PyTorch 相差最大的数值。通过条件是该实现自己的验证损失在第 1,000 步时比初始值至少降低 0.25。

[standalone.py](standalone.py) 检查独立程序：小文本过拟合并逐个预测 8 个字节、从第 7 步的存档续训、贪心生成和错误输入。加 `--long` 时另外训练 1,000 步。只测 CPU 时，请改用 `native/library`，并给 `repro/run.py` 加 `--target native`。

```powershell
python -B tests/ports/gpt/standalone.py vulkan/library --long
python -B tests/ports/gpt/repro/run.py
```

## 改模型

`exercise.py` 用 Git 给临时源码副本打补丁，并构建两个目标，包含需要 C++ 编译器的计时程序。请把 `GPT_EXERCISE` 设为与 `exercise.py` 第一个参数相同的名称（`layers` 或 `untied`），让输入、参考和检查都使用改过的模型。

```powershell
$env:GPT_EXERCISE = 'layers'    # 或 untied
python -B tests/ports/gpt/prepare.py
python -B tests/ports/gpt/exercise.py $env:GPT_EXERCISE library
python -B tests/ports/gpt/verify.py torch
python -B tests/ports/gpt/verify.py vulkan/library
Remove-Item Env:GPT_EXERCISE
```

当前示例在权重变化后一次准备所有层的投影矩阵。`untied` 补丁让输出投影使用独立的权重。`products` 和 `optimized` 在四份模型文件的临时副本中复现早期实验，每次前向矩阵乘法前单独转置当前层的权重。`optimized` 还改写了注意力计算。生成的程序名为 `vulkan/products`、`native/products`、`vulkan/optimized` 和 `native/optimized`。

## 速度与代码量

先运行 `prepare.py --fetch`，计时时保持 `GPT_EXERCISE` 未设置。[timing.py](timing.py) 构建 VG 程序时会编译 [clock.cpp](../clock.cpp) 中的计时函数，需要 C++ 编译器。默认测量五轮，每轮轮换顺序并为每种实现启动新进程。各进程在同一批数据上训练 60 步，测量后 50 步。测 GPU 时尽量让 CPU 空闲，以免影响宿主发起调用的速度。

在 CPU 上与 PyTorch 比较时，运行以下命令。

```powershell
python -B tests/ports/gpt/timing.py --build native/library
python -B tests/ports/gpt/timing.py native/library torch
```

测 Vulkan 时，`--build` 生成命令中列出的三个计时程序。另两个需要 Git 和 `exercise.py`，该脚本给临时源码副本打补丁，再构建两个目标。先运行前三条构建命令，再测量五个版本。`--stats` 用 60 步与 10 步两次运行的计数差除以 50，估算每步增加的计数。

```powershell
python -B tests/ports/gpt/timing.py --build vulkan/runnable vulkan/manual vulkan/library
python -B tests/ports/gpt/exercise.py products library
python -B tests/ports/gpt/exercise.py optimized library
python -B tests/ports/gpt/timing.py vulkan/runnable vulkan/manual vulkan/library vulkan/products vulkan/optimized
python -B tests/ports/gpt/timing.py --stats vulkan/library
```

也可以选用 CUDA 上的 PyTorch 做对照。`cuda+fused` 和 `cuda+foreach` 分别选择对应的 AdamW 实现。内存采样需要 Windows PowerShell 和 GPU 进程性能计数器。

```powershell
python -B tests/ports/gpt/timing.py vulkan/library vulkan/optimized cuda cuda+fused
python -B tests/ports/gpt/timing.py --memory vulkan/library cuda
```

[lines.py](lines.py) 按用途统计代码行数。它会读取上面生成的 `optimized` 源码副本和打过补丁的 llm.c CUDA 源码。请先在同一份仓库中执行下文的 `cuda.sh`，生成 `build/stage27/cuda/` 后再运行。

```powershell
python -B tests/ports/gpt/lines.py
```

## llm.c 的 CUDA 版

先运行 `prepare.py --fetch`。这份独立的参考实现在 Linux 或 WSL 中运行，需要 `patch`、`nvcc`、cuBLAS、cuBLASLt 和 NVML。编译器不在 `/usr/local/cuda/bin/` 时，请设置 `NVCC`。脚本会重新创建 `build/stage27/cuda/`。[llmc-cuda.patch](llmc-cuda.patch) 改三处：一个参数的类型适配 CUDA 13；所有权重使用相同的衰减；修正一处有符号数与无符号数的比较，词表小于 4,092 时原来的比较使 GPU 循环不结束。

```sh
sh tests/ports/gpt/cuda.sh
python3 -B tests/ports/gpt/verify.py llmc-cuda main
```

WSL 与 Windows 的时间分开比较，不互相换算。

llm.c 使用 MIT 许可，示例文件夹中的 `LICENSE` 是原项目的许可。
