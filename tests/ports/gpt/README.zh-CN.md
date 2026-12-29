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
| [maintenance](maintenance) | 两次改模型的补丁（增加一层、输出权重独立），以及把库改快的两个补丁 |
| [measure](measure) | 带时钟的测量程序 |

## 数值

需要带 PyTorch 和 NumPy 的 Python，以及 GCC。编译选项取自 llm.c 的 Makefile，不启用 OpenMP。第一条命令下载指定版本的 llm.c 和 Tiny Shakespeare，核对 SHA-256，再写出权重和批次。

```powershell
python -B tests/ports/gpt/prepare.py --fetch
gcc -Ofast -march=native -DTESTING -Ibuild/stage27/upstream/llm.c tests/ports/gpt/reference.c -o build/stage27/bin/llmc.exe -lws2_32 -lm
foreach ($target in 'vulkan','native') {
    .\vg build tests/ports/gpt/manual/main.vg --target $target --out "build/stage27/bin/$target/manual"
    .\vg build tests/ports/gpt/manual/check.vg --target $target --out "build/stage27/bin/$target/manual-check"
    .\vg build examples/compute/gpt/main.vg --target $target --out "build/stage27/bin/$target/library"
    .\vg build tests/ports/gpt/library/check.vg --target $target --out "build/stage27/bin/$target/library-check"
}
foreach ($name in 'torch','llmc','cuda','vulkan/manual','native/manual','vulkan/library','native/library') {
    python -B tests/ports/gpt/verify.py $name
}
```

[verify.py](verify.py) 以 CPU 上的 PyTorch 为参考。它从 PyTorch 第 1 步和第 10 步之前的状态各运行一步，比较全部前向值、梯度和两组矩，权重则按各实现自己的梯度和参考的梯度分别核对。它还检查从初始权重连续训练 10 步的损失和验证损失、每个权重的衰减、概率的行和、修改一行输入后其他行是否不变，以及用中心差分得到的梯度。连续训练 10 步后的权重没有门槛，差异写入 `build/stage27/runs/` 中的 `drift.txt`。

`verify.py vulkan/library --long` 训练主配置 1,000 步，与 PyTorch 比较损失。

[standalone.py](standalone.py) 检查独立程序：小文本过拟合并逐个预测 8 个字节、从第 7 步的存档续训、贪心生成和错误输入。加 `--long` 时另外训练 1,000 步。

```powershell
python -B tests/ports/gpt/standalone.py vulkan/library --long
python -B tests/ports/gpt/repro/run.py
```

## 改模型

`exercise.py` 复制一个版本，应用补丁并编译。环境变量 `GPT_EXERCISE` 让输入、参考和检查使用改过的模型：

```powershell
$env:GPT_EXERCISE = 'layers'    # 或 untied
python -B tests/ports/gpt/prepare.py
python -B tests/ports/gpt/exercise.py layers library
python -B tests/ports/gpt/verify.py torch
python -B tests/ports/gpt/verify.py vulkan/library
Remove-Item Env:GPT_EXERCISE
```

`exercise.py products library` 生成先转置权重再相乘的版本，名称是 `vulkan/products` 和 `native/products`。`exercise.py optimized library` 在此之外还改写注意力，名称中的 `products` 换成 `optimized`。

## 速度与代码量

[timing.py](timing.py) 从同一初态训练 60 步，测量后 50 步的时间。各版本轮换先后次序，每个版本在每轮中运行一个新进程。每步的损失留在 GPU 上，最后一次读回。测量时不要运行其他程序：PyTorch 的时间取决于 CPU 发起调用的速度，CPU 繁忙时会变长。`cuda+foreach` 和 `cuda+fused` 使用 PyTorch AdamW 的这两个选项。

```powershell
python -B tests/ports/gpt/timing.py --build vulkan/runnable vulkan/manual vulkan/library
python -B tests/ports/gpt/timing.py vulkan/runnable vulkan/manual vulkan/library vulkan/products vulkan/optimized cuda cuda+fused
python -B tests/ports/gpt/timing.py --stats vulkan/library
python -B tests/ports/gpt/timing.py --memory vulkan/library cuda
python -B tests/ports/gpt/lines.py
```

[lines.py](lines.py) 按用途统计每个版本的代码行数。

## llm.c 的 CUDA 版

在 Linux 或 WSL 中运行，需要 `nvcc`。[llmc-cuda.patch](llmc-cuda.patch) 改三处：一个参数的类型适配 CUDA 13；所有权重使用相同的衰减；修正一处有符号数与无符号数的比较，词表小于 4,092 时原来的比较使 GPU 循环不结束。

```sh
sh tests/ports/gpt/cuda.sh
python3 -B tests/ports/gpt/verify.py llmc-cuda main
```

WSL 与 Windows 的时间分开比较，不互相换算。

llm.c 使用 MIT 许可，示例文件夹中的 `LICENSE` 是原项目的许可。
