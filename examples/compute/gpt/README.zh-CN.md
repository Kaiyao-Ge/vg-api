# 字节级 GPT-2

[English](README.md)

本例用 VG 训练一个小型 GPT-2，再用它续写文本。模型结构和反向传播参照 Andrej Karpathy 的 [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) 中的 `train_gpt2.c`，保留其 [MIT 许可](./LICENSE)。词表是 256 个字节，不需要分词器。前向、反向、优化器、取批和存档都用 VG 编写，在 `vulkan` 和 `native` 两个目标上都能运行。

## 运行

[安装 VG](../../../docs/install.zh-CN.md) 后，在解压得到的 `vg` 文件夹或编译过的仓库根目录运行以下 PowerShell 命令。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。默认目标需要 Vulkan 1.3。用 CPU 时，在 `--` 之前加上 `--target native`。

用随包提供的英文版《性能与存储》在 CPU 上训练一步。命令会覆盖当前目录中已有的 `gpt-demo.f32`。

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

配置 `main` 读取一个纯文本文件，按字节将前九成用于训练，其余用于验证。要训练 1,000 步，请下载 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)，在当前目录存为 `input.txt`。

```powershell
.\vg run examples/compute/gpt/main.vg -- train main 1000 input.txt gpt.f32
```

程序在训练开始时、每更新 100 步后和最后一步结束时报告验证损失，单位为每字节多少 nat。每次从验证集的第一批开始，取 16 批求平均。如果完整批次不足 16 批，就从头循环取批。在这份文本上，随机权重的损失约为 5.5，训练 1,000 步后约为 2.2。此时模型能写出常见字母和单词，但还很难写出通顺的句子。

训练结束时，`train` 把权重、AdamW 的一阶和二阶矩以及已更新的步数存入 `gpt.f32`。要用已有权重开始新一轮训练，可在命令末尾追加一个权重文件的路径。文件按小端顺序存放恰好 `layout(c).count` 个 32 位浮点数，不带文件头。优化器从第 0 步开始。

从存档继续训练到第 2,000 步，写入另一个文件：

```powershell
.\vg run examples/compute/gpt/main.vg -- resume main 2000 input.txt gpt.f32 gpt2.f32
```

用 `resume` 续训时，请使用相同的配置和文本。程序根据已更新的步数选择下一批训练数据，存档不包含文本。要原地更新存档，给输入和输出指定同一路径。程序先检查新状态，在同一目录写入临时文件并成功关闭后才替换原存档。存档最多可记录 16,777,215 步。

以 `ROMEO:` 开头续写，每次取概率最大的字节。开头不能为空，默认配置每次最多读取最近的 64 个字节。程序逐行输出新生成的字节值，第二条命令按 UTF-8 解码。不完整或非法的字节序列可能显示为替换字符。

```powershell
$out = .\vg run examples/compute/gpt/main.vg -- generate main gpt.f32 "ROMEO:" 100
[Text.Encoding]::UTF8.GetString([byte[]]($out -match '^\d+$'))
```

如果只想计算验证损失，可以运行以下命令。

```powershell
.\vg run examples/compute/gpt/main.vg -- validate main input.txt gpt.f32
```

配置 `main` 有 120,576 个权重，2 层、4 个头、64 个通道，每批 16 个序列，每个序列 64 字节。可在 [data.vg](data.vg) 的 `config` 中修改这些数，通道数必须是头数的倍数。UTF-8 文本划分后，每段都要容纳完整一批及最后一个目标字节。默认的 `main` 至少需要 10,241 字节，在 Windows 上按 `readText` 把 CRLF 转为 LF 后的长度计算。

可以用 `smoke` 在 CPU 上快速测试。文本须恰好两行，每行五个字节，行末另加一个 LF。每行前四个字节分别预测后四个字节，训练和验证使用同一批数据。

```powershell
[IO.File]::WriteAllText("$PWD/smoke.txt", "ababa`nbabab`n")
.\vg run examples/compute/gpt/main.vg --target native -- train smoke 2 smoke.txt smoke.f32
```

## 文件

| 文件 | 内容 |
|---|---|
| [layers.vg](layers.vg) | 各层的前向与反向、AdamW。可以用于其他由这些层组成的模型 |
| [gpt.vg](gpt.vg) | 模型：权重的排列、前向、损失、反向、初始权重 |
| [data.vg](data.vg) | 配置、取批、验证、续写一个字节、存档 |
| [main.vg](main.vg) | 命令行 |

所有权重按层的种类连续存放在同一个一维数组中。层函数接收这一种层的起始位置 `at` 和层号 `l`。字节嵌入和输出投影共享权重，两处反向传播的梯度累加后，再由 AdamW 更新权重。多数激活值按 `[层, 行, 通道]` 存放，一行对应某个序列的一个位置。注意力分数和概率按 `[层 × 批内序列 × 头, 查询位置, 键位置]` 存放。

多次运行前向时，先用 `Columns t = prepare(c,w)` 转置四组投影矩阵和输出层共用的字节嵌入。每组一次处理所有层，让相邻输出通道在内存中连续。权重不变时，可以把同一个 `t` 传给 `forward(c,w,t,tokens)`、`validate` 或 `nextByte`。训练每次更新权重后重新准备，续写整段文本只需准备一次。存档和反向传播仍用原数组。

VG 没有自动求导，每层都有前向函数和手写的反向函数，例如 `linear` 与 `linearBack`。增加一种层时，两个函数都要写，再在 [gpt.vg](gpt.vg) 中补上权重位置（`Layout`）、激活值（`Activations`）、初始权重，以及 `forward` 和 `backward` 中的调用。

与 PyTorch 和 llm.c 的数值、速度对照见 [tests/ports/gpt](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.zh-CN.md)。
