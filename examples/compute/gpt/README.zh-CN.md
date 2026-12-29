# 字节级 GPT-2

[English](README.md)

本例用 VG 训练一个小型 GPT-2，再用它续写文本。模型结构和反向传播参照 Andrej Karpathy 的 [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) 中的 `train_gpt2.c`，保留其 [MIT 许可](./LICENSE)。词表是 256 个字节，不需要分词器。前向、反向、优化器、取批和存档都用 VG 编写，在 `vulkan` 和 `native` 两个目标上都能运行。

## 运行

配置 `main` 读取一个纯文本文件，按字节将前九成用于训练，其余用于验证。下列命令使用 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)，存为 `input.txt`，在下载的 `vg` 文件夹或仓库根目录中执行：

```powershell
.\vg run examples/compute/gpt/main.vg -- train main 1000 input.txt gpt.f32
```

程序在开始时和每 100 步后输出验证文本的平均损失，单位是 nat 每字节，结束时把权重和优化器状态存入 `gpt.f32`。随机权重的损失约为 5.5，训练 1,000 步后约为 2.2。这个规模的模型只学到常见的字母和单词，不能写出通顺的句子。

从存档继续训练到第 2,000 步，写入另一个文件：

```powershell
.\vg run examples/compute/gpt/main.vg -- resume main 2000 input.txt gpt.f32 gpt2.f32
```

要原地更新存档，给 `resume` 的输入和输出指定同一路径。程序先检查新状态，在同一目录写入临时文件并成功关闭后才替换原存档。存档最多可记录 16,777,215 步。

续写 `ROMEO:`，每次取概率最大的字节。程序逐行输出字节的数值，后一条命令把它们转成文字：

```powershell
$out = .\vg run examples/compute/gpt/main.vg -- generate main gpt.f32 "ROMEO:" 100
-join ($out -match '^\d+$' | ForEach-Object { [char][int]$_ })
```

`validate main input.txt gpt.f32` 只计算验证损失。配置 `main` 有 120,576 个权重：2 层、4 个头、64 个通道，每批 16 个序列，每个序列 64 字节。在 `data.vg` 的 `config` 中修改这些数，通道数必须是头数的倍数。UTF-8 文本划分后，每段都要容纳完整一批及最后一个目标字节。默认的 `main` 至少需要 10,241 字节，在 Windows 上按 `readText` 把 CRLF 转为 LF 后的长度计算。

快速测试用的 `smoke` 要求文本恰好两行，每行包含五个字节，行末另加一个 LF，例如 `ababa\nbabab\n`。训练和验证使用同一批数据。

## 文件

| 文件 | 内容 |
|---|---|
| [layers.vg](layers.vg) | 各层的前向与反向、AdamW。可以用于其他由这些层组成的模型 |
| [gpt.vg](gpt.vg) | 模型：权重的排列、前向、损失、反向、初始权重 |
| [data.vg](data.vg) | 配置、取批、验证、续写一个字节、存档 |
| [main.vg](main.vg) | 命令行 |

所有权重放在一个一维数组中。同一种层的权重连续存放，层函数接收这一种层的起始位置 `at` 和层号 `l`。优化器用一个循环更新全部权重。激活值按 `[层, 行, 通道]` 存放，一行对应某个序列的一个位置。VG 没有自动求导，每个前向函数旁边是手写的反向函数，例如 `linear` 与 `linearBack`。增加一种层时，两个函数都要写，再在 `gpt.vg` 中补上权重位置（`Layout`）、激活值（`Activations`）、初始权重，以及 `forward` 和 `backward` 中的调用。

与 PyTorch 和 llm.c 的数值、速度对照见 [tests/ports/gpt](../../../tests/ports/gpt/README.zh-CN.md)。
