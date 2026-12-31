# Byte-level GPT-2

<a id="gpt-2-for-bytes"></a>

[中文](README.zh-CN.md)

This example trains a small GPT-2 in VG and then continues a text with it. The structure of the model and the backward pass follow `train_gpt2.c` of Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a), whose [MIT license](./LICENSE) is kept. The vocabulary is the 256 bytes, so no tokenizer is needed. The forward pass, the backward pass, the optimizer, the batches and the state file are written in VG and run on both targets, `vulkan` and `native`.

## Running it

[Install VG](../../../docs/install.md) and run the PowerShell commands in the unpacked `vg` folder or the repository root after building from source. On Linux and macOS, use `./vg`. The default target requires Vulkan 1.3. To use the CPU, insert `--target native` before `--`.

For one CPU training step with the included performance guide, run the following command. It replaces any existing `gpt-demo.f32` in the current folder.

```powershell
.\vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
```

The `main` configuration takes a plain text file. It uses the first nine tenths of the bytes for training and the rest for validation. For the longer run below, download [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) and save it as `input.txt` in the current folder.

```powershell
.\vg run examples/compute/gpt/main.vg -- train main 1000 input.txt gpt.f32
```

The program reports validation loss at the start, every 100 updates and after the final update. Each report averages 16 batches in nats per byte. It always starts with the first validation batch and wraps around if there are fewer than 16 complete batches. On this text, expect about 5.5 with random weights and about 2.2 after 1,000 updates. At that point the model can reproduce common letters and words but struggles with complete sentences.

At the end, `train` saves the weights, both AdamW moments and the update count in `gpt.f32`. To start a new run from existing weights, append a file of raw little-endian 32-bit floats to the command as the last argument. It must contain exactly `layout(c).count` weights. The optimizer starts at step zero.

Continue from the saved state up to step 2,000 and write another file:

```powershell
.\vg run examples/compute/gpt/main.vg -- resume main 2000 input.txt gpt.f32 gpt2.f32
```

Use the same configuration and text for `resume`. The saved count selects the next training batch. The checkpoint contains no text. To update it in place, pass the same path twice. The program checks the new state, writes and closes a temporary file in the same folder, then replaces the old checkpoint. The maximum update count is 16,777,215.

Continue `ROMEO:` with the most likely next byte at each step. The prompt must be nonempty. The model uses at most the last 64 bytes with the default configuration. The program prints each new byte as a number on its own line. The second command decodes the bytes as UTF-8. An incomplete or invalid sequence may appear as a replacement character.

```powershell
$out = .\vg run examples/compute/gpt/main.vg -- generate main gpt.f32 "ROMEO:" 100
[Text.Encoding]::UTF8.GetString([byte[]]($out -match '^\d+$'))
```

To measure validation loss without training, run the following command.

```powershell
.\vg run examples/compute/gpt/main.vg -- validate main input.txt gpt.f32
```

The configuration `main` has 120,576 weights, 2 layers, 4 heads and 64 channels. Each batch contains 16 sequences of 64 bytes. Change these numbers in `config` in [data.vg](data.vg). The number of channels must be a multiple of the number of heads. Each part of the UTF-8 text must hold a full batch plus its last target byte. With the defaults, `main` needs at least 10,241 bytes after `readText` converts CRLF to LF on Windows.

For a quick CPU test, `smoke` takes exactly two lines of five bytes each, both ending in LF. The first four bytes on each line predict the last four. Training and validation use the same batch.

```powershell
[IO.File]::WriteAllText("$PWD/smoke.txt", "ababa`nbabab`n")
.\vg run examples/compute/gpt/main.vg --target native -- train smoke 2 smoke.txt smoke.f32
```

## Files

| File | Contents |
|---|---|
| [layers.vg](layers.vg) | The forward and backward pass of each layer, and AdamW. Usable for other models built from these layers |
| [gpt.vg](gpt.vg) | The model: arrangement of the weights, forward pass, loss, backward pass, initial weights |
| [data.vg](data.vg) | Configurations, batches, validation, the next byte of a text, the state file |
| [main.vg](main.vg) | The command line |

One flat array groups the weights by layer type. A layer function receives the starting offset `at` and the layer number `l`. The byte embedding and the output projection share weights, so both backward passes add to the same gradient before AdamW updates the array. Most activations use `[layer, row, channel]`, where a row is one position in a sequence. Attention scores and probabilities use `[layer × batch × head, query position, key position]`.

For repeated forward passes, `Columns t = prepare(c,w)` transposes the four groups of projection matrices and the output embedding. Each group packs all layers together, with adjacent output channels next to each other. Pass `t` to `forward(c,w,t,tokens)`, `validate` or `nextByte` while the weights stay fixed. Training refreshes `t` after every update. Generation prepares it once for the whole continuation. Checkpoints and the backward pass use the original array.

VG has no automatic differentiation. Each layer pairs a forward function with a hand-written backward function, for example `linear` and `linearBack`. To add a layer type, implement both functions and update `Layout`, `Activations`, the initial weights and the calls in `forward` and `backward` in [gpt.vg](gpt.vg).

[tests/ports/gpt](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.md) compares the numbers and the speed with PyTorch and llm.c.
