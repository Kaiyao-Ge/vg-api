# GPT-2 for bytes

[中文](README.zh-CN.md)

This example trains a small GPT-2 in VG and then continues a text with it. The structure of the model and the backward pass follow `train_gpt2.c` of Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a), whose [MIT license](./LICENSE) is kept. The vocabulary is the 256 bytes, so no tokenizer is needed. The forward pass, the backward pass, the optimizer, the batches and the state file are written in VG and run on both targets, `vulkan` and `native`.

## Running it

The `main` configuration takes a plain text file. It uses the first nine tenths of the bytes for training and the rest for validation. The commands use [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt), saved as `input.txt`. Run them in the downloaded folder `vg` or in the root of the repository:

```powershell
.\vg run examples/compute/gpt/main.vg -- train main 1000 input.txt gpt.f32
```

At the start and after every 100 steps, the program prints the mean loss on the validation text in nat per byte. At the end it saves the weights and the state of the optimizer in `gpt.f32`. The loss is about 5.5 with random weights and about 2.2 after 1,000 steps. A model of this size only learns common letters and words. It does not write proper sentences.

Continue from the saved state up to step 2,000 and write another file:

```powershell
.\vg run examples/compute/gpt/main.vg -- resume main 2000 input.txt gpt.f32 gpt2.f32
```

To update a state in place, pass the same path twice to `resume`. The program replaces the old file only after it has checked the new state and written and closed a temporary file in the same folder. The state stores up to 16,777,215 updates.

Continue `ROMEO:`, always with the most likely byte. The program prints the values of the bytes, one per line. The second command turns them into text:

```powershell
$out = .\vg run examples/compute/gpt/main.vg -- generate main gpt.f32 "ROMEO:" 100
-join ($out -match '^\d+$' | ForEach-Object { [char][int]$_ })
```

`validate main input.txt gpt.f32` only computes the validation loss. The configuration `main` has 120,576 weights: 2 layers, 4 heads, 64 channels, and batches of 16 sequences with 64 bytes each. Change these numbers in `config` in `data.vg`. The number of channels must be a multiple of the number of heads. Each part of the UTF-8 text must hold a full batch plus its last target byte. With the defaults, `main` needs at least 10,241 bytes after `readText` converts CRLF to LF on Windows.

For a quick test, `smoke` takes exactly two lines of five bytes each, both ending in LF, for example `ababa\nbabab\n`. It uses the same batch for training and validation.

## Files

| File | Contents |
|---|---|
| [layers.vg](layers.vg) | The forward and backward pass of each layer, and AdamW. Usable for other models built from these layers |
| [gpt.vg](gpt.vg) | The model: arrangement of the weights, forward pass, loss, backward pass, initial weights |
| [data.vg](data.vg) | Configurations, batches, validation, the next byte of a text, the state file |
| [main.vg](main.vg) | The command line |

All weights are in one array with one dimension. The weights of all layers of one kind are stored together. A layer function receives the position `at` where this kind starts and the number `l` of the layer. The optimizer updates all weights in one loop. Activations are stored as `[layer, row, channel]`, where a row is one position of one sequence. VG has no automatic differentiation. Next to each forward function is a backward function written by hand, for example `linear` and `linearBack`. A new kind of layer needs both functions. In `gpt.vg` it also needs a position of its weights (`Layout`), its activations (`Activations`), initial weights, and the calls in `forward` and `backward`.

[tests/ports/gpt](../../../tests/ports/gpt/README.md) compares the numbers and the speed with PyTorch and llm.c.
