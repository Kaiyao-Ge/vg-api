# Comparison of GPT-2

[中文](README.zh-CN.md)

The programs in this folder compare the example [examples/compute/gpt](../../../examples/compute/gpt/README.md) with PyTorch and [llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a). All implementations start from the same weights and batches. The comparison covers the output of each layer, the gradients, the state of the optimizer, the loss of 1,000 training steps, the speed and the amount of code. Run all commands in the root of the repository. The downloaded files and all results are in `build/stage27/`.

## Contents

| Path | Contents |
|---|---|
| [first](first), [runnable](runnable) | The complete first draft of the hand-written version, saved before it was compiled for the first time, and the first version that ran. Neither changes any more. `snapshot.py` checks their SHA-256 |
| [manual](manual) | The hand-written version after its numbers were checked. Its structure is close to `train_gpt2.c` |
| [library](library) | The checking program of the example. The example itself is the library made from the hand-written version |
| [reference.py](reference.py), [reference.c](reference.c), [reference.cu](reference.cu) | The three references: PyTorch, and the drivers for the C and the CUDA version of llm.c |
| [repro](repro) | The restrictions met during the port, one small program each. The file with the same name and `.ok.vg` is a form that works. `attempts.txt` records the builds and runs in order |
| [experiments](experiments) | Single measurements: array layouts, the order of loops, softmax over rows, sums by key, keeping old values, two models that take turns |
| [maintenance](maintenance) | The patches for two changes of the model (one more layer, output weights of their own), and two that make the library faster |
| [measure](measure) | The programs with a clock |

## Numbers

You need a Python with PyTorch and NumPy, and GCC. The compiler options are those of the Makefile of llm.c, without OpenMP. The first command downloads the specified version of llm.c and Tiny Shakespeare, checks their SHA-256 and writes the weights and the batches.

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

[verify.py](verify.py) uses PyTorch on the CPU as the reference. It runs one step each from the states of PyTorch before steps 1 and 10, and compares all values of the forward pass, the gradients and both running means. The weights are checked against the gradients of the implementation itself and against those of the reference. It also checks the losses and the validation loss of 10 steps from the initial weights, the decay of every weight, the sums of the rows of probabilities, that a change in one row of the input leaves the other rows as they were, and gradients from central differences. The weights after these 10 steps have no limit, their differences are written to `drift.txt` in `build/stage27/runs/`.

`verify.py vulkan/library --long` trains the main configuration for 1,000 steps and compares the losses with PyTorch.

[standalone.py](standalone.py) checks the standalone program: overfitting a small text and predicting its 8 bytes one by one, continuing from the state after step 7, greedy generation and wrong input. With `--long` it also trains for 1,000 steps.

```powershell
python -B tests/ports/gpt/standalone.py vulkan/library --long
python -B tests/ports/gpt/repro/run.py
```

## Changing the model

`exercise.py` copies a version, applies a patch and builds it. The environment variable `GPT_EXERCISE` makes the inputs, the references and the checks use the changed model:

```powershell
$env:GPT_EXERCISE = 'layers'    # or untied
python -B tests/ports/gpt/prepare.py
python -B tests/ports/gpt/exercise.py layers library
python -B tests/ports/gpt/verify.py torch
python -B tests/ports/gpt/verify.py vulkan/library
Remove-Item Env:GPT_EXERCISE
```

`exercise.py products library` builds a version that transposes the weights before each product. Its names are `vulkan/products` and `native/products`. `exercise.py optimized library` also rewrites the attention, with `optimized` in place of `products` in the names.

## Speed and amount of code

[timing.py](timing.py) trains for 60 steps from the same start and measures the last 50. The versions run in rotating order, each in a new process in every round. The loss of each step stays on the GPU and is read back once at the end. Do not run other programs while measuring: the time of PyTorch depends on how fast the CPU starts its calls, and grows if the CPU is busy. `cuda+foreach` and `cuda+fused` use these two options of AdamW in PyTorch.

```powershell
python -B tests/ports/gpt/timing.py --build vulkan/runnable vulkan/manual vulkan/library
python -B tests/ports/gpt/timing.py vulkan/runnable vulkan/manual vulkan/library vulkan/products vulkan/optimized cuda cuda+fused
python -B tests/ports/gpt/timing.py --stats vulkan/library
python -B tests/ports/gpt/timing.py --memory vulkan/library cuda
python -B tests/ports/gpt/lines.py
```

[lines.py](lines.py) counts the lines of code of each version by purpose.

## The CUDA version of llm.c

It runs on Linux or in WSL and needs `nvcc`. [llmc-cuda.patch](llmc-cuda.patch) makes three changes: the type of one parameter for CUDA 13, the same decay for all weights, and one comparison between a signed and an unsigned number. With the original comparison, a loop on the GPU does not end if the vocabulary is smaller than 4,092.

```sh
sh tests/ports/gpt/cuda.sh
python3 -B tests/ports/gpt/verify.py llmc-cuda main
```

Times from WSL and from Windows are compared separately and are not converted into each other.

llm.c has the MIT license. The `LICENSE` in the folder of the example is the license of the original project.
