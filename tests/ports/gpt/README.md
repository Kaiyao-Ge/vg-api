# GPT-2 validation and benchmarks

<a id="comparison-of-gpt-2"></a>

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
| [maintenance](maintenance) | Patches for an extra layer, separate output weights and two historical matrix layout experiments |
| [measure](measure) | The programs with a clock |

## Numbers

Start with a [source build](../../../docs/install.md#compiling-from-source) of VG. The PowerShell example uses Windows, MinGW GCC for the llm.c reference, and a Python environment with PyTorch and NumPy available under `python -I`. The C build omits OpenMP. `prepare.py --fetch` downloads pinned sources and Tiny Shakespeare, checks SHA-256 and creates the weights and batches.

The scripts match Vulkan device names using `VG_TEST_VULKAN` (default `RTX`), for example `export VG_TEST_VULKAN="Apple M5"` on macOS with MoltenVK. Historical timings apply to the original hardware. On macOS, skip the CUDA comparisons and the Windows GPU memory sampler.

For CPU-only checks, keep just `native` in the first loop and remove the two `vulkan/` entries in the second. `torch` runs PyTorch on the CPU. With a CUDA-capable GPU and CUDA-enabled PyTorch, run `python -B tests/ports/gpt/verify.py cuda` separately.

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

[verify.py](verify.py) uses PyTorch on the CPU as the reference. For steps 1 and 10, it starts each implementation from the same pre-step state, compares intermediate values and gradients, then checks the weights and AdamW moments using both the implementation’s own gradients and the reference gradients. The CUDA version of llm.c overwrites activations. Its driver compares losses, parameter gradients and updates and skips the intermediate activation and generation checks.

A separate run trains from the initial weights. It checks training loss at steps 1 and 10 and, for `main`, validation loss before and after the ten updates. It records drift after steps 1 and 10 in `drift.txt` files below `build/stage27/runs/` without a pass threshold for weight drift. The `smoke` configuration also checks selected gradients by central differences.

`python -B tests/ports/gpt/verify.py vulkan/library --long` trains `main` for 1,000 updates. It prints validation losses and the largest difference in training loss relative to PyTorch. The pass criterion is a drop of at least 0.25 in the implementation’s own validation loss by update 1,000.

[standalone.py](standalone.py) checks the standalone program: overfitting a small text and predicting its 8 bytes one by one, continuing from the state after step 7, greedy generation and wrong input. With `--long` it also trains for 1,000 steps. For CPU-only testing, use `native/library` and add `--target native` to `repro/run.py`.

```powershell
python -B tests/ports/gpt/standalone.py vulkan/library --long
python -B tests/ports/gpt/repro/run.py
```

## Changing the model

`exercise.py` uses Git to apply a patch to a temporary source copy and builds both targets, including timing programs that need a C++ compiler. Set `GPT_EXERCISE` to the same name as the first argument of `exercise.py` (`layers` or `untied`) so inputs, references and checks use the changed model.

```powershell
$env:GPT_EXERCISE = 'layers'    # or untied
python -B tests/ports/gpt/prepare.py
python -B tests/ports/gpt/exercise.py $env:GPT_EXERCISE library
python -B tests/ports/gpt/verify.py torch
python -B tests/ports/gpt/verify.py vulkan/library
Remove-Item Env:GPT_EXERCISE
```

The current example prepares the projections for all layers together whenever the weights change. The `untied` patch prepares the output projection from its own weights. The `products` and `optimized` patches reproduce earlier experiments in a temporary copy of all four model files. Both transpose each layer’s weights before each forward product. `optimized` also rewrites attention. The resulting programs are named `vulkan/products`, `native/products`, `vulkan/optimized` and `native/optimized`.

## Speed and amount of code

After `prepare.py --fetch`, leave `GPT_EXERCISE` unset. [timing.py](timing.py) builds VG programs with the C++ clock in [clock.cpp](../clock.cpp), so a C++ compiler must be available. Each of five rounds rotates the program order and starts a fresh process per implementation. Each process trains for 60 steps on one batch and times the last 50. Keep the CPU idle during GPU measurements because the host schedules the calls.

For a CPU comparison with PyTorch, run these commands.

```powershell
python -B tests/ports/gpt/timing.py --build native/library
python -B tests/ports/gpt/timing.py native/library torch
```

For Vulkan, `--build` creates the three named timing programs. The other two require Git and `exercise.py`, which patches a temporary source copy and builds both targets. Run all three build commands before timing the five versions. `--stats` estimates per-step counter changes by subtracting a 10-step run from a 60-step run and dividing by 50.

```powershell
python -B tests/ports/gpt/timing.py --build vulkan/runnable vulkan/manual vulkan/library
python -B tests/ports/gpt/exercise.py products library
python -B tests/ports/gpt/exercise.py optimized library
python -B tests/ports/gpt/timing.py vulkan/runnable vulkan/manual vulkan/library vulkan/products vulkan/optimized
python -B tests/ports/gpt/timing.py --stats vulkan/library
```

For an optional comparison with PyTorch on CUDA, `cuda+fused` and `cuda+foreach` select the corresponding AdamW implementations. The memory sampler requires Windows PowerShell and GPU process performance counters.

```powershell
python -B tests/ports/gpt/timing.py vulkan/library vulkan/optimized cuda cuda+fused
python -B tests/ports/gpt/timing.py --memory vulkan/library cuda
```

[lines.py](lines.py) counts lines by purpose. It reads both the `optimized` source copy from the commands above and the patched llm.c CUDA sources. Run it after `cuda.sh` below has prepared `build/stage27/cuda/` in the same checkout.

```powershell
python -B tests/ports/gpt/lines.py
```

## The CUDA version of llm.c

Run this separate reference on Linux or in WSL after `prepare.py --fetch`. It needs `patch`, `nvcc`, cuBLAS, cuBLASLt and NVML. Set `NVCC` if the compiler is outside `/usr/local/cuda/bin/`. The script recreates `build/stage27/cuda/`. [llmc-cuda.patch](llmc-cuda.patch) makes three changes: the type of one parameter for CUDA 13, the same decay for all weights, and one comparison between a signed and an unsigned number. With the original comparison, a loop on the GPU does not end if the vocabulary is smaller than 4,092.

```sh
sh tests/ports/gpt/cuda.sh
python3 -B tests/ports/gpt/verify.py llmc-cuda main
```

Times from WSL and from Windows are compared separately and are not converted into each other.

llm.c has the MIT license. The `LICENSE` in the folder of the example is the license of the original project.
