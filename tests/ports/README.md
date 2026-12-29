# Comparison with the original projects

[中文](README.zh-CN.md)

The programs in this folder check two groups of examples in `examples/compute` that are adapted from open-source projects: [cuda-samples](../../examples/compute/cuda-samples/main.vg) against [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878), and [micrograd](../../examples/compute/micrograd/main.vg) against [karpathy/micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c). Run all commands in the root of the repository.

[GPT-2 comparison](gpt/README.md) covers the byte model’s forward and backward passes, optimizer state and training speed against PyTorch and llm.c.

After building VG from source, run the routine checks offline without NumPy or the upstream projects.

```powershell
python -m tests test_ports
```

## Full comparison

Build VG from source and have NumPy and a C++ compiler for `clock.cpp` available. The first command downloads the pinned upstream files to `build/ports/`, verifies SHA-256 hashes and prepares the NVIDIA headers. The remaining commands run the VG programs and the micrograd reference. The [NVIDIA originals](#the-nvidia-originals) require an additional build below.

For a CPU-only run, remove `vulkan` from the build loop and both Python commands. For Vulkan, `VG_TEST_VULKAN` selects the device by name and defaults to `RTX`.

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

- [samples.py](samples.py) checks complete outputs against Python and NumPy references using fixed inputs. Sums, all histogram bins and the two small matrix products must match exactly. For the two larger products, the maximum absolute error against double precision must be below 0.001 and relative L2 error below 0.00001. The command above only validates. Add `--rounds 31` for timings. Both modes write a CSV file under `build/ports/`, named after the targets.
- [gradients.py](gradients.py) runs the `Value` parts of two upstream expression tests without PyTorch. For two small networks it compares losses, gradients and updated weights against micrograd and checks the reference gradients by central differences. The timed rounds repeat forward and backward passes at fixed weights after a warmup. The weight update is outside the timer.

## The NVIDIA originals

On Linux or WSL you can also run the original NVIDIA kernels. `nvcc` compiles the originals, and VG uses Vulkan.

```sh
python3 -B tests/ports/upstream.py --fetch
d=build/ports
nvcc -std=c++17 -O3 -arch=native -Xcompiler=-Wall,-Wextra -isystem "$d/upstream" tests/ports/nvidia.cu -o "$d/nvidia"
./vg build tests/ports/measure.vg --native tests/ports/clock.cpp --target vulkan --out "$d/vulkan/measure"
OPENBLAS_NUM_THREADS=1 python3 -B tests/ports/samples.py vulkan nvidia --rounds 31
```

[nvidia.cu](nvidia.cu) calls the original `reduce6` twice per sum and uses the original histogram kernels. For matrix sizes divisible by 32 it runs both `MatrixMulCUDA<32>` and a plain CUDA loop. The 31×33×17 case runs only the plain loop on CUDA.

The 63-, 64- and 65-element sums, the 31×33×17 product and the histogram with all distinct keys are validation-only. For timed cases, both sides warm up once. Timing ends when the CPU receives the first output value. Saving and checking the complete output happens later. Set `VG_TEST_VULKAN` so that Vulkan and CUDA use the same GPU.

## Differences from the originals

- The original matrix multiplication works in blocks with shared memory. The VG version computes one element per iteration.
- In the original histogram each key takes one byte. In VG it takes four bytes.
- The VG version of micrograd stores the nodes in arrays and refers to them by number instead of by object reference. It supports addition, multiplication, ReLU, the reciprocal and their combinations. The original also supports arbitrary real powers. The VG version clears the gradients before each backward pass. The original accumulates them.

When you distribute these examples, keep the `LICENSE` in each folder.
