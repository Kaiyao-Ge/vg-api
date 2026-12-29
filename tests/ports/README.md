# Comparison with the original projects

[中文](README.zh-CN.md)

The programs in this folder check two groups of examples in `examples/compute` that are adapted from open-source projects: [cuda-samples](../../examples/compute/cuda-samples/main.vg) against [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878), and [micrograd](../../examples/compute/micrograd/main.vg) against [karpathy/micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c). Run all commands in the root of the repository.

The comparison of the example `gpt` is in [gpt](gpt/README.md).

The routine test runs the examples and checks their output. It works offline:

```powershell
python -m tests test_ports
```

## Full comparison

NumPy is required. The first command downloads the specified versions of the upstream files and checks their SHA-256. The files and the results are all in `build/ports/`.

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

- [samples.py](samples.py) uses fixed random inputs to check the complete results of the sum, the matrix multiplication and the histogram. Integers must be equal element by element. Larger matrices are compared with a double-precision result. The maximum absolute error must be less than 0.001 and the relative L2 error less than 0.00001.
- [gradients.py](gradients.py) runs the expression tests of the upstream project and two small networks. It compares the loss, the gradients and the updated parameters, and it verifies the gradients independently with central differences.

## The NVIDIA originals

On Linux or WSL you can also run the original NVIDIA kernels. `nvcc` compiles the originals, and VG uses Vulkan.

```sh
python3 -B tests/ports/upstream.py --fetch
d=build/ports
nvcc -std=c++17 -O3 -arch=native -Xcompiler=-Wall,-Wextra -isystem "$d/upstream" tests/ports/nvidia.cu -o "$d/nvidia"
./vg build tests/ports/measure.vg --native tests/ports/clock.cpp --target vulkan --out "$d/vulkan/measure"
OPENBLAS_NUM_THREADS=1 python3 -B tests/ports/samples.py vulkan nvidia --rounds 31
```

[nvidia.cu](nvidia.cu) calls the original `reduce6`, `MatrixMulCUDA<32>` and histogram kernels. It also contains a plain matrix multiplication. Both sides warm up once. Then the time from the start of the computation until the CPU has the first result is measured. Make sure that Vulkan and CUDA use the same GPU. You can specify the Vulkan device with `VG_TEST_VULKAN`.

## Differences from the originals

- The original matrix multiplication works in blocks with shared memory. The VG version computes one element per iteration.
- In the original histogram each key takes one byte. In VG it takes four bytes.
- The VG version of micrograd stores the nodes in arrays and refers to them by number instead of by object reference. It supports addition, multiplication, ReLU, the reciprocal and their combinations. The original also supports arbitrary real powers. The VG version clears the gradients before each backward pass. The original accumulates them.

When you distribute these examples, keep the `LICENSE` in each folder.
