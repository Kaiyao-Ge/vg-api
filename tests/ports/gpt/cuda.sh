#!/bin/sh
# Build the CUDA version of llm.c with its driver. Run it on Linux or in WSL, after prepare.py.
# llmc-cuda.patch has three changes: a parameter type of CUDA 13, the same decay for every weight as in the other versions,
# and a signed comparison in the classifier. Without the last one, some threads of the kernel never end if V < 4092.
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=$here/../../../build/stage27
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
rm -rf "$work/cuda"
mkdir -p "$work/cuda" "$work/bin"
cp -r "$work/upstream/llm.c/." "$work/cuda"
patch -s -d "$work/cuda" -p1 < "$here/llmc-cuda.patch"
cp "$here/reference.cu" "$work/cuda"
cd "$work/cuda"
$nvcc --threads=0 -t=0 --use_fast_math -std=c++17 -O3 -DENABLE_FP32 reference.cu -lcublas -lcublasLt -lnvidia-ml -o "$work/bin/llmc-cuda"
echo "built build/stage27/bin/llmc-cuda"
