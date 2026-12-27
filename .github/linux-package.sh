#!/bin/sh
# Make vg-linux-x64.tar.gz in a container of Ubuntu 18.04, so that it also runs on every later version:
#   docker run --rm -v "$PWD:/vg" -w /vg ubuntu:18.04 sh .github/linux-package.sh
# LLVM has to be in build/llvm already, because the Python of Ubuntu 18.04 is too old to install it.
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gpg-agent software-properties-common
add-apt-repository -y ppa:ubuntu-toolchain-r/test
apt-get install -y --no-install-recommends g++-13 libglm-dev libpng-dev libx11-dev ninja-build
get() { curl -fsSL "https://github.com/$1" | tar xz -C /opt; }
get Kitware/CMake/releases/download/v3.31.10/cmake-3.31.10-linux-x86_64.tar.gz
get KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.3.275.tar.gz
export PATH="/opt/cmake-3.31.10-linux-x86_64/bin:$PATH"
headers=/opt/Vulkan-Headers-1.3.275
lib=/usr/lib/x86_64-linux-gnu
out=build/package
rm -rf $out

# The C++ library, libpng and zlib become part of the programs. Only glibc comes from the system.
cmake -S . -B $out/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
  -DPNG_LIBRARY=$lib/libpng16.a -DZLIB_LIBRARY=$lib/libz.a -DVulkan_INCLUDE_DIR=$headers/include
cmake --build $out/cmake
cmake --install $out/cmake --prefix $out
cmake --install $out/cmake --prefix $out --component package

mkdir -p $out/vg/licenses/vulkan
cp $headers/LICENSE.md $headers/LICENSES/* $out/vg/licenses/vulkan
for name in libpng zlib1g; do
  mkdir $out/vg/licenses/$name
  cp /usr/share/doc/$name-dev/copyright $out/vg/licenses/$name
done
tar -C $out -czf vg-linux-x64.tar.gz vg
