#!/bin/sh
# Build a local preview with its own MoltenVK, leaving build/vg free to use the Vulkan loader.
set -eu
cd "$(dirname "$0")/.."

if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "Run this on Apple silicon with macOS 26 or later." >&2
  exit 1
fi
for tool in brew cmake ninja; do
  if ! command -v "$tool" >/dev/null; then
    echo "Missing $tool. See docs/install.md for the macOS prerequisites." >&2
    exit 1
  fi
done
png=$(brew --prefix libpng)
glm=$(brew --prefix glm)
headers=$(brew --prefix vulkan-headers)
driver="$(brew --prefix molten-vk)/lib/libMoltenVK.dylib"
for file in "$png/lib/libpng.a" "$glm/include/glm/glm.hpp" "$headers/include/vulkan/vulkan.hpp" "$driver"; do
  if [ ! -f "$file" ]; then
    echo "Missing $file. Check the Homebrew packages in docs/install.md." >&2
    exit 1
  fi
done

out=build/macos
cmake -P cmake/llvm.cmake
cmake -S . -B "$out/cmake" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/$out" \
  -DPNG_LIBRARY_RELEASE="$png/lib/libpng.a" -DPNG_PNG_INCLUDE_DIR="$png/include" \
  -DGLM_INCLUDE_DIR="$glm/include" -DVulkan_INCLUDE_DIR="$headers/include"
cmake --build "$out/cmake"
cmake --install "$out/cmake"
cmake --install "$out/cmake" --component package
cmake -E copy_if_different "$driver" "$out/vg/launchers/libMoltenVK.dylib"

echo "VG is ready. Try it from the repository root."
echo "  cd $out/vg"
echo "  ./vg run examples/compute/arrays.vg"
