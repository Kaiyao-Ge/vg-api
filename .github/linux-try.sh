#!/bin/sh
# Try vg-linux-x64.tar.gz in a container of one Ubuntu version, where nothing else is installed:
#   docker run --rm -v "$PWD:/vg:ro" ubuntu:22.04 sh /vg/.github/linux-try.sh
set -e
tar xzf /vg/vg-linux-x64.tar.gz -C /tmp
cd /tmp/vg
arrays() {
  out=$(./vg run examples/compute/arrays.vg "$@")  # A crash after the output also counts.
  echo "$out" | grep -x 84
}
fails() { ./vg run examples/compute/arrays.vg 2>&1 | grep "$1"; }
version=$(./vg --version)
test "$version" = "VG $(awk '/^project\(vg VERSION / {print $3}' /vg/CMakeLists.txt)"
arrays --target native
./vg run examples/compute/gpt/main.vg --target native -- train main 1 docs/performance.md gpt-demo.f32
test -s gpt-demo.f32
./vg build examples/graphics/tide/main.vg
fails "Vulkan is missing"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends libvulkan1 mesa-vulkan-drivers >/dev/null
. /etc/os-release
case $VERSION_ID in
  18.04) fails "No Vulkan driver was found" ;;
  20.04) fails "VG needs 1.3" ;;
  *)
    arrays -- --device llvmpipe
    ./vg run examples/graphics/lanterns.vg -- --device llvmpipe --headless --frames 1
    test -s preview.png ;;
esac
