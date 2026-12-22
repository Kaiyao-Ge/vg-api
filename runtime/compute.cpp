#include "backend.hpp"
#include "compute.hpp"
#include <iostream>

namespace vg {
#ifdef VG_CUDA
void runCuda(Compute&, const std::filesystem::path&, const Options&,
             const std::function<void(Frames&)>&);
#else
struct HostBuffer : Buffer {
  std::vector<std::byte> bytes;
  explicit HostBuffer(size_t n) : bytes(n) { data = bytes.data(); }
};
#endif

void execute(const std::filesystem::path& module, const Options& options,
             const std::function<void(Frames&)>& program) {
  if (options.mode != Mode::Compute)
    throw std::invalid_argument("This target requires compute mode");
  Compute f{};
  size_t frame = 0;
  f.next = [&] {
    if (options.frames && frame >= options.frames) return false;
    float now = float(frame++) / 60.0f;
    f.delta = now - f.elapsed;
    f.elapsed = now;
    return true;
  };
#ifdef VG_CUDA
  runCuda(f, module, options, program);
#else
  (void)module;
  f.allocate = [](int n, size_t stride, ArrayRole role, ArrayUse) {
    if (n <= 0) throw std::invalid_argument("Expected a positive array length");
    return ArrayView{std::make_shared<HostBuffer>(size_t(n)*stride), n, stride, role};
  };
  f.readBytes = [](const ArrayView& a, size_t off, std::span<std::byte> dst) {
    std::memcpy(dst.data(), address(a) + off, dst.size());
  };
  f.writeBytes = [](const ArrayView& a, size_t off, std::span<const std::byte> src) {
    std::memcpy(address(a) + off, src.data(), src.size());
  };
  program(f);
#ifdef VG_AOT
  if (options.report) std::cout << "VG native frames=" << frame << '\n';
#else
  if (options.report) std::cout << "VG cpu-ref frames=" << frame << '\n';
#endif
#endif
}
}  // namespace vg
