#include "backend.hpp"
#include "compute.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>

namespace vg {
struct HostBuffer {
  std::weak_ptr<Storage> owner;
  size_t bytes;
  std::unique_ptr<std::byte[]> ptr;
  explicit HostBuffer(size_t n) : bytes(n), ptr(std::make_unique_for_overwrite<std::byte[]>(n)) {}
};

// Reuse a slot as soon as its last logical reference disappears.
// Trim idle slots only when the pool has to grow.
struct BufferPool {
  std::vector<std::unique_ptr<HostBuffer>> pool;
  size_t peak = 0;

  HostBuffer& acquire(const Ref& owner, size_t bytes) {
    HostBuffer* best = nullptr;
    for (auto& a : pool)
      if (a->owner.expired() && a->bytes >= bytes && (!best || a->bytes < best->bytes))
        best = a.get();
    if (!best) {
      IdleBudget budget;
      std::erase_if(pool, [&](const auto& a) {
        return a->owner.expired() && !budget.keep(a->bytes);
      });
      best = pool.emplace_back(std::make_unique<HostBuffer>(bytes)).get();
      size_t total = 0;
      for (const auto& a : pool) total += a->bytes;
      peak = std::max(peak, total);
    }
    best->owner = owner;
    return *best;
  }
};

void execute(const std::filesystem::path&, const Options& options,
             const std::function<void(Frames&)>& program) {
  if (options.mode != Mode::Compute)
    throw std::invalid_argument("This target requires compute mode");
  Frames f{};
  size_t frame = 0;
  f.next = [&] {
    if (options.frames && frame >= options.frames) return false;
    float now = float(frame++) / 60.0f;
    f.delta = now - f.elapsed;
    f.elapsed = now;
    return true;
  };
  BufferPool pool;
  f.allocate = [&](int n, size_t stride, ArrayRole role, ArrayUse use) {
    if (n <= 0) throw std::invalid_argument("Expected a positive array length");
    auto owner = std::make_shared<Buffer>();
    size_t bytes = size_t(n)*stride;
    owner->data = pool.acquire(owner, bytes).ptr.get();
    if (use != ArrayUse::Overwrite) std::memset(owner->data, 0, bytes);
    return ArrayView{std::move(owner), n, stride, role};
  };
  f.readBytes = [](const ArrayView& a, size_t off, std::span<std::byte> dst) {
    std::memcpy(dst.data(), address(a) + off, dst.size());
  };
  f.writeBytes = [](const ArrayView& a, size_t off, std::span<const std::byte> src) {
    std::memcpy(address(a) + off, src.data(), src.size());
  };
  f.copyValue = [](const ArrayView& src, const ArrayView& dst, size_t offset) {
    std::memcpy(address(dst), address(src) + offset, size_t(dst.count)*dst.stride);
  };
  auto start = std::chrono::steady_clock::now();
  program(f);
  if (std::getenv("VG_PROFILE"))
    std::cerr << "VG peak_pool_bytes=" << pool.peak << " program_us=" << std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count() << '\n';
#ifdef VG_AOT
  if (options.report) std::cout << "VG native frames=" << frame << '\n';
#else
  if (options.report) std::cout << "VG cpu-ref frames=" << frame << '\n';
#endif
}
}  // namespace vg
