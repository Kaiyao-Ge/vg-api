#pragma once
#include "frames.hpp"
#include "slice.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
};

// CPU execution and CUDA's single stream can both reuse a slot as soon as
// the last logical reference disappears. Trim idle slots only when the pool
// has to grow, so a loop that revisits the same sizes stops allocating.
template<class T> struct BufferPool {
  std::vector<std::unique_ptr<T>> pool;
  size_t allocations = 0, peak = 0;

  T& acquire(const Ref& owner, size_t bytes) {
    T* best = nullptr;
    for (auto& a : pool)
      if (a->owner.expired() && a->bytes >= bytes && (!best || a->bytes < best->bytes))
        best = a.get();
    if (!best) {
      IdleBudget budget;
      std::erase_if(pool, [&](const auto& a) {
        return a->owner.expired() && !budget.keep(a->bytes);
      });
      best = pool.emplace_back(std::make_unique<T>(bytes)).get();
      ++allocations;
      size_t total = 0;
      for (const auto& a : pool) total += a->bytes;
      peak = std::max(peak, total);
    }
    best->owner = owner;
    return *best;
  }
};
inline std::byte* address(const ArrayView& view) {
  return static_cast<Buffer&>(*view.storage).data;
}
struct Compute : Frames {
  std::function<void(const ArrayView&)> materialize;
  std::function<void(int, int, void**)> launchKernel;
};
inline std::byte* deviceAddress(Frames& f, const ArrayView& v) {
  if (!v.storage) return nullptr;
  if (!address(v)) static_cast<Compute&>(f).materialize(v);
  return address(v);
}
template<class T> Slice<T> slice(Frames& f, const Array<T>& a, bool sizeOnly = false) {
  const auto& v = a.view;
  return {sizeOnly ? nullptr : reinterpret_cast<T*>(deviceAddress(f, v)),
          v.length ? reinterpret_cast<int*>(deviceAddress(f, *v.length)) : nullptr, v.count};
}
template<class... Args> void launch(Frames& f, int kernel, int lanes, Args... args) {
  if (!lanes) return;
  void* params[] = {&args...};
  static_cast<Compute&>(f).launchKernel(kernel, lanes, params);
}
}  // namespace vg

inline bool vgValid(int i, int n, int site, int iteration, const Frames& f) {
  if (i < 0 || i >= n) f.diag.bounds(i, n, f.diag.sites[size_t(site)], iteration);
  return true;
}
inline int vgReserve(Slice<int> writers, int i, int lane) {
  int old = writers[i];
  if (!old) writers[i] = lane+1;
  return old;
}
inline bool vgClaim(int old, int i, int site, int lane, const Frames& f) {
  if (old && old != lane+1)
    f.diag.collision(i, old-1, f.diag.sites[size_t(site)], lane);
  return true;
}
inline bool vgOwned(Slice<int> writers, int i, int lane) { return writers[i] == lane+1; }
