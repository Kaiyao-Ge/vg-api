#pragma once
#include "frames.hpp"
#include "slice.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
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
