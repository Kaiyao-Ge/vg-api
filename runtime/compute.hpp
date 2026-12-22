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
template<class T> Slice<T> slice(const Array<T>& a) {
  const auto& v = a.view;
  return {v.storage ? reinterpret_cast<T*>(address(v)) : nullptr,
          v.length ? reinterpret_cast<int*>(address(*v.length)) : nullptr, v.count};
}

struct Compute : Frames {
  std::function<void(int, int, void**)> launchKernel;
};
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
