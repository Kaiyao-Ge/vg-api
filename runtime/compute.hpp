#pragma once
#include "frames.hpp"
#include "slice.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
};

inline std::byte* address(const ArrayView& view) {
  return view.storage ? static_cast<Buffer&>(*view.storage).data : nullptr;
}
template<class T> Slice<T> slice(const Array<T>& a) {
  const auto& v = a.view;
  return {reinterpret_cast<T*>(address(v)),
          v.length ? reinterpret_cast<int*>(address(*v.length)) : nullptr, v.count};
}
}  // namespace vg

inline bool vgValid(int i, int n, int site, int iteration, const Frames& f) {
  if (i < 0 || i >= n) f.diag.bounds(i, n, f.diag.sites[size_t(site)], iteration);
  return true;
}
inline bool vgValid(const Index& i, const Index& n, int site, int iteration, const Frames& f) {
  if (i.outside(n) < n.rank) f.diag.bounds(i, n, f.diag.sites[size_t(site)], iteration);
  return true;
}
inline int vgReserve(Slice<int> writers, int i, int lane) {
  int old = writers[i];
  if (!old) writers[i] = lane+1;
  return old;
}
inline bool vgClaim(int old, const Index& i, int site, int lane, const Frames& f) {
  if (old && old != lane+1)
    f.diag.collision(i, old-1, f.diag.sites[size_t(site)], lane);
  return true;
}
inline bool vgOwned(Slice<int> writers, int i, int lane) { return writers[i] == lane+1; }
