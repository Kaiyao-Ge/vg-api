#pragma once
// Array storage of the native target, plain host memory. compute.cpp allocates it, aot.cpp passes its address on.
#include "frames.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
};

inline std::byte* address(const ArrayView& view) {
  return view.storage ? static_cast<Buffer&>(*view.storage).data : nullptr;
}
}  // namespace vg
