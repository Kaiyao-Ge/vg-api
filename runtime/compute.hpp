#pragma once
// Array storage of the native target, plain host memory. compute.cpp allocates it, aot.cpp passes its address on.
#include "frames.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
};

inline std::byte* address(const ArrayView& view) {
  const auto& storage = view.backing();
  return storage ? static_cast<Buffer&>(*storage).data + view.offset() : nullptr;
}
}  // namespace vg
