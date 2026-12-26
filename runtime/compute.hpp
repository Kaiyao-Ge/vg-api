#pragma once
#include "frames.hpp"

namespace vg {
struct Buffer : Storage {
  std::byte* data{};
};

inline std::byte* address(const ArrayView& view) {
  return view.storage ? static_cast<Buffer&>(*view.storage).data : nullptr;
}
}  // namespace vg
