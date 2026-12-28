#pragma once
#include <cstdint>

namespace vg {
// Internal C layout of the only exported symbol, vg_program. Read version and bytes first.
// The counts and the two tables are in the order of compiler/native.cpp.
struct Descriptor {
  uint32_t version, bytes;
  uint32_t target, usesArguments, defaultMode, alignment;
  uint32_t runtimeCount, importCount, exportCount, module;
  uint64_t globalBytes;
  const char* signatures;
  const char* const* imports;
  void* const* exports;
  void (*entry)(void*);
};
static_assert(sizeof(Descriptor) == 80);
}  // namespace vg
