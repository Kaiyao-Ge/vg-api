#pragma once
// The library must outlive Frames, whose diagnostics refer to its source locations.
#include "native.hpp"
#include "program.hpp"

namespace vg {
class Library;
struct State;

class ObjectCode {
  std::unique_ptr<Library> library;

public:
  const Descriptor& image;
  std::vector<void*> imports;

  explicit ObjectCode(const std::filesystem::path& folder, std::string_view signatures = {},
                      size_t exports = 0, std::vector<void*> bindings = {});
  ~ObjectCode();
};

class Program {
  const ObjectCode& code;
  std::shared_ptr<State> state;
  std::vector<uint64_t> globals;
  struct Context {
    State* state;
    void* globals;
    void* const* runtime;
    void* const* imports;
  } ctx;
  size_t kept;

public:
  Program(const ObjectCode& code, Frames& frames, vg_context& context);
  Program(const Program&) = delete;
  template <class R> R call(size_t slot, auto... args) {
    return reinterpret_cast<R (*)(void*, decltype(args)...)>(code.image.exports[slot])(&ctx, args...);
  }
  // Discard pending faults and temporaries, keeping the initialized objects, globals and bindings.
  void recover();
};
}  // namespace vg
