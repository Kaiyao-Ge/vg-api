#pragma once
// The C++ side of a compiled program: load app.o and call its functions. loader.hpp maps the object file, and
// aot.cpp defines the functions that generated code calls.
#include "native.hpp"

namespace vg {
class ObjectCode;
struct State;

// Read app.o. Its host provides the extern functions, the runtime and the C library all others.
// A host that was compiled for certain functions gives their signatures, which app.o has to repeat.
std::shared_ptr<const ObjectCode> load(const std::filesystem::path& folder, void* (*externs)(const std::string&),
                                       std::string_view signatures = {});

// A program with its global data. Its code has to outlive the frames, which may still report an error from it.
class Program {
  const ObjectCode& code;
  std::shared_ptr<State> state;
  size_t kept = 0;

  void* find(const char* name) const;

public:
  // Prepares the global data, and runs main if there is one.
  Program(const ObjectCode& code, Frames& frames, vg_context& context);
  template <class R> R call(const char* name, auto... args) {
    return reinterpret_cast<R (*)(State*, decltype(args)...)>(find(name))(state.get(), args...);
  }
  // Drop what a failed call left behind. The next one starts with the global data only.
  void recover();
};
}  // namespace vg
