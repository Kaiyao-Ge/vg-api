#pragma once
// The C++ side of a compiled program: load app.o and call its functions. loader.hpp maps the object file, and
// aot.cpp defines the functions that generated code calls.
#include "native.hpp"

namespace vg {
class ObjectCode;
struct State;

// Reads app.o from folder. externs returns the address of an extern function. All other functions that app.o calls
// come from the runtime and the C library. If signatures is not empty, it must match the signatures in app.o.
std::shared_ptr<const ObjectCode> load(const std::filesystem::path& folder, void* (*externs)(const std::string&),
                                       std::string_view signatures = {});

// A program with its global data. code must outlive frames, because error messages use source locations stored in it.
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
  // Discards the temporary objects and pending faults of a failed call. The global data stays for the next call.
  void recover();
};
}  // namespace vg
