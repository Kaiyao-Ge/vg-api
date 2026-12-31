#pragma once
// Calls to the user's extern cpu functions: the context, borrowed arrays and returned text. The C declarations for
// users are in the generated vg_native.h.
#include "backend.hpp"

// One per application/module instance. The public C header leaves this opaque.
struct vg_context {
  std::vector<std::string> args;
  std::string error, text, preview;
  bool window = false;
  vg::Input own{};
  vg::Input* input = &own;

  vg_context() = default;
  vg_context(const vg_context&) = delete;
  // Returns the options for execute. The program reads options.input if the host sets it, otherwise its own input.
  // A window fills the one that the program reads.
  vg::Options connect(vg::Options options) {
    window = options.mode == vg::Mode::Window;
    if (options.input) input = options.input;
    options.input = input;
    return options;
  }

  // Native library functions never propagate C++ exceptions across the C ABI.
  template<class F> int32_t invoke(F body) noexcept {
    try {
      body();
      return 0;
    } catch (const std::exception& e) {
      try { error = e.what(); } catch (...) {}
    } catch (...) {}
    return 1;
  }
  void give(const char** result, std::string value) {
    text = std::move(value);
    *result = text.c_str();
  }
};

namespace vg {
inline std::filesystem::path fromUtf8(std::string_view text) {
  std::u8string bytes(text.size(), u8'\0');
  std::memcpy(bytes.data(), text.data(), text.size());
  return std::filesystem::path(bytes);
}

struct NativeCall {
  Frames& frames;
  vg_context& ctx;
  const char* name;
  std::vector<std::pair<const ArrayView*, bool>> borrowed;

  NativeCall(Frames& f, vg_context& c, const char* label) : frames(f), ctx(c), name(label) {
    frames.check();  // Report earlier GPU faults before *any* external side effect.
    ctx.error.clear();
  }
  [[noreturn]] void fail(std::string detail, const char* code = "E0301") const {
    frames.fail(std::string("VG ") + code + "  extern " + name + ": " + detail, nullptr);
  }
  std::string copyString(const char* value) const;
  void check(int32_t status) const {
    if (status)
      fail(ctx.error.empty() ? "status " + std::to_string(status) : ctx.error);
  }
};

// Gives a native function a copy of the elements up to the live length, never the memory of the backend. The copy is
// zero unless `read` is set. commit writes it back if `write` is set. Call it only after the call has succeeded.
template<class T> struct Borrow {
  Frames& frames;
  ArrayView& slot;  // A copy of the handle would count as another user of the storage.
  bool writable;
  std::vector<T> data;

  Borrow(NativeCall& call, ArrayView& array, bool read, bool write)
      : frames(call.frames), slot(array), writable(write) {
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, float>);
    // Two distinct slots may share storage. A write may also detach a single slot.
    for (auto [other, written] : call.borrowed)
      if ((write || written) && Frames::aliases(*other, slot))
        call.fail("overlapping arguments require read-only borrows", "E0302");
    call.borrowed.emplace_back(&slot, write);
    data.resize(frames.length(slot));
    if (read && !data.empty())
      frames.readBytes(slot, 0, std::as_writable_bytes(std::span(data)));
  }
  void commit() const {
    if (!writable || data.empty()) return;
    frames.detach(slot, !slot.length);  // Without a live length, the data replaces every element.
    frames.writeBytes(slot, 0, std::as_bytes(std::span(data)));
  }
};
}  // namespace vg
