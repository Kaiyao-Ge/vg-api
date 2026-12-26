#pragma once
// The base of the C++ class that VG generates for a module. It passes spans and resident arrays to VG functions and
// copies writable spans back after all checks. Resident arrays stay in the session across calls. aot.hpp runs the code.
#include "aot.hpp"
#include <cmath>  // cmath and iostream are included for the C++ program.
#include <deque>
#include <iostream>
// The path of a generated header. In Visual C++, the encoding of __FILE__ depends on the compiler options, so the wide
// version is used.
#ifdef _MSC_VER
#define VG_FILE __FILEW__
#else
#define VG_FILE __FILE__
#endif

namespace vg {
// A span belongs to the caller and is borrowed for one call. A resident array belongs to exactly one session and can be
// passed to any number of calls without a copy.
class Session {
  std::shared_ptr<int> identity = std::make_shared<int>();
  // All copies refer to the same array, even after VG has replaced its storage.
  template <class T> struct Resident {
    std::shared_ptr<int> owner;
    std::shared_ptr<Array<T>> value;
  };

  template <class T> Array<T>& resolve(const Resident<T>& a) const {
    if (a.owner != identity)
      throw std::invalid_argument("Array belongs to another VG session");
    return *a.value;
  }

  template <class T> Array<T> make(size_t count) const {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, float>);
    if (!count || count > INT32_MAX)
      throw std::invalid_argument("Expected a nonempty VG array with a 32-bit length");
    return frames.array<T, 4, 4>(int(count), ArrayRole::Data, ArrayUse::Shared);
  }

protected:
  Frames& frames;
  Program program;

  // VG gets the handles themselves, because saving or replacing an array changes its handle.
  struct Call {
    Session& session;
    using Handle = std::variant<Array<int>, Array<float>>;
    struct Span {
      Handle& handle;
      uintptr_t start, end;
    };
    struct Output {
      const ArrayView& view;
      int length;
      std::span<std::byte> host;
    };
    std::deque<Handle> handles{};  // Their addresses do not change.
    std::vector<Span> spans{};
    std::vector<Output> outputs{};

    // Pass writable parameters first. A read-only parameter of the same array then gets a separate value.
    // The program expects a fixed length, but an earlier call may have stored a filter result in this array.
    template <class T, class Value> Array<Value>& pass(Array<Value>& a, std::span<std::byte> host = {}) {
      a.view = session.frames.fixed(a.view, session.frames.length(a));
      const bool written = std::ranges::any_of(outputs, [&](const auto& o) { return &o.view == &a.view; });
      if constexpr (std::is_const_v<T>) {
        return written ? std::get<Array<Value>>(handles.emplace_back(session.frames.share(a))) : a;
      } else {
        if (written)
          throw std::invalid_argument("VG E0103  overlapping writable host arguments");
        outputs.push_back({a.view, a.length(), host});
        return a;
      }
    }

    template <class T> auto& bind(const Resident<std::remove_const_t<T>>& value) {
      return pass<T>(session.resolve(value));
    }

    template <class T> auto& bind(std::span<T> data) {
      using Value = std::remove_const_t<T>;
      const auto start = reinterpret_cast<uintptr_t>(data.data()), end = start + data.size_bytes();
      std::span<std::byte> host;
      if constexpr (!std::is_const_v<T>)
        host = std::as_writable_bytes(data);
      for (auto& s : spans) {
        auto* same = std::get_if<Array<Value>>(&s.handle);
        if (same && start == s.start && end == s.end)
          return pass<T>(*same, host);
        if (start < s.end && s.start < end)
          throw std::invalid_argument("Overlapping VG arguments require identical spans");
      }
      auto& handle = handles.emplace_back(session.make<Value>(data.size()));
      auto& a = std::get<Array<Value>>(handle);
      session.frames.writeBytes(a.view, 0, std::as_bytes(data));
      spans.push_back({handle, start, end});
      return pass<T>(a, host);
    }

    template <class R> R run(const char* name, auto... args) { return session.program.call<R>(name, args...); }

    // Writes to the memory of the caller only after the checks of all outputs have passed.
    void finish() {
      session.frames.check();
      for (const auto& o : outputs)
        if (session.frames.length(o.view) != o.length)
          throw std::invalid_argument("VG E0202  host output length changed");
      for (const auto& o : outputs)
        if (!o.host.empty())
          session.frames.readBytes(o.view, 0, o.host);
    }
  };

  template <class F> auto invoke(const char* origin, F body) try {
    Call call{*this};
    if constexpr (std::is_void_v<std::invoke_result_t<F, Call&>>) {
      body(call);
      call.finish();
    } else {
      auto value = body(call);
      call.finish();
      return value;
    }
  } catch (const std::exception& e) {
    program.recover();
    throw std::runtime_error(std::string(origin) + ": " + e.what());
  }

public:
  Session(Frames& f, const ObjectCode& code, vg_context& context) : frames(f), program(code, f, context) {}
  Session(const Session&) = delete;
  bool nextFrame() { return frames.advance(); }

  template <class T> auto array(size_t n) const {
    return Resident<T>{identity, std::make_shared<Array<T>>(make<T>(n))};
  }
  template <class T> auto array(std::span<const T> data) const {
    auto a = array<T>(data.size());
    frames.writeBytes(a.value->view, 0, std::as_bytes(data));
    return a;
  }
  template <class T> auto array(const std::vector<T>& data) const {
    return array<T>(std::span<const T>(data));
  }
  template <class T> std::vector<T> values(const Resident<T>& value) const {
    frames.check();
    const auto& a = resolve(value);
    std::vector<T> data(frames.length(a));
    frames.readBytes(a.view, 0, std::as_writable_bytes(std::span(data)));
    return data;
  }
};
}  // namespace vg
