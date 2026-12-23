#pragma once
#include "backend.hpp"

namespace vg {
// Spans belong to the caller for one invocation. A persistent array belongs to
// exactly one session and can cross any number of invocations without a copy.
class Session {
  std::shared_ptr<int> identity = std::make_shared<int>();
  template <class T> struct Resident {
    std::shared_ptr<int> owner;
    Array<T> value;
  };

  template <class T> Array<T> resolve(const Resident<T>& a) const {
    if (a.owner != identity)
      throw std::invalid_argument("Array belongs to another VG session");
    return a.value;
  }

  template <class T> Array<T> make(size_t count) const {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, float>);
    if (!count || count > INT32_MAX)
      throw std::invalid_argument("Expected a nonempty VG array with a 32-bit length");
    return frames.array<T, 4, 4>(int(count), ArrayRole::Data, ArrayUse::Shared);
  }

protected:
  Frames& frames;
  explicit Session(Frames& f) : frames(f) {}

  struct Call {
    Session& session;
    struct Span {
      ArrayView view;
      uintptr_t start, end;
      std::span<std::byte> output{};
    };
    std::vector<Span> spans{};
    std::vector<ArrayView> outputs{};

    template<class T> void output(Array<T>& a) {
      for (const auto& dst : outputs)
        if (dst.storage == a.view.storage)
          throw std::invalid_argument("VG E0103  overlapping writable host arguments");
      outputs.push_back(a.view);
    }

    template<class F, class... T> auto run(F body, Array<T>&... args) {
      auto publish = [&] {
        size_t i = 0;
        for (auto& view : {args.view...}) {
          auto& dst = outputs[i++];
          if (view.storage == dst.storage) continue;
          session.frames.check();
          if (view.count != dst.count)
            throw std::invalid_argument("VG E0202  host output length changed");
          session.frames.copyArray(view, dst);
        }
      };
      if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
        body();
        publish();
      } else {
        auto result = body();
        publish();
        return result;
      }
    }

    template <class T>
    auto bind(const Resident<std::remove_const_t<T>>& value) { return session.resolve(value); }

    template <class T> Array<std::remove_const_t<T>> bind(std::span<T> data) {
      using Value = std::remove_const_t<T>;
      const auto start = reinterpret_cast<uintptr_t>(data.data()), end = start + data.size_bytes();
      std::span<std::byte> output;
      if constexpr (!std::is_const_v<T>)
        output = std::as_writable_bytes(data);
      for (auto& s : spans) {
        if (start == s.start && end == s.end) {
          if (!output.empty())
            s.output = output;
          return {s.view};
        }
        if (start < s.end && s.start < end)
          throw std::invalid_argument("Overlapping VG arguments require identical spans");
      }
      auto a = session.make<Value>(data.size());
      session.frames.writeBytes(a.view, 0, std::as_bytes(data));
      spans.push_back({a.view, start, end, output});
      return a;
    }

    void finish() {
      session.frames.check();
      for (auto& s : spans)
        if (!s.output.empty())
          session.frames.readBytes(s.view, 0, s.output);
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
    throw std::runtime_error(std::string(origin) + ": " + e.what());
  }

public:
  Session(const Session&) = delete;
  bool nextFrame() { return frames.advance(); }

  template <class T> auto array(size_t n) const { return Resident<T>{identity, make<T>(n)}; }
  template <class T> auto array(std::span<const T> data) const {
    auto a = array<T>(data.size());
    frames.writeBytes(a.value.view, 0, std::as_bytes(data));
    return a;
  }
  template <class T> auto array(const std::vector<T>& data) const {
    return array<T>(std::span<const T>(data));
  }
  template <class T> std::vector<T> values(const Resident<T>& value) const {
    frames.check();
    auto a = resolve(value);
    std::vector<T> data(a.length());
    frames.readBytes(a.view, 0, std::as_writable_bytes(std::span(data)));
    return data;
  }
};
}  // namespace vg
