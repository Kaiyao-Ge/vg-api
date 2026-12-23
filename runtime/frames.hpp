#pragma once
#include "diagnostics.hpp"
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

enum class AccessMode { Size, Read, Write, ReadWrite };

// A queue completion covers the entire prefix. Two serial numbers per storage
// suffice even when the same allocation is passed to several formal parameters.
struct AccessHistory {
  uint64_t writer = 0, lastUse = 0;

  uint64_t dependency(AccessMode access) const {
    if (access == AccessMode::Size)
      return 0;
    return access == AccessMode::Read ? writer : lastUse;
  }
  void record(AccessMode access, uint64_t serial) {
    if (access != AccessMode::Size)
      lastUse = serial;
    if (access == AccessMode::Write || access == AccessMode::ReadWrite)
      writer = serial;
  }
};

// The pool owns one reference. Values returned to a caller and aliases keep a
// slot live. Even after the last reference goes away, its queue history survives.
struct Storage {
  size_t slot;
  std::string name;
  AccessHistory access{};
};
using Ref = std::shared_ptr<Storage>;
using Color = std::array<float, 4>;
enum class Surface { Color, Depth, Shadow };
struct Binding {
  std::string_view name;
  Ref storage;
};
using Bindings = std::initializer_list<Binding>;

enum class ArrayRole { Data, Control, Diagnostic };
enum class ArrayUse { Host, Gpu, Shared, Overwrite };

struct IdleBudget {
  size_t bytes = 4 * 1024 * 1024, slots = 8;
  bool keep(size_t size) {
    if (!slots || size > bytes) return false;
    bytes -= size;
    --slots;
    return true;
  }
};

struct ArrayView {
  Ref storage;
  int count;
  size_t stride;
  ArrayRole role;
  std::shared_ptr<ArrayView> length{};
  mutable std::shared_ptr<char> version{};  // Created only when a VG value is saved.
};
struct ArrayBinding {
  ArrayView view;
  AccessMode access;
  bool writesEach = false;
};
using Arrays = std::initializer_list<ArrayBinding>;

inline void checkOutputs(Arrays arrays) {
  auto writes = [](AccessMode mode) {
    return mode == AccessMode::Write || mode == AccessMode::ReadWrite;
  };
  for (auto a = arrays.begin(); a != arrays.end(); ++a)
    if (writes(a->access))
      for (auto b = arrays.begin(); b != a; ++b)
        if (writes(b->access) && a->view.storage == b->view.storage)
          throw std::runtime_error("Array arguments have overlapping outputs");
}
struct DeviceRange {
  enum Launch { Indirect, SingleGroup } launch;
  size_t source, destination;
};
using DispatchSize = std::variant<int, DeviceRange>;

template <typename T> struct Array {
  ArrayView view{};
  int length() const { return view.count; }
};

struct Frames {
  std::span<std::byte> values;
  size_t batchCount;
  Array<int> fault{};
  mutable Diagnostics diag{};

  void check() const {
    if (diag.pending.empty()) return;
    std::array<int, 8> packet{};
    readBytes(fault.view, 0, std::as_writable_bytes(std::span(packet)));
    if (packet[0]) diag.report(packet);
    diag.pending.clear();
  }
  int ticket() {
    if (diag.pending.size() >= 1024) check();
    diag.pending.push_back(diag.current);
    return int(diag.pending.size()) - 1;
  }
  bool advance() {
    check();
    if (!next()) return false;
    ++diag.current.frame;
    return true;
  }
  [[noreturn]] void fail(std::string message, const char* site) const {
    check();
    Diagnostics::fail(diag.current, message, site);
  }
  void index(int i, int n, const char* site) const {
    if (i < 0 || i >= n) {
      check();
      diag.bounds(i, n, site);
    }
  }
  std::function<bool()> next{};
  std::function<ArrayView(int, size_t, ArrayRole, ArrayUse)> allocate{};
  std::function<void(ArrayView, ArrayView, size_t)> copyValue{};
  std::function<void(const ArrayView&, size_t, std::span<std::byte>)> readBytes{};
  std::function<void(const ArrayView&, size_t, std::span<const std::byte>)> writeBytes{};
  std::function<Ref(const std::string&)> lookup{};
  std::function<Ref(const std::string&, Surface)> image{};
  std::function<void(const Ref&, Color)> reset{};
  std::function<void(const Ref&)> present{};
  std::function<void(size_t, DispatchSize, Arrays, Bindings, std::string_view)> launch{};
  float elapsed = 0, delta = 0;

  void copyArray(const ArrayView& src, const ArrayView& dst) const {
    if (copyValue) return copyValue(src, dst, 0);
    std::vector<std::byte> bytes(size_t(src.count) * src.stride);
    readBytes(src, 0, bytes);
    writeBytes(dst, 0, bytes);
  }
  ArrayView share(const ArrayView& src) const {
    if (!src.version) src.version = std::make_shared<char>();
    auto dst = src;
    if (src.length) {
      dst.length = std::make_shared<ArrayView>(
          allocate(src.length->count, 4, ArrayRole::Control, ArrayUse::Gpu));
      copyArray(*src.length, *dst.length);
    }
    return dst;
  }
  template<class T> Array<T> share(const Array<T>& src) const { return {share(src.view)}; }
  ArrayView successor(const ArrayView& src, bool preserve) const {
    auto dst = allocate(src.count, src.stride, src.role, ArrayUse::Overwrite);
    dst.length = src.length;
    if (preserve) copyArray(src, dst);
    return dst;
  }
  static void commit(ArrayView& src, ArrayView& dst) {
    // Saved values keep their own references. Otherwise the previous storage
    // is immediately available to the pool, including its queue history.
    src = std::move(dst);
  }
  void detach(ArrayView& a, bool discard = false) const {
    if (!a.version) return;
    if (!a.version.unique()) a = successor(a, !discard);
    a.version.reset();
  }
  template<class T> Array<T>& detach(Array<T>& a) const {
    detach(a.view);
    return a;
  }

  void clear(const Ref& dst, float z) const { reset(dst, {z}); }
  template <typename T> void clear(const Ref& dst, const T& rgba) const {
    reset(dst, {rgba[0], rgba[1], rgba[2], rgba[3]});
  }
  template <typename T> Ref makeImage(const std::string& name, Surface kind, const T& value) const {
    auto ref = image(name, kind);
    clear(ref, value);
    return ref;
  }

  // The backend controls how much metadata precedes the live count.
  int lengthWords = 1;
  template <typename T> int length(const Array<T>& a) const {
    return a.view.length ? word(Array<int>{*a.view.length}) : a.length();
  }
  template <typename U, typename T>
  size_t offset(const Array<T>& a, int i, size_t field, const char* site) const {
    index(i, length(a), site);
    static_assert(std::is_trivially_copyable_v<U> && sizeof(U) <= sizeof(T));
    if (field > sizeof(T) - sizeof(U))
      throw std::out_of_range("Invalid field offset");
    return size_t(i) * a.view.stride + field;
  }
  template <typename U, typename T>
  U read(const Array<T>& a, int i, size_t field, const char* site = nullptr) const {
    check();
    U value{};
    readBytes(a.view, offset<U>(a, i, field, site), std::as_writable_bytes(std::span(&value, 1)));
    return value;
  }
  template <typename T> T read(const Array<T>& a, int i) const {
    return read<T>(a, i, 0);
  }
  // The compiler proves that every iteration reads this element and that no
  // other observer can see the loop until it finishes. Keep CPU evaluation order.
  template <class T, class F>
  void each(const Array<T>& a, int first, std::optional<int> end, bool modify, F body, const char* site = nullptr) const {
    if (end && first >= *end)
      return;
    const int n = length(a), last = end.value_or(n);
    if (first >= last)
      return;
    check();
    index(first, n, site);
    const int stop = std::min(last, n);
    std::vector<T> window(std::min(stop - first, int(65536 / sizeof(T))));
    while (first < stop) {
      int count = std::min(stop - first, int(window.size()));
      auto bytes = std::as_writable_bytes(std::span(window.data(), count));
      size_t at = size_t(first) * sizeof(T);
      readBytes(a.view, at, bytes);
      for (int j = 0; j < count; ++j)
        body(first + j, window[j]);
      if (modify)
        writeBytes(a.view, at, bytes);
      first += count;
    }
    if (last > n)
      index(n, n, site);  // Preserve observations made before the invalid iteration.
  }
  template <typename U, typename A>
  void write(A&& a, int i, const U& value, size_t field = 0, const char* site = nullptr) const {
    detach(a.view);
    writeBytes(a.view, offset<U>(a, i, field, site), std::as_bytes(std::span(&value, 1)));
  }

  template <typename T, size_t size, size_t stride>
  Array<T> array(int count, ArrayRole role = ArrayRole::Data, ArrayUse use = ArrayUse::Host) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == size);
    static_assert(stride >= size && stride % 4 == 0);
    return {allocate(count, stride, role, use)};
  }
  template <typename T> static int fixedLength(const Array<T>& a) {
    if (a.view.length)
      throw std::runtime_error("This operation requires fixed-length arrays");
    return a.length();
  }
  template <typename T> Array<T> bounded(Array<T> a) const {
    a.view.length = std::make_shared<ArrayView>(array<int, 4, 4>(lengthWords, ArrayRole::Control).view);
    return a;
  }
  // Both scalar results and dispatch packets keep the value in the last word.
  template <typename T> T word(Array<T> value) const { return read(value, value.length() - 1); }
  template <typename T> Array<T> pack(T value) const {
    auto dst = array<T, 4, 4>(1);
    write(dst, 0, value);
    return dst;
  }
  template <typename T> Array<T> snapshot(Array<T> src) const {
    auto dst = array<T, 4, 4>(src.length(), src.view.role);
    copyValue(src.view, dst.view, 0);
    return dst;
  }
  template <typename T> Array<T> snapshot(Array<T> src, int at, const char* site = nullptr) const {
    index(at, fixedLength(src), site);
    auto dst = array<T, 4, 4>(1);
    copyValue(src.view, dst.view, size_t(at) * src.view.stride);
    return dst;
  }
  int maxItems{};
  template <typename T> Array<int> domain(const Array<T>& a, int workgroupSize) const {
    if (a.view.length)
      return {*a.view.length};
    auto packet = array<int, 4, 4>(4, ArrayRole::Control);
    int command[] = {1 + (a.length() - 1) / workgroupSize, 1, 1, a.length()};
    writeBytes(packet.view, 0, std::as_bytes(std::span(command)));
    return packet;
  }
  int capacity(int count, const char* site) const {
    if (count <= 0)
      fail("VG E0202  Expected a positive array length (count " + std::to_string(count) + ")", site);
    return count;
  }
  int mapSize(int src, int dst, const char* site) const {
    if (src != dst)
      fail("VG E0202  map requires equal array lengths (" + std::to_string(src) + " vs "
           + std::to_string(dst) + ")", site);
    return src;
  }
  int range(int count, std::initializer_list<int> lengths, const char* site = nullptr) const {
    if (count < 0)
      fail("VG E0202  Negative range length (count " + std::to_string(count) + ")", site);
    for (int length : lengths)
      if (count > length)
        fail("VG E0202  GPU range exceeds array length (count " + std::to_string(count)
             + ", length " + std::to_string(length) + ")", site);
    return count;
  }
  void checkSize(size_t bytes) const {
    if (values.size() != bytes)
      throw std::runtime_error("CPU program and globals.bin disagree");
  }
  template <size_t offset, size_t size, typename T> void load(T& value) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == size);
    std::memcpy(&value, values.data() + offset, size);
  }
  template <size_t offset, size_t size, typename T> void store(const T& value) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == size);
    std::memcpy(values.data() + offset, &value, size);
  }
};

void runProgram(Frames& frames);
