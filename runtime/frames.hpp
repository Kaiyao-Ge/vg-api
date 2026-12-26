#pragma once
#include "diagnostics.hpp"
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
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

// A queue completion covers the entire prefix. Three serial numbers per storage
// suffice even when the same allocation is passed to several formal parameters.
struct AccessHistory {
  uint64_t writer = 0, lastUse = 0;
  uint64_t bound = 0;  // The last job that names the storage, even if it only needs the size.

  uint64_t dependency(AccessMode access) const {
    if (access == AccessMode::Size)
      return 0;
    return access == AccessMode::Read ? writer : lastUse;
  }
  void record(AccessMode access, uint64_t serial) {
    bound = serial;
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
// The first two keep four samples per pixel between draws.
enum class Surface { Color, Depth, Half, Float, Unorm8, Srgb8, Depth32, Samples };
// C++ callers pass a braced list, the C interface a vector.
template<class T> struct List : std::span<const T> {
  List() = default;
  List(std::initializer_list<T> x) : std::span<const T>(x.begin(), x.size()) {}
  List(const std::vector<T>& x) : std::span<const T>(x) {}
};

enum class ArrayRole { Data, Control, Diagnostic, Image };
enum class ArrayUse { Host, Gpu, Shared, Overwrite };

// Unused storage of other sizes that may wait for unfinished jobs before a new allocation waits for them.
constexpr size_t waitingBytes = size_t(512) << 20;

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
  Index shape{};  // Used when the rank is above one.
  std::shared_ptr<ArrayView> indices{};  // The corners of the triangles, if this is an indexed mesh.
  // The part of the stored images. The shape tells the number of layers.
  int layer = 0, level = 0, levels = 1;
  ArrayView* whole = nullptr;  // The variable that a part belongs to. A write goes there.
  bool image() const { return role == ArrayRole::Image; }
  int layers() const { return image() && shape.rank > 2 ? shape.at[0] : 1; }
};
// Do these share a layer of a level?
inline bool overlap(const ArrayView& a, const ArrayView& b) {
  auto meet = [](int i, int n, int j, int m) { return i < j + m && j < i + n; };
  return a.storage == b.storage && meet(a.level, a.levels, b.level, b.levels) &&
         meet(a.layer, a.layers(), b.layer, b.layers());
}
// An image, or the vertices of a mesh.
struct Binding {
  std::string_view name;
  ArrayView view;
};
using Bindings = List<Binding>;
struct ArrayBinding {
  ArrayView view;
  AccessMode access;
  bool writesEach = false;
};
using Arrays = List<ArrayBinding>;

inline void checkOutputs(Arrays arrays) {
  auto writes = [](AccessMode mode) {
    return mode == AccessMode::Write || mode == AccessMode::ReadWrite;
  };
  for (auto a = arrays.begin(); a != arrays.end(); ++a)
    if (writes(a->access))
      for (auto b = arrays.begin(); b != a; ++b)
        if (writes(b->access) && overlap(a->view, b->view))
          throw std::runtime_error("Array arguments have overlapping outputs");
}
struct DeviceRange {
  size_t source, destination;
};
using DispatchSize = std::variant<int, DeviceRange>;

template <typename T> struct Array {
  ArrayView view{};
  int length() const { return view.count; }
  int length(int k) const { return view.shape.at[k]; }
};

struct Frames {
  std::span<std::byte> values;
  size_t batchCount;
  Array<int> fault{};
  mutable Diagnostics diag{};

  void check() const {
    if (diag.pending.empty()) return;
    std::array<int, 16> packet{};
    readBytes(fault.view, 0, std::as_writable_bytes(std::span(packet)));
    if (packet[0]) diag.report(packet);
    diag.pending.clear();
  }
  int textAt(std::string_view text, int i, const char* site) const {
    if (i < 0 || size_t(i) >= text.size()) diag.bounds(i, int(text.size()), site);
    return static_cast<unsigned char>(text[size_t(i)]);
  }
  int ticket(Index range = {}) {
    if (diag.pending.size() >= 1024) check();
    diag.pending.push_back(diag.current);
    diag.pending.back().range = range;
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
  std::function<ArrayView(const std::string&)> lookup{};
  std::function<ArrayView(const std::string&, Surface, Index, int)> surface{};
  std::function<ArrayView(const ArrayView&, bool)> nextImage{};
  std::function<void(const ArrayView&, const ArrayView&, const char*)> copyImage{};
  std::function<ArrayView(const ArrayView&)> smaller{};
  std::function<void(const ArrayView&, Color)> reset{};
  std::function<void(const ArrayView&, const char*)> present{};
  std::function<void(size_t, DispatchSize, Arrays, Bindings, std::string_view)> launch{};
  float elapsed = 0, delta = 0;

  void copyArray(const ArrayView& src, const ArrayView& dst) const {
    if (copyValue) return copyValue(src, dst, 0);
    std::vector<std::byte> bytes(size_t(src.count) * src.stride);
    readBytes(src, 0, bytes);
    writeBytes(dst, 0, bytes);
  }
  // A part cannot outlive the next write to its image, so it is copied at once.
  ArrayView share(const ArrayView& src) const {
    if (src.whole) return nextImage(src, true);
    if (!src.version) src.version = std::make_shared<char>();
    auto dst = src;
    if (src.length) {
      dst.length = std::make_shared<ArrayView>(
          allocate(src.length->count, 4, ArrayRole::Control, ArrayUse::Gpu));
      copyArray(*src.length, *dst.length);
    }
    return dst;
  }
  // Share the current elements under a length that no longer changes.
  static ArrayView fixed(const ArrayView& src, int count) {
    if (!src.version) src.version = std::make_shared<char>();
    auto dst = src;
    dst.count = count;
    dst.length.reset();
    return dst;
  }
  template<class T> Array<T> share(const Array<T>& src) const { return {share(src.view)}; }
  ArrayView successor(ArrayView src, bool preserve) const {
    src.levels = 1;
    return replacement(src, preserve);
  }
  ArrayView replacement(const ArrayView& src, bool preserve) const {
    if (src.image()) return nextImage(src, preserve);
    auto dst = allocate(src.count, src.stride, src.role, ArrayUse::Overwrite);
    dst.length = src.length;
    dst.shape = src.shape;
    dst.indices = src.indices;
    if (preserve) copyArray(src, dst);
    return dst;
  }
  // A part stays where it is and takes the pixels.
  void assign(ArrayView& dst, const ArrayView& src, const char* site = nullptr) const {
    if (!dst.whole) {
      // Saved values keep their own references. Otherwise the previous storage
      // is immediately available to the pool, including its queue history.
      dst = src;
      return;
    }
    if (dst.shape.at != src.shape.at)
      fail("VG E0202  The part is " + dst.shape.show() + ", the image is " + src.shape.show(), site);
    detach(dst);
    if (!overlap(src, dst)) copyImage(src, dst, site);  // Of one size, they can only be the same place.
  }
  template<class T> void assign(Array<T>& dst, const Array<T>& src, const char* site) const {
    assign(dst.view, src.view, site);
  }
  // Prepare a write. The smaller levels no longer belong to an image after it. One level alone has none.
  // While a part is written, another argument may still use a smaller level of the same image.
  void detach(ArrayView& a, bool discard = false) const {
    if (!a.whole) a.levels = 1;
    own(a, discard);
    for (auto* v = &a; v && v->levels > 1; v = v->whole) v->levels = 1;
  }
  void own(ArrayView& a, bool discard) const {
    if (a.whole) {
      own(*a.whole, false);
      a.storage = a.whole->storage;
    } else if (a.version && a.version.use_count() > 1) {
      a = replacement(a, !discard);
    }
    a.version.reset();
  }
  template<class T> Array<T>& detach(Array<T>& a) const {
    detach(a.view);
    return a;
  }

  // The variable that owns the pixels of a part.
  static const ArrayView& root(const ArrayView& a) { return a.whole ? root(*a.whole) : a; }
  // A place inside the image of a variable, which has to outlive it.
  ArrayView part(ArrayView& a) const {
    auto dst = a;
    dst.whole = &a;
    dst.version.reset();
    // While others share the pixels, a write to any of them must leave these alone.
    if (const auto& version = root(a).version; version.use_count() > 1) dst.version = version;
    return dst;
  }
  ArrayView layer(ArrayView& a, int i, const char* site) const {
    index(i, a.shape.at[0], site);
    auto dst = part(a);
    dst.layer += i;
    dst.shape = {a.shape.at[1], a.shape.at[2]};
    dst.count = dst.shape.at[0] * dst.shape.at[1];
    return dst;
  }
  ArrayView level(ArrayView& a, int k, const char* site) const {
    index(k, a.levels, site);
    auto dst = part(a);
    dst.level += k;
    dst.levels = 1;
    dst.count = a.layers();
    for (int axis = a.shape.rank - 2; axis < a.shape.rank; ++axis)
      dst.count *= dst.shape.at[axis] = std::max(a.shape.at[axis] >> k, 1);
    return dst;
  }
  template <typename T> Array<T> layer(const Array<T>& a, int i, const char* site) const {
    return {layer(const_cast<ArrayView&>(a.view), i, site)};
  }
  template <typename T> Array<T> level(const Array<T>& a, int k, const char* site) const {
    return {level(const_cast<ArrayView&>(a.view), k, site)};
  }
  // An argument keeps its pixels while the call writes another part of the same image.
  void apart(ArrayView& a, const ArrayView& written) const {
    if (overlap(a, written)) a = share(a);
  }
  template <typename T, typename U> void apart(Array<T>& a, const Array<U>& written) const {
    apart(a.view, written.view);
  }
  // Two writable arguments must be different parts of an image.
  void distinct(const ArrayView& a, const ArrayView& b, const char* site) const {
    if (overlap(a, b)) fail("VG E0103  overlapping writable borrows of " + a.storage->name, site);
  }
  template <typename T, typename U> void distinct(const Array<T>& a, const Array<U>& b, const char* site) const {
    distinct(a.view, b.view, site);
  }
  template <typename T> int levels(const Array<T>& a) const { return a.view.levels; }
  template <typename T> Array<T> mipmaps(const Array<T>& a) const { return {smaller(a.view)}; }

  void clear(ArrayView& a, const Color& color) const {
    detach(a, true);
    reset(a, color);
  }
  template <typename T> void clear(Array<T>& a, const std::type_identity_t<T>& value) const {
    Color color{};
    if constexpr (std::is_same_v<T, float>)
      color[0] = value;
    else
      for (size_t i = 0; i < sizeof(T) / sizeof(float); ++i) color[i] = value[int(i)];
    clear(a.view, color);
  }
  template <typename T> Array<T> image(const std::string& name, Surface format, Index shape, const char* site,
                                       std::optional<T> initial = {}) const {
    capacity(shape, site);
    Array<T> a{surface(name, format, shape, int(sizeof(T) / sizeof(float)))};
    if (initial) clear(a, *initial);
    return a;
  }

  // The backend controls how much metadata precedes the live count.
  int lengthWords = 1;
  int length(const ArrayView& a) const { return a.length ? word(Array<int>{*a.length}) : a.count; }
  template <typename T> int length(const Array<T>& a) const { return length(a.view); }
  // The checked address of one element. One axis stays as cheap as an integer.
  int element(const ArrayView& a, int i, const char* site) const {
    index(i, length(a), site);
    return i;
  }
  int element(const ArrayView& a, const Index& i, const char* site) const {
    const auto& n = a.shape;
    if (i.outside(n) < n.rank) {
      check();
      diag.bounds(i, n, site);
    }
    return i.flat(n);
  }
  template <typename U, typename T, typename I>
  size_t offset(const Array<T>& a, const I& i, size_t field, const char* site) const {
    const int at = element(a.view, i, site);
    static_assert(std::is_trivially_copyable_v<U> && sizeof(U) <= sizeof(T));
    if (field > sizeof(T) - sizeof(U))
      throw std::out_of_range("Invalid field offset");
    return size_t(at) * a.view.stride + field;
  }
  template <typename U, typename T, typename I>
  U read(const Array<T>& a, const I& i, size_t field, const char* site = nullptr) const {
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
  template <typename U, typename A, typename I>
  void write(A&& a, const I& i, const U& value, size_t field = 0, const char* site = nullptr) const {
    detach(a.view);
    writeBytes(a.view, offset<U>(a, i, field, site), std::as_bytes(std::span(&value, 1)));
  }

  template <typename T, size_t size, size_t stride>
  Array<T> array(int count, ArrayRole role = ArrayRole::Data, ArrayUse use = ArrayUse::Host) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == size);
    static_assert(stride >= size && stride % 4 == 0);
    return {allocate(count, stride, role, use)};
  }
  template <typename T, size_t size, size_t stride>
  Array<T> array(Index shape, const char* site, ArrayRole role = ArrayRole::Data,
                 ArrayUse use = ArrayUse::Host) const {
    auto a = array<T, size, stride>(capacity(shape, site), role, use);
    a.view.shape = shape;
    return a;
  }
  template <typename T> Array<T> reshape(const Array<T>& a) const {
    auto dst = share(a);
    dst.view.shape = {};
    return dst;
  }
  // The live count of a filter result becomes fixed.
  template <typename T> Array<T> reshape(const Array<T>& a, Index shape, const char* site) const {
    const int count = capacity(shape, site), live = length(a);
    if (count != live)
      fail("VG E0202  reshape requires equal element counts (" + std::to_string(live) + " vs "
           + std::to_string(count) + ")", site);
    Array<T> dst{fixed(a.view, count)};
    dst.view.shape = shape;
    return dst;
  }
  ArrayView mesh(const ArrayView& vertices, const ArrayView& indices, const char* site) const {
    const int n = length(vertices);
    auto dst = fixed(vertices, n);
    if (!n) fail("VG E0202  A mesh needs at least one vertex", site);
    const int corners = indices.storage ? length(indices) : n;
    if (corners % 3)
      fail("VG E0202  A mesh needs three " + std::string(indices.storage ? "indices" : "vertices")
           + " per triangle (count " + std::to_string(corners) + ")", site);
    if (!indices.storage) return dst;
    check();
    std::vector<int> at(corners);
    if (corners) readBytes(indices, 0, std::as_writable_bytes(std::span(at)));
    for (int k = 0; k < corners; ++k)
      if (at[k] < 0 || at[k] >= n)
        fail("VG E0201  Mesh index out of bounds (index " + std::to_string(at[k]) + ", length "
             + std::to_string(n) + ") at position " + std::to_string(k), site);
    dst.indices = std::make_shared<ArrayView>(fixed(indices, corners));
    return dst;
  }
  template <typename T> static int fixedLength(const Array<T>& a) {
    if (a.view.length)
      throw std::runtime_error("VG E0202  This operation requires fixed-length arrays");
    return a.length();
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
  template <typename T, typename I>
  Array<T> snapshot(const Array<T>& src, const I& i, const char* site = nullptr) const {
    fixedLength(src);
    const int at = element(src.view, i, site);
    auto dst = array<T, 4, 4>(1);
    copyValue(src.view, dst.view, size_t(at) * src.view.stride);
    return dst;
  }
  int workgroupSize = 1, maxItems{};
  template <typename T> Array<int> domain(const Array<T>& a) const {
    if (a.view.length)
      return {*a.view.length};
    auto packet = array<int, 4, 4>(lengthWords, ArrayRole::Control);
    int command[] = {1 + (a.length() - 1) / workgroupSize, 1, 1, a.length()};
    writeBytes(packet.view, 0, std::as_bytes(std::span(command).last(lengthWords)));
    return packet;
  }
  // The next launch writes the length of this array.
  ArrayView& grow(ArrayView& a) const {
    if (!a.length) a.length = std::make_shared<ArrayView>(domain(Array<int>{a}).view);
    return *a.length;
  }
  int product(const Index& n, const char* site) const {
    int64_t count = 1;
    for (int k = 0; k < n.rank; ++k)
      if ((count *= n.at[k]) > std::numeric_limits<int>::max())
        fail("VG E0202  Element count exceeds the int range (shape " + n.show() + ")", site);
    return int(count);
  }
  int capacity(Index n, const char* site) const {
    if (n.least() <= 0)
      fail("VG E0202  Expected a positive array length (" + std::string(n.rank > 1 ? "shape " : "count ")
           + n.show() + ")", site);
    return product(n, site);
  }
  int mapSize(int src, int dst, const char* site) const {
    if (src != dst)
      fail("VG E0202  Expected equal array lengths (" + std::to_string(src) + " vs "
           + std::to_string(dst) + ")", site);
    return src;
  }
  void sameShape(const ArrayView& a, const ArrayView& b, const char* site) const {
    if (a.shape.at != b.shape.at)
      fail("VG E0202  map requires equal array shapes (" + a.shape.show() + " vs " + b.shape.show() + ")", site);
  }
  // Vulkan makes cubes only of images whose first level is square. A square level of others is copied.
  ArrayView cube(const ArrayView& a, const char* site) const {
    const auto& n = a.shape.at;
    if (n[0] != 6 || n[1] != n[2])
      fail("VG E0202  cube expects six square images, got " + a.shape.show(), site);
    const auto& stored = root(a).shape.at;
    return stored[1] == stored[2] ? a : share(a);
  }
  // A device limits the iterations of one dispatch.
  void fit(Index n, Index most, const char* site = nullptr) const {
    if (n.at[0] > most.at[0] || n.at[1] > most.at[1])
      fail("VG E0202  Too many iterations for one dispatch (" + std::string(n.rank > 1 ? "shape " : "count ")
           + n.show() + ", limit " + most.show() + ")", site);
  }
  // A live length was the count of the loop that produced it, or less.
  void fit(const ArrayView& a, const char* site) const {
    if (!a.length) fit(a.count, maxItems, site);
  }
  // Runs before a dispatch, so faults know how to print an iteration.
  int range(Index n, const char* site) const {
    diag.current.range = n;
    if (n.least() < 0)
      fail("VG E0202  Negative range length (" + std::string(n.rank > 1 ? "shape " : "count ")
           + n.show() + ")", site);
    return n.least() ? product(n, site) : 0;
  }
  int range(int count, std::initializer_list<int> lengths, const char* site = nullptr) const {
    range(count, site);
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
