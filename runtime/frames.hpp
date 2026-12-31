#pragma once
// What generated code can ask of any target: arrays, images, versions, size checks and launches. The rules are here.
// The backend supplies storage and execution through the functions in Frames.
#include "diagnostics.hpp"
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

enum class AccessMode { Size, Read, Write, ReadWrite };

inline bool tracing() {
  static const bool on = std::getenv("VG_TRACE") != nullptr;
  return on;
}

// When a job is complete, all earlier jobs are complete too. Three serial numbers per storage therefore suffice, even
// if the same storage is passed to several parameters.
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

// The largest total size of unused storage that may still wait for unfinished jobs. If it is exceeded, a new
// allocation waits for these jobs, so that the storage can be freed.
constexpr size_t waitingBytes = size_t(512) << 20;

// The unused storage that a pool keeps for later arrays.
struct IdleBudget {
  size_t bytes = 4 * 1024 * 1024, slots = 8;
  bool keep(size_t size) {
    if (!slots || size > bytes) return false;
    bytes -= size;
    --slots;
    return true;
  }
};

namespace vg {
struct Result;
}

// Saved handles share a logical identity. Neither the storage pool nor the
// queue owns this marker. own() drops it on a write.
// A bounded, non-consuming link to the last observed value. The half-open
// interval is local to this view. Zero previous means there is no proof.
struct Change {
  uint64_t previous = 0;
  int first = 0, end = 0;
};
struct ArrayVersion {
  uint64_t id = 0;
  std::shared_ptr<vg::Result> result{};
  Change change{};
};

// Only observed prefixes get entries. For a fixed shape, rank and first
// element identify a prefix, even if an axis has length one.
using SliceVersions = std::map<std::pair<int, int>, ArrayVersion>;

struct ArrayView {
  Ref storage;
  int count;
  size_t stride;
  ArrayRole role;
  std::shared_ptr<ArrayView> length{};
  mutable std::shared_ptr<ArrayVersion> version{};
  Index shape{};  // Used when the rank is above one.
  std::shared_ptr<ArrayView> indices{};  // The corners of the triangles, if this is an indexed mesh.
  // The layers and levels of the stored image that this view covers. The number of layers comes from the shape.
  int layer = 0, level = 0, levels = 1;
  ArrayView* whole = nullptr;  // The variable that a part belongs to. A write goes there.
  int base = 0;  // First array element relative to the root.
  mutable std::shared_ptr<SliceVersions> slices{};
  bool image() const { return role == ArrayRole::Image; }
  bool slice() const { return whole && !image(); }
  size_t offset() const { return size_t(base) * stride; }
  // A sibling write may have detached the root since this borrow started.
  const Ref& backing() const { return slice() ? whole->storage : storage; }
  ArrayView& refresh() {
    if (slice()) storage = whole->storage;
    return *this;
  }
  int layers() const { return image() && shape.rank > 2 ? shape.at[0] : 1; }
};
// Physical overlap for the scheduler. Borrowing compares root slots instead.
inline bool intersect(const ArrayView& a, const ArrayView& b) {
  return a.base < b.base + b.count && b.base < a.base + a.count;
}
inline bool overlap(const ArrayView& a, const ArrayView& b) {
  auto meet = [](int i, int n, int j, int m) { return i < j + m && j < i + n; };
  if (!a.image()) return a.backing() == b.backing() && intersect(a, b);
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
struct DirectRange {
  int count;
  Index shape;
};
using DispatchSize = std::variant<DirectRange, DeviceRange>;

// The elements at + o*step + i of an array, for o < rows and i < columns.
struct Matrix {
  int at, step, rows, columns;
  bool operator==(const Matrix&) const = default;
};
struct Turned {
  ArrayView copy{};
  bool stale = false;
};

template <typename T> struct Array {
  ArrayView view{};
  int length() const { return view.count; }
};

struct Frames {
  std::span<std::byte> values;
  Array<int> fault{};
  mutable Diagnostics diag{};
  mutable uint64_t lastValue = 0;

  static const ArrayVersion* version(const ArrayView& a) {
    if (!a.slice()) return a.version.get();
    const auto& table = a.whole->slices;
    if (!table) return nullptr;
    auto it = table->find({a.shape.rank, a.base});
    return it == table->end() ? nullptr : &it->second;
  }
  static SliceVersions& modify(ArrayView& root) {
    auto& table = root.slices;
    if (!table) table = std::make_shared<SliceVersions>();
    else if (table.use_count() > 1) table = std::make_shared<SliceVersions>(*table);
    return *table;
  }
  static ArrayVersion& record(const ArrayView& a) {
    if (!a.slice()) {
      if (!a.version) a.version = std::make_shared<ArrayVersion>();
      return *a.version;
    }
    auto& table = modify(*a.whole);
    auto [entry, fresh] = table.try_emplace({a.shape.rank, a.base});
    if (fresh && table.size() > 256) {
      auto victim = table.begin();
      if (victim == entry) ++victim;
      if (tracing()) std::fprintf(stderr, "vg_slice action=evict base=%d rank=%d\n",
                                  victim->first.second, victim->first.first);
      table.erase(victim);
    }
    return entry->second;
  }
  // One ordered lookup per possible prefix rank, plus the entries removed.
  static void invalidate(ArrayView& root, int first, int count) {
    if (!root.slices) return;
    auto before = root.slices->size();
    if (count == root.count) root.slices.reset();
    else {
      auto& table = modify(root);
      int width = 1;
      for (int rank = 1; rank < root.shape.rank; ++rank) {
        width *= root.shape.at[root.shape.rank - rank];
        auto it = table.lower_bound({rank, first - first % width});
        while (it != table.end() && it->first.first == rank && it->first.second < first + count) {
          int base = it->first.second;
          int lo = std::max(0, first - base), hi = std::min(width, first + count - base);
          auto old = it->second.id;
          if (!old || hi - lo == width) it = table.erase(it);
          else {
            it->second = {0, {}, {old, lo, hi}};
            ++it;
          }
        }
      }
      if (table.empty()) root.slices.reset();
    }
    auto lost = before - (root.slices ? root.slices->size() : 0);
    if (lost && tracing()) std::fprintf(stderr, "vg_slice action=invalidate base=%d count=%d lost=%zu\n",
                                       first, count, lost);
  }

  // Number only values used by a result. Subsequent element stores have
  // nothing to invalidate after the first one drops the old version.
  uint64_t valueId(const ArrayView& a) const {
    if (auto* v = version(a); v && v->id) return v->id;
    if (lastValue == UINT64_MAX) throw std::overflow_error("Too many array values");
    return record(a).id = ++lastValue;
  }

  // Reports an earlier fault of the GPU. Call this before the CPU reads, prints or presents anything.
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
  // The reader's required buffers take priority over a copy of the rectangle.
  std::function<Turned(const ArrayView&, const Matrix&, int, Arrays)> turned{};
  std::function<ArrayView(const std::string&)> lookup{};
  std::function<ArrayView(const std::string&, Surface, Index, int)> surface{};
  std::function<ArrayView(const ArrayView&, bool)> nextImage{};
  std::function<void(const ArrayView&, const ArrayView&, const char*)> copyImage{};
  std::function<ArrayView(const ArrayView&)> smaller{};
  std::function<void(const ArrayView&, Color)> reset{};
  std::function<void(const ArrayView&, const char*)> present{};
  // The first argument is the index of a batch.
  std::function<void(size_t, DispatchSize, Arrays, Bindings, std::string_view)> launch{};
  // In seconds.
  float elapsed = 0, delta = 0;

  void copyArray(const ArrayView& src, const ArrayView& dst) const {
    if (copyValue) return copyValue(src, dst, 0);
    std::vector<std::byte> bytes(size_t(src.count) * src.stride);
    readBytes(src, 0, bytes);
    writeBytes(dst, 0, bytes);
  }
  // A saved part must outlive both its borrow and the slot it refers to.
  ArrayView share(const ArrayView& src) const {
    if (src.slice()) {
      auto dst = replacement(src, true);
      if (auto* old = version(src)) dst.version = std::make_shared<ArrayVersion>(*old);
      if (tracing()) std::fprintf(stderr, "vg_slice action=save base=%d count=%d\n", src.base, src.count);
      return dst;
    }
    if (src.whole) return nextImage(src, true);
    if (!src.version) src.version = std::make_shared<ArrayVersion>();
    auto dst = src;
    if (src.length) {
      dst.length = std::make_shared<ArrayView>(
          allocate(src.length->count, 4, ArrayRole::Control, ArrayUse::Gpu));
      copyArray(*src.length, *dst.length);
      // Packets already have private storage. Preserve a measured length
      // without making the next publication copy that storage again.
      if (src.length->version)
        dst.length->version = std::make_shared<ArrayVersion>(*src.length->version);
    }
    return dst;
  }
  // Returns a value that shares the current elements but has a fixed length.
  static ArrayView fixed(const ArrayView& src, int count) {
    if (!src.version) src.version = std::make_shared<ArrayVersion>();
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
    if (preserve && src.count) copyArray(src, dst);
    return dst;
  }
  // Only a root slot may change shape. A part always writes through to its owner.
  void assign(ArrayView& dst, const ArrayView& src, const char* site = nullptr) const {
    if (!dst.whole) {
      // Saved values keep their own references. Otherwise the previous storage
      // is immediately available to the pool, including its queue history.
      if (src.slice()) dst = share(src);
      else dst = src;
      return;
    }
    if (dst.slice()) {
      if (dst.shape.rank == 1) mapSize(length(src), dst.count, site);
      else if (dst.shape.at != src.shape.at)
        fail("VG E0202  The part is " + dst.shape.show() + ", the array is " + src.shape.show(), site);
      if (overlap(src, dst) && src.base == dst.base) return;
      detach(dst);
      copyArray(src, dst);
      if (tracing()) std::fprintf(stderr, "vg_slice action=writeback base=%d count=%d\n", dst.base, dst.count);
      return;
    }
    if (dst.shape.at != src.shape.at)
      fail("VG E0202  The part is " + dst.shape.show() + ", the image is " + src.shape.show(), site);
    detach(dst);
    if (!overlap(src, dst)) copyImage(src, dst, site);  // Overlapping parts of the same size are identical.
  }
  // The written range invalidates results on this branch. A write to an
  // image also invalidates its smaller levels, after any copy of the root.
  void detach(ArrayView& a, bool discard = false, int element = -1, int extent = 1) const {
    if (!a.image()) {
      auto& owner = a.whole ? *a.whole : a;
      const int first = a.base + std::max(element, 0), count = element < 0 ? a.count : extent;
      const auto old = owner.version ? owner.version->id : 0;
      invalidate(owner, first, count);
      own(a, discard);
      if (old && count < owner.count) record(owner).change = {old, first, first + count};
      return;
    }
    if (!a.whole) a.levels = 1;
    own(a, discard);
    for (auto* v = &a; v && v->levels > 1; v = v->whole) v->levels = 1;
  }
  void own(ArrayView& a, bool discard) const {
    if (a.whole) {
      own(*a.whole, false);
      a.storage = a.whole->storage;
    } else if (a.version && a.version.use_count() > 1) {
      auto next = replacement(a, !discard);
      next.slices = std::move(a.slices);
      a = std::move(next);
    }
    a.version.reset();
  }

  // Array slices always point directly to the logical root. The validated
  // parent count bounds both the suffix product and the absolute offset.
  ArrayView slice(ArrayView& a, int i, const char* site) const {
    index(i, a.shape.at[0], site);
    const int n = a.count / a.shape.at[0];
    ArrayView dst{a.backing(), n, a.stride, a.role};
    dst.whole = a.whole ? a.whole : &a;
    dst.base = a.base + i * n;
    dst.shape = a.shape.rank == 3 ? Index(a.shape.at[1], a.shape.at[2]) : Index(n);
    return dst;
  }
  static const ArrayView& root(const ArrayView& a) { return a.whole ? root(*a.whole) : a; }
  static bool aliases(const ArrayView& a, const ArrayView& b) {
    return &root(a) == &root(b) && (a.image() ? overlap(a, b) : intersect(a, b));
  }
  // Returns a view that is part of a. a must outlive the view.
  ArrayView part(ArrayView& a) const {
    auto dst = a;
    dst.whole = &a;
    dst.version.reset();
    // If saved values share the pixels, the view holds a reference too. A write to any of them then copies the pixels
    // first and leaves this view unchanged.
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
  // Preserve an overlapping input before the first mutation.
  void apart(ArrayView& a, const ArrayView& written) const {
    if (overlap(a, written)) a = share(a);
  }
  void distinct(const ArrayView& a, const ArrayView& b, const char* site) const {
    if (aliases(a, b)) fail("VG E0103  overlapping writable borrows of " + a.storage->name, site);
  }

  void clear(ArrayView& a, const Color& color) const {
    detach(a, true);
    reset(a, color);
  }

  // The backend controls how much metadata precedes the live count.
  int lengthWords = 1;
  int length(const ArrayView& a) const { return a.length ? word(Array<int>{*a.length}) : a.count; }
  template <typename T> int length(const Array<T>& a) const { return length(a.view); }
  // Returns the flat index of an element and fails if it is out of bounds. The overload for int avoids an Index.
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
  template <typename T> T read(const Array<T>& a, int i) const {
    check();
    T value{};
    readBytes(a.view, size_t(element(a.view, i, nullptr)) * a.view.stride, std::as_writable_bytes(std::span(&value, 1)));
    return value;
  }
  template <typename T> void write(auto&& a, int i, const T& value) const {
    detach(a.view);
    writeBytes(a.view, size_t(element(a.view, i, nullptr)) * a.view.stride, std::as_bytes(std::span(&value, 1)));
  }

  template <typename T, size_t size, size_t stride>
  Array<T> array(int count, ArrayRole role = ArrayRole::Data, ArrayUse use = ArrayUse::Host) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == size);
    static_assert(stride >= size && stride % 4 == 0);
    return {allocate(count, stride, role, use)};
  }
  template <typename T> Array<T> reshape(const Array<T>& a) const {
    auto dst = share(a);
    dst.view.slices.reset();
    dst.view.shape = {};
    return dst;
  }
  // The live length of a filter result becomes the fixed length of the new array.
  template <typename T> Array<T> reshape(const Array<T>& a, Index shape, const char* site) const {
    const int count = capacity(shape, site), live = length(a);
    if (count != live)
      fail("VG E0202  reshape requires equal element counts (" + std::to_string(live) + " vs "
           + std::to_string(count) + ")", site);
    Array<T> dst{fixed(a.view, count)};
    dst.view.slices.reset();
    dst.view.shape = shape;
    return dst;
  }
  ArrayView mesh(const ArrayView& vertices, const ArrayView& indices, const char* site) const {
    const int n = length(vertices);
    auto dst = vertices.slice() ? share(vertices) : fixed(vertices, n);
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
    dst.indices = std::make_shared<ArrayView>(indices.slice() ? share(indices) : fixed(indices, corners));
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
    if (a.slice()) fail("VG E0103  Cannot publish a variable length to an array part", nullptr);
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
  void mapSize(int src, int dst, const char* site) const {
    if (src != dst)
      fail("VG E0202  Expected equal array lengths (" + std::to_string(src) + " vs "
           + std::to_string(dst) + ")", site);
  }
  void sameShape(const ArrayView& a, const ArrayView& b, const char* site) const {
    if (a.shape.at != b.shape.at)
      fail("VG E0202  map requires equal array shapes (" + a.shape.show() + " vs " + b.shape.show() + ")", site);
  }
  // Vulkan creates cube views only of images whose level 0 is square. A square smaller level of any other image is
  // copied first.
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
  // A live length needs no check. It never exceeds the iteration count of the loop that produced it.
  void fit(const ArrayView& a, const char* site) const {
    if (!a.length) fit(a.count, maxItems, site);
  }
  // Native faults use the current range to print an iteration. Vulkan carries each range in its own launch and ticket.
  int range(Index n, const char* site) const {
    diag.current.range = n;
    if (n.least() < 0)
      fail("VG E0202  Negative range length (" + std::string(n.rank > 1 ? "shape " : "count ")
           + n.show() + ")", site);
    return n.least() ? product(n, site) : 0;
  }
  void range(int count, int length, const char* site) const {
    range(count, site);
    if (count > length)
      fail("VG E0202  GPU range exceeds array length (count " + std::to_string(count)
           + ", length " + std::to_string(length) + ")", site);
  }
  void checkSize(size_t bytes) const {
    if (values.size() != bytes)
      throw std::runtime_error("CPU program and globals.bin disagree");
  }
};
