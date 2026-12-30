// Runtime ABI for ahead-of-time objects. Generated code only sees handles,
// fixed-width scalars and borrowed C strings. C++ owns all lifetime and cleanup.
#ifdef VG_COMPUTE
#include "compute.hpp"
#include "rows.hpp"
#endif
#include "schedule.hpp"
#include "aot.hpp"
#include "platform.hpp"
#include <cstdio>
#include <iostream>
#include <optional>
#include <utility>

namespace {
// Compiled code refers to a text by a pointer to its characters, which end with a zero byte for native functions.
// The length is stored in front of the characters. compiler/aot.cpp lays out literals in the same way.
struct Text {
  std::string data{};
  explicit Text(std::string_view a, std::string_view b = {}) {
    const int length = int(a.size() + b.size());
    data.reserve(sizeof length + a.size() + b.size());
    data.append(reinterpret_cast<const char*>(&length), sizeof length).append(a).append(b);
  }
  const char* chars() const { return data.data() + sizeof(int); }
  static std::string_view view(const char* chars) {
    int length;
    std::memcpy(&length, chars - sizeof length, sizeof length);
    return {chars, size_t(length)};
  }
};
using Object = std::variant<ArrayView, Text>;
using Span = std::variant<vg::Borrow<int>, vg::Borrow<float>>;

// No object or storage references escape the call. Device lengths are compared
// by the identity of the published packet, even when its value is zero.
struct Value {
  uint64_t elements, length;
  int count, rank;
  std::array<int, 3> axes;
  bool operator==(const Value&) const = default;
};
Value identify(const Frames& f, const ArrayView& v, bool contents = true) {
  return {contents ? f.valueId(v) : 0, v.length ? f.valueId(*v.length) : 0,
          v.count, v.shape.rank, v.shape.at};
}

struct Query {
  const char* producer;
  std::vector<Value> inputs{};
  std::string scalars{};
  std::vector<ArrayView*> outputs{};
  std::optional<Value> domain{};
  std::shared_ptr<ArrayVersion> spare{};
  bool covered = true;
};

// The block of array elements that a CPU loop is visiting.
struct Window {
  ArrayView* view = nullptr;
  int next = 0, live = 0, end = 0;
  bool read = false, write = false;
  const char* site = nullptr;
  size_t at = 0;
  std::vector<std::byte> data{};
};
}  // namespace

namespace vg {
// Every output of one successful call points at the same record. Recovery
// starts a new generation, so pending GPU failures cannot leave a hit.
struct Result {
  std::shared_ptr<char> generation;
  const char* producer;
  std::vector<Value> inputs;
  std::string scalars;
  std::vector<Value> outputs{};

  Result(const std::shared_ptr<char>& session, const Query& q)
      : generation(session), producer(q.producer), inputs(q.inputs), scalars(q.scalars) {}
};
}

struct vg::State {
  Frames& f;
  vg_context& ctx;
  std::vector<std::unique_ptr<Object>> objects{};
  std::vector<Diagnostics::Trace> stack{};
  std::optional<vg::NativeCall> call{};
  std::vector<Span> spans{};
  Window window{};
  // Scratch space for simultaneously active queries, reused on the next call.
  std::vector<Query> queries{};
  size_t depth = 0;
  std::shared_ptr<char> generation{};
  Query& query() { return queries[depth - 1]; }
  // The arguments of the next launch.
  std::vector<ArrayBinding> arrays{};
  std::vector<Binding> names{};
  std::vector<ArrayView> levels{};
  bool stale = false;  // The result of vg_turned needs new contents.
#ifdef VG_COMPUTE
  RowTeam team{};
#endif

  template<typename T> T& save(T value) {
    objects.push_back(std::make_unique<Object>(std::move(value)));
    return std::get<T>(*objects.back());
  }
};
using vg::State;

static Index subscript(int rank, int a, int b, int c) {
  Index i(a, b, c);
  i.rank = rank;
  return i;
}

// Every function here also belongs in symbols.def.
extern "C" {

int vg_mark(State* s) { return int(s->objects.size()); }
// Releases the objects created since mark, except keep, which the scope returns. Objects never move in memory.
void vg_release(State* s, int mark, const void* keep) {
  auto& objects = s->objects;
  std::unique_ptr<Object> result;
  while (objects.size() > size_t(mark)) {
    auto& obj = objects.back();
    if (keep && (std::get_if<ArrayView>(obj.get()) == keep ||
                 (std::holds_alternative<Text>(*obj) && std::get<Text>(*obj).chars() == keep)))
      result = std::move(obj);
    objects.pop_back();
  }
  if (result) objects.push_back(std::move(result));
}
void vg_enter(State* s, const char* caller) {
  s->stack.push_back(s->f.diag.current);
  s->f.diag.enter(caller);
}
void vg_leave(State* s) {
  auto& current = s->f.diag.current;
  current.callers = s->stack.back().callers;
  current.depth = s->stack.back().depth;
  s->stack.pop_back();
}
void vg_sites(State* s, const char** table, int n) {
  s->f.diag.sites = {table, size_t(n)};
}
ArrayView* vg_slot(State* s) { return &s->save(ArrayView{}); }
ArrayView* vg_alloc(State* s, int rank, int n0, int n1, int n2, int stride, const char* site,
                    int role, int use) {
  auto& f = s->f;
  const auto shape = subscript(rank, n0, n1, n2);
  // Without a source location, the size comes from another array and can be 0.
  const int n = site ? f.capacity(shape,site) : f.product(shape,site);
  Array<int> a{f.allocate(n, stride, ArrayRole(role), ArrayUse(use))};
  a.view.shape = shape;
  return &s->save(a.view);
}
int vg_length(State* s, ArrayView* v) { return s->f.length(*v); }
int vg_capacity(ArrayView* v) { return v->count; }
int vg_axis(ArrayView* v, int k) { return v->shape.at[k]; }
ArrayView* vg_share(State* s, ArrayView* v) { return &s->save(s->f.share(*v)); }
ArrayView* vg_reshape(State* s, ArrayView* v, int rank, int n0, int n1, int n2, const char* site) {
  Array<int> a{s->f.share(*v)};  // Mark the caller's handle, not a copy of it.
  return &s->save((rank ? s->f.reshape(a, subscript(rank, n0, n1, n2), site) : s->f.reshape(a)).view);
}
ArrayView* vg_mesh(State* s, ArrayView* vertices, ArrayView* indices, const char* site) {
  static const ArrayView none{};
  return &s->save(s->f.mesh(*vertices, indices ? *indices : none, site));
}
void vg_unshare(ArrayView* v) { v->version.reset(); }
void vg_rebind(State* s, ArrayView* dst, ArrayView* src, const char* site) { s->f.assign(*dst, *src, site); }
void vg_edit(State* s, ArrayView* v, int extent) {
  s->f.detach(*v, v->count == extent);
#ifdef VG_COMPUTE
  // Native kernels can publish through the length pointer in the same loop.
  if (v->length) v->length->version.reset();
#endif
}

void vg_selected(State*, const char* producer, int mode) {
  if (tracing()) std::fprintf(stderr, "vg_binding producer=%s action=%s\n", producer,
                              mode == 2 ? "indirect" : mode == 1 ? "reuse" : "run");
}
void vg_result(State* s, const char* producer) {
  if (!s->generation) s->generation = std::make_shared<char>();
  if (s->depth == s->queries.size()) s->queries.emplace_back();
  ++s->depth;
  auto& q = s->query();
  q.producer = producer;
  q.inputs.clear();
  q.scalars.clear();
  q.outputs.clear();
  q.domain.reset();
  q.covered = true;
}
void vg_input(State* s, ArrayView* v, int contents) {
  s->query().inputs.push_back(identify(s->f, *v, contents != 0));
}
void vg_scalar(State* s, const void* data, int bytes) {
  s->query().scalars.append(static_cast<const char*>(data), size_t(bytes));
}
void vg_output(State* s, ArrayView* v) { s->query().outputs.push_back(v); }
void vg_domain_of(State* s, ArrayView* v) { s->query().domain = identify(s->f, *v, false); }
int vg_needed(State* s) {
  auto& q = s->query();
  if (q.domain) {
    // The ordinary checked loop still runs on a mismatch. In particular a
    // successful short write is never evidence for a whole output.
    for (auto* v : q.outputs) {
      Value out = identify(s->f, *v, false);
      if (out.rank != 1 || q.domain->rank != 1 || out.count != q.domain->count || out.length != q.domain->length)
        q.covered = false;
    }
  }
  auto& first = q.outputs.front()->version;
  const auto* old = first ? first->result.get() : nullptr;
  bool hit = q.covered && old && old->generation == s->generation && old->producer == q.producer &&
             old->inputs == q.inputs && old->scalars == q.scalars && old->outputs.size() == q.outputs.size();
  for (size_t i = 0; hit && i < q.outputs.size(); ++i) {
    const auto& v = *q.outputs[i];
    hit = v.version && v.version->result.get() == old && identify(s->f, v) == old->outputs[i];
  }
  if (tracing()) std::fprintf(stderr, "vg_result producer=%s action=%s live=%ld coverage=%s\n", q.producer,
                              hit ? "reuse" : "run", s->generation.use_count() - 1, q.covered ? "full" : "unknown");
  if (hit) --s->depth;
  else if (q.covered && q.outputs.size() == 1 && old && old->producer == q.producer &&
           old->generation == s->generation && first.use_count() == 1 && first->result.use_count() == 1) {
    // No snapshot or sibling output can still use this record. Recycle its
    // allocations across repeated calls with changing inputs.
    q.spare = std::move(first);
  }
  return !hit;
}
void vg_complete(State* s) {
  auto& q = s->query();
  --s->depth;
  if (!q.covered) return;
  if (q.spare) {
    auto& v = *q.outputs.front();
    if (!v.version) {
      v.version = std::move(q.spare);
      v.version->id = 0;
      auto& old = *v.version->result;
      old.inputs = q.inputs;
      old.scalars = q.scalars;
      old.outputs.front() = identify(s->f, v);
      return;
    }
    q.spare.reset();
  }
  auto result = std::make_shared<vg::Result>(s->generation, q);
  result->outputs.reserve(q.outputs.size());
  for (auto* v : q.outputs) result->outputs.push_back(identify(s->f, *v));
  for (auto* v : q.outputs) v->version->result = result;
}
ArrayView* vg_successor(State* s, ArrayView* v, int preserve) {
  return &s->save(s->f.successor(*v, preserve));
}
// A copy of this rectangle of v with its axes exchanged, or a null pointer if the launch should read v. If the copy is
// stale, the caller fills it.
ArrayView* vg_turned(State* s, ArrayView* v, int at, int step, int rows, int columns, int lanes) {
  // The turn has its own one-dimensional dispatch, which can exceed the device limit even if the reader fits.
  auto [copy, stale] = int64_t(rows) * columns <= s->f.maxItems
      ? s->f.turned(*v, {at, step, rows, columns}, lanes, s->arrays) : Turned{};
  s->arrays.clear();
  s->stale = stale;
  return copy.storage ? &s->save(copy) : nullptr;
}
int vg_stale(State* s) { return std::exchange(s->stale, false); }
#ifdef VG_COMPUTE
int vg_scratch(ArrayView* v) {
  return !v->whole && !v->length && v->version.use_count() <= 1;
}
void vg_steps(State* s, int rows, int cols, int steps, void* context, vg::RowTeam::Step step) {
  int count = s->team.repeat(rows, cols, steps, context, step);
  if (tracing()) std::fprintf(stderr, "vg_steps rows=%d cols=%d steps=%d threads=%d\n", rows, cols, steps, count);
}
void vg_rows(State* s, int rows, int cols, int cost, void* context, vg::RowTeam::Kernel kernel) {
  int count = s->team.run(rows, cols, cost, context, kernel);
  if (tracing()) std::fprintf(stderr, "vg_rows rows=%d cols=%d cost=%d threads=%d\n", rows, cols, cost, count);
}
void* vg_address(ArrayView* v, int length) {
  if (length && !v->length) return nullptr;
  return vg::address(length ? *v->length : *v);
}
#endif
void vg_publish(State* s, ArrayView* v, int n) {
  if (v->length) {
    v->length->version.reset();
    s->f.write(Array<int>{*v->length}, 0, n);
  }
}
void vg_access(State* s, ArrayView* v, int rank, int i0, int i1, int i2, int offset, int size, void* data,
               int write, const char* site) {
  auto& f = s->f;
  if (!write) f.check();
  const int i = rank > 1 ? f.element(*v, subscript(rank, i0, i1, i2), site) : f.element(*v, i0, site);
  auto bytes = std::span(static_cast<std::byte*>(data), size_t(size));
  size_t at = size_t(i)*v->stride + offset;
  if (write) {
    f.detach(*v);
    f.writeBytes(*v, at, bytes);
  }
  else f.readBytes(*v, at, bytes);
}
// Visits an array in blocks. Call vg_each once, then vg_window until it returns null.
// If write is 2, the blocks are written without reading the old elements.
void vg_each(State* s, ArrayView* v, int first, int limited, int limit, int write, const char* site) {
  auto& f = s->f;
  auto& w = s->window;
  w = {v, first, 0, first, write != 2, write != 0, site};
  if (limited && first >= limit) return;
  if (write) f.detach(*v);
  w.live = f.length(*v);
  w.end = limited ? limit : w.live;
  if (first >= w.end) return;
  if (w.read) f.check();
  f.index(first, w.live, site);
}
void* vg_window(State* s, int* first, int* count) {
  auto& w = s->window;
  const auto stride = w.view->stride;
  if (w.write && !w.data.empty()) s->f.writeBytes(*w.view, w.at, w.data);
  const int stop = std::min(w.end, w.live);
  if (w.next >= stop) {
    // Report an index out of range only after the loop has visited all valid elements before it.
    if (w.end > w.next) s->f.index(w.live, w.live, w.site);
    w.data.clear();
    return nullptr;
  }
  *first = w.next;
  *count = std::min(stop - w.next, int(65536 / stride));
  w.at = size_t(w.next) * stride;
  w.next += *count;
  w.data.resize(*count * stride);
  if (w.read) s->f.readBytes(*w.view, w.at, w.data);
  return w.data.data();
}
int vg_extent(State* s, int rank, int n0, int n1, int n2, const char* site) {
  return s->f.range(subscript(rank, n0, n1, n2), site);
}
void vg_same_shape(State* s, ArrayView* a, ArrayView* b, const char* site) { s->f.sameShape(*a, *b, site); }
void vg_range(State* s, int n, int limit, int equal, const char* site) {
  if (equal) s->f.mapSize(n,limit,site);
  else s->f.range(n,limit,site);
}
void vg_fit(State* s, ArrayView* v, const char* site) { s->f.fit(*v, site); }
void vg_conflict(State* s, const char* message, const char* site) { s->f.fail(message, site); }
void vg_bounds(State* s, int rank, int i0, int i1, int i2, int, int n0, int n1, int n2, int origin, int lane) {
  s->f.diag.bounds(subscript(rank, i0, i1, i2), subscript(rank, n0, n1, n2), s->f.diag.sites[origin], lane);
}
void vg_collision(State* s, int rank, int i0, int i1, int i2, int previous, int origin, int lane) {
  s->f.diag.collision(subscript(rank, i0, i1, i2), previous, s->f.diag.sites[origin], lane);
}
int vg_next(State* s) { return s->f.advance(); }
float vg_clock(State* s, int delta) { return delta ? s->f.delta : s->f.elapsed; }
const char* vg_concat(State* s, const char* a, const char* b) {
  return s->save(Text(Text::view(a), Text::view(b))).chars();
}
// A variable owns its copy even when assigned a temporary in a nested scope.
Text* vg_text(State* s, const char* value) { return &s->save(Text(Text::view(value))); }
const char* vg_chars(const Text* text) { return text->chars(); }
int vg_text_at(State* s, const char* text, int i, const char* site) { return s->f.textAt(Text::view(text), i, site); }
void vg_assign(Text* text, const char* value) { *text = Text(Text::view(value)); }
void vg_print_i32(State* s, int v) { s->f.check(); std::cout << v << '\n'; }
void vg_print_f32(State* s, float v) { s->f.check(); std::cout << v << '\n'; }
void vg_print_string(State* s, const char* v) { s->f.check(); std::cout << Text::view(v) << '\n'; }

// Images and Vulkan launches.
ArrayView* vg_lookup(State* s, const char* name) { return &s->save(s->f.lookup(name)); }
ArrayView* vg_image(State* s, const char* name, int kind, int rank, int n0, int n1, int n2, int channels,
                    const char* site) {
  const auto shape = subscript(rank, n0, n1, n2);
  s->f.capacity(shape, site);
  return &s->save(s->f.surface(name, Surface(kind), shape, channels));
}
ArrayView* vg_image_layer(State* s, ArrayView* v, int i, const char* site) { return &s->save(s->f.layer(*v, i, site)); }
ArrayView* vg_image_level(State* s, ArrayView* v, int k, const char* site) { return &s->save(s->f.level(*v, k, site)); }
int vg_image_levels(ArrayView* v) { return v->levels; }
void vg_apart(State* s, ArrayView* v, ArrayView* written) { s->f.apart(*v, *written); }
void vg_distinct(State* s, ArrayView* a, ArrayView* b, const char* site) { s->f.distinct(*a, *b, site); }
ArrayView* vg_mipmaps(State* s, ArrayView* v) { return &s->save(s->f.smaller(*v)); }
void vg_clear(State* s, ArrayView* v, const Color* value) { s->f.clear(*v, *value); }
void vg_present(State* s, ArrayView* v, const char* site) { s->f.present(*v, site); }

void vg_check_size(State* s, int bytes) { s->f.checkSize(bytes); }
void vg_load(State* s, int offset, int size, void* value) { std::memcpy(value, &s->f.values[offset], size); }
void vg_store(State* s, int offset, int size, const void* value) { std::memcpy(&s->f.values[offset], value, size); }
void vg_fault(State* s, ArrayView* v) {
  s->f.fault = {*v};
  s->f.write(s->f.fault, 1, s->f.maxItems);
}
int vg_ticket(State* s, int rank, int n0, int n1, int n2) { return s->f.ticket(subscript(rank, n0, n1, n2)); }

ArrayView* vg_prefix(State* s, ArrayView* v, int count) {
  auto a = *v;
  a.count = count;
  return &s->save(a);
}
int vg_fixed(ArrayView* v) { return Frames::fixedLength(Array<int>{*v}); }
ArrayView* vg_grow(State* s, ArrayView* v) { return &s->f.grow(*v); }
ArrayView* vg_domain(State* s, ArrayView* v) { return &s->save(s->f.domain(Array<int>{*v}).view); }
int vg_word(State* s, ArrayView* v) { return s->f.word(Array<int>{*v}); }
ArrayView* vg_pack(State* s, int bits) { return &s->save(s->f.pack(bits).view); }
// Copies one element, or all elements if rank is 0.
ArrayView* vg_snapshot(State* s, ArrayView* v, int rank, int i0, int i1, int i2, const char* site) {
  const Array<int> a{*v};
  if (!rank) return &s->save(s->f.snapshot(a).view);
  return &s->save((rank > 1 ? s->f.snapshot(a, subscript(rank, i0, i1, i2), site) : s->f.snapshot(a, i0, site)).view);
}
// If one workgroup covers all elements, it writes the sum directly to result.
ArrayView* vg_partials(State* s, ArrayView* result, ArrayView* scratch, int n, int block) {
  if (n <= block) s->f.detach(*result);
  return vg_prefix(s, n <= block ? result : scratch, 1 + (n - 1) / block);
}

// The levels are sized for the capacity. Only the first pass stops at the live length.
void vg_levels(State* s, ArrayView* v) {
  s->levels = {*v};
  s->levels[0].length.reset();
}
int vg_climb(State* s, int block) {
  const int n = s->levels.back().count;
  if (n <= block) return 0;
  s->levels.push_back(s->f.allocate((n - 1) / block, 4, ArrayRole::Data, ArrayUse::Overwrite));
  return 1;
}
int vg_descend(State* s) { return s->levels.size() > 1; }
ArrayView* vg_level(State* s, int below) { return &s->save(s->levels.end()[-1 - below]); }
void vg_drop_level(State* s) { s->levels.pop_back(); }

void vg_bind(State* s, ArrayView* v, int mode, int whole) { s->arrays.push_back({*v, AccessMode(mode), whole != 0}); }
// The array that was bound last is read as a cube.
void vg_cube(State* s, const char* site) {
  auto& a = s->arrays.back().view;
  a = s->f.cube(a, site);
}
void vg_bind_name(State* s, const char* name, ArrayView* v) { s->names.push_back({name, *v}); }
void vg_launch(State* s, int kernel, int n, ArrayView* src, ArrayView* dst, const char* function,
               int rank, int n0, int n1, int n2) {
  DispatchSize size = DirectRange{n, subscript(rank, n0, n1, n2)};
  if (src) size = DeviceRange{src->storage->slot, dst->storage->slot};
  s->f.launch(kernel, size, s->arrays, s->names, function);
  s->arrays.clear();
  s->names.clear();
}

vg_context* vg_begin(State* s, const char* name) {
  s->call.emplace(s->f, s->ctx, name);
  return &s->ctx;
}
void* vg_borrow(State* s, ArrayView* v, int fp, int read, int write) {
  if (fp)
    s->spans.emplace_back(std::in_place_index<1>, *s->call, *v, read, write);
  else
    s->spans.emplace_back(std::in_place_index<0>, *s->call, *v, read, write);
  return std::visit([](auto& a) -> void* { return a.data.data(); }, s->spans.back());
}
const char* vg_end(State* s, int status, const char* text, int stringResult) {
  s->call->check(status);
  const char* result = stringResult ? s->save(Text(s->call->copyString(text))).chars() : nullptr;
  for (auto& span : s->spans) std::visit([](auto& a) { a.commit(); }, span);
  s->spans.clear();
  s->call.reset();
  return result;
}
}

namespace vg {
static void* const services[]{
#define VG(name) reinterpret_cast<void*>(&name),
#ifdef VG_COMPUTE
#define VG_NATIVE_ONLY(name) VG(name)
#else
#define VG_NATIVE_ONLY(name) nullptr,
#endif
#include "symbols.def"
};

ObjectCode::ObjectCode(const std::filesystem::path& folder, std::string_view signatures,
                       size_t exports, std::vector<void*> bindings)
    : library(std::make_unique<Library>(folder / programName)),
      image(*static_cast<const Descriptor*>(library->require("vg_program"))), imports(std::move(bindings)) {
  if (image.version != VG_ABI || image.bytes != sizeof(Descriptor))
    throw std::runtime_error("This program and its launcher come from different VG versions. Build it again.");
#ifdef VG_COMPUTE
  constexpr unsigned target = 0;
#else
  constexpr unsigned target = 1;
#endif
  if (exports) {
    if (image.module != 1 || image.target != target || !image.signatures || signatures != image.signatures ||
        exports != image.exportCount || imports.size() != image.importCount)
      throw std::runtime_error("The module in " + folder.filename().string() + " has other functions than this program "
                               "was compiled for. Compile the program again.");
  } else if (image.module || image.exportCount || image.target != target) {
    throw std::runtime_error("Wrong VG application target. Build it again.");
  }
  auto invalid = [] { throw std::runtime_error("Invalid VG program descriptor. Build it again."); };
  if (!image.entry || image.runtimeCount != std::size(services) || image.alignment != alignof(uint64_t) ||
      image.globalBytes > SIZE_MAX - 7 || image.defaultMode > unsigned(Mode::Offscreen) || image.usesArguments > 1 ||
      (image.importCount && !image.imports) || (image.exportCount && !image.exports))
    invalid();
  for (size_t i = 0; i < image.exportCount; ++i)
    if (!image.exports[i]) invalid();
  for (size_t i = 0; i < image.importCount; ++i)
    if (!image.imports[i] || !*image.imports[i] || (exports && !imports[i])) invalid();
}
ObjectCode::~ObjectCode() = default;

Program::Program(const ObjectCode& object, Frames& frames, vg_context& context)
    : code(object), state(new State{frames, context}), globals((object.image.globalBytes + 7) / 8),
      ctx{state.get(), globals.data(), services, object.imports.data()} {
  code.image.entry(&ctx);
  frames.check();
  kept = state->objects.size();
}

void Program::recover() {
  auto& f = state->f;
  state->objects.resize(kept);
  state.reset(new State{f, state->ctx, std::move(state->objects)});
  ctx.state = state.get();
  f.diag.current.callers = {};
  f.diag.current.depth = 0;
  if (f.diag.pending.empty()) return;
  f.diag.pending.clear();
  f.write(f.fault, 0, 0);  // A shader writes a fault only if the record is empty.
}
}  // namespace vg
