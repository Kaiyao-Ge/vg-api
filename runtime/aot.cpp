// Runtime ABI for ahead-of-time objects. Generated code only sees handles,
// fixed-width scalars and borrowed C strings. C++ owns all lifetime and cleanup.
#include "compute.hpp"
#include "native.hpp"
#include <iostream>

namespace {
using Object = std::variant<ArrayView, std::string>;
using Span = std::variant<vg::Borrow<int>, vg::Borrow<float>>;

struct State {
  Frames& f;
  vg_context& ctx;
  std::vector<std::unique_ptr<Object>> objects;
  std::vector<Diagnostics::Trace> stack;
  std::optional<vg::NativeCall> call;
  std::vector<Span> spans;

  template<typename T> T& save(T value) {
    objects.push_back(std::make_unique<Object>(std::move(value)));
    return std::get<T>(*objects.back());
  }
};
Index subscript(int rank, int a, int b, int c) {
  Index i(a, b, c);
  i.rank = rank;
  return i;
}
}  // namespace

extern "C" {
void vg_entry(State*);

int vg_mark(State* s) { return int(s->objects.size()); }
// Handles never move. An array or string returned from this scope escapes it.
void vg_release(State* s, int mark, const void* keep) {
  auto& objects = s->objects;
  std::unique_ptr<Object> result;
  while (objects.size() > size_t(mark)) {
    auto& obj = objects.back();
    if (keep && (std::get_if<ArrayView>(obj.get()) == keep ||
                 (std::holds_alternative<std::string>(*obj) && std::get<std::string>(*obj).c_str() == keep)))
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
ArrayView* vg_alloc(State* s, int rank, int n0, int n1, int n2, int stride, int bounded, const char* site) {
  auto& f = s->f;
  const auto shape = subscript(rank, n0, n1, n2);
  Array<int> a{f.allocate(f.capacity(shape,site), stride, ArrayRole::Data, ArrayUse::Host)};
  a.view.shape = shape;
  return &s->save(bounded ? f.bounded(a).view : a.view);
}
int vg_length(State* s, ArrayView* v) { return s->f.length(Array<int>{*v}); }
int vg_capacity(ArrayView* v) { return v->count; }
int vg_axis(ArrayView* v, int k) { return v->shape.at[k]; }
ArrayView* vg_share(State* s, ArrayView* v) { return &s->save(s->f.share(*v)); }
ArrayView* vg_reshape(State* s, ArrayView* v, int rank, int n0, int n1, int n2, const char* site) {
  Array<int> a{s->f.share(*v)};  // Mark the caller's handle, not a copy of it.
  return &s->save((rank ? s->f.reshape(a, subscript(rank, n0, n1, n2), site) : s->f.reshape(a)).view);
}
void vg_unshare(ArrayView* v) { v->version.reset(); }
void vg_rebind(ArrayView* dst, ArrayView* src) { *dst = *src; }
void vg_edit(State* s, ArrayView* v, int extent) { s->f.detach(*v, v->count == extent); }
ArrayView* vg_successor(State* s, ArrayView* v, int preserve) {
  return &s->save(s->f.successor(*v, preserve));
}
void vg_commit(ArrayView* a, ArrayView* result) { Frames::commit(*a, *result); }
void* vg_address(ArrayView* v, int length) {
  if (length && !v->length) return nullptr;
  return vg::address(length ? *v->length : *v);
}
void vg_publish(State* s, ArrayView* v, int n) {
  if (v->length) s->f.write(Array<int>{*v->length}, 0, n);
}
void vg_access(State* s, ArrayView* v, int rank, int i0, int i1, int i2, int offset, int size, void* data,
               int write, const char* site) {
  auto& f = s->f;
  if (!write) f.check();
  const Array<int> a{*v};
  const int i = rank > 1 ? f.element(a, subscript(rank, i0, i1, i2), site) : f.element(a, i0, site);
  auto bytes = std::span(static_cast<std::byte*>(data), size_t(size));
  size_t at = size_t(i)*v->stride + offset;
  if (write) {
    f.detach(*v);
    f.writeBytes(*v, at, bytes);
  }
  else f.readBytes(*v, at, bytes);
}
// Runs before every dispatch, so later faults know how to print an iteration.
int vg_extent(State* s, int rank, int n0, int n1, int n2, const char* site) {
  s->f.diag.current.range = subscript(rank, n0, n1, n2);
  return s->f.range(s->f.diag.current.range, site);
}
void vg_same_shape(State* s, ArrayView* a, ArrayView* b, const char* site) { s->f.sameShape(*a, *b, site); }
void vg_range(State* s, int n, int limit, int equal, const char* site) {
  if (equal) s->f.mapSize(n,limit,site);
  else s->f.range(n,{limit},site);
}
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
  return s->save(std::string(a)+b).c_str();
}
// A variable owns its copy even when assigned a temporary in a nested scope.
std::string* vg_text(State* s, const char* value) { return &s->save(std::string(value)); }
const char* vg_chars(const std::string* text) { return text->c_str(); }
void vg_assign(std::string* text, const char* value) { *text = value; }
void vg_print_i32(State* s, int v) { s->f.check(); std::cout << v << '\n'; }
void vg_print_f32(State* s, float v) { s->f.check(); std::cout << v << '\n'; }
void vg_print_string(State* s, const char* v) { s->f.check(); std::cout << v << '\n'; }

vg_context* vg_begin(State* s, const char* name) {
  s->call.emplace(s->f, s->ctx, name);
  return &s->ctx;
}
void* vg_borrow(State* s, ArrayView* v, int fp, int read, int write) {
  if (write) s->f.detach(*v, !read && !v->length);
  if (fp)
    s->spans.emplace_back(std::in_place_index<1>, *s->call, Array<float>{*v}, read, write, v);
  else
    s->spans.emplace_back(std::in_place_index<0>, *s->call, Array<int>{*v}, read, write, v);
  return std::visit([](auto& a) -> void* { return a.data.data(); }, s->spans.back());
}
const char* vg_end(State* s, int status, const char* text, int stringResult) {
  s->call->check(status);
  const char* result = stringResult ? s->save(s->call->copyString(text)).c_str() : nullptr;
  for (auto& span : s->spans) std::visit([](auto& a) { a.commit(); }, span);
  s->spans.clear();
  s->call.reset();
  return result;
}
}

void runNative(Frames& frames, vg_context& context) {
  State state{frames, context, {}, {}, {}, {}};
  vg_entry(&state);
  frames.check();
}
