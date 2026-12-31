#include "regions.hpp"

#include <cstdlib>

#include "access.hpp"
#include "collectives.hpp"
#include "layout.hpp"
#include "reuse.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
namespace {
Node op(Code code, Node a, Node b) {
  return make(code, among(code, Less, GreaterEqual, Equal) ? BOOL : I32, {a, b});
}
Node choose(Node test, Node yes, Node no) { return make(Select, I32, {test, yes, no}); }
Node lower(Node a, Node b) { return choose(op(Less, a, b), a, b); }
Node upper(Node a, Node b) { return choose(op(Less, a, b), b, a); }

// Only stores in a single invocation may publish. A write to a saved output
// invalidates the result even if no store to an input executed.
Node writer(const Program& p, string_view name, const Reuse& reuse) {
  // A reused entry may dispatch zero lanes, leaving its previous command untouched.
  if (p.reuse.has(name) || p.results.has(name)) return {};
  const auto& fn = p.functions.at(name);
  // Stores through a borrowed parameter may also touch a second input or
  // the retained output. A command derived from the named global alone
  // would then describe only part of this invocation's writes.
  if (!fn.entry() || fn.body.size() != 1 || !fn.writable.empty()) return {};
  Node loop = fn.body.front(), input;
  if (loop->op != Parallel || fixedExtent(loop->args[1], p.fixed(name)) != 1 ||
      contains(loop, Return, Merge, Barrier, Discard)) return {};
  for (Node n : walk(loop))
    if (n->op == Store && reuse.inputs.has(n->args[0]->name)) {
      if ((input && !same(input, n->args[0])) || contain(n->args, Store)) return {};
      input = n->args[0];
    }
  if (!input) return {};
  for (auto& [a, mode] : p.effects(loop))
    if (writes(mode) && (reuse.outputs.has(a) || (reuse.inputs.has(a) && a != input->name))) return {};
  return input;
}

struct AxisWindow {
  int64_t size, before = 0, after = 0;
  bool operator==(const AxisWindow&) const = default;
};
using Window = std::vector<AxisWindow>;

struct Work {
  int64_t count;
  Window box;  // Empty for a full launch, otherwise relative to the original stores.
};
using Packets = Table<Work, Node>;

Window neighborhood(const Program&, Node, const Reuse&, string_view, int64_t);

// The first three words drive Vulkan dispatch. Word 3 is the exact lane count, followed by (start, width)
// for each axis. Restore the original lane for both array indexing and diagnostics, keeping lanes per cell together.
void remap(Node& loop, Reuse& result, const Window& box, int64_t lanes) {
  Node packet = result.packets.front();
  Node i = loop->args[0];
  auto read = [&](int k) { return make(Load, I32, {packet, number(k)}); };
  std::vector<Node> body{make(If, {op(GreaterEqual, i, read(3))}, {}, {make(Return, VOID)})};
  Node cell = lanes == 1 ? i : op(Div, i, number(lanes));
  Node index = lanes == 1 ? Node{} : op(Mod, i, number(lanes));
  for (int k = int(box.size()) - 1; k >= 0; --k) {
    // The tail guard already bounds the quotient on the outermost axis.
    Node digit = cell;
    if (k) {
      Node width = read(5 + 2*k);
      digit = op(Mod, cell, width);
      cell = op(Div, cell, width);
    }
    Node coord = op(Add, read(4 + 2*k), digit);
    index = index ? op(Add, index, op(Mul, coord, number(lanes))) : coord;
    lanes *= box[k].size;
  }
  std::vector<Node> update{make(Assign, {i, index}),
                           make(Assign, {make(BuiltinVar, I32, {}, "vgIteration"), i})};
  // A clipped box with full volume starts at zero on every axis.
  if (box.size() > 1) body.push_back(make(If, {op(Less, read(3), number(lanes))}, {}, update));
  else body += update;
  Node guard = make(If, {op(Equal, result.state, number(2))}, {}, body);
  loop = replace(loop, {.body = Nodes{guard} + loop->body});
}

void instrument(Program& p, Node& loop, Node input, int64_t lanes, const Packets& packets) {
  const auto& box = packets.begin()->second.box;
  auto local = [&] { return p.temporary("vgBound", {}, I32); };
  Node touched = local();
  std::vector<Node> body{make(Let, {touched, number(0)})}, lo, hi;
  for (auto axis : box) {
    body.push_back(make(Let, {lo.emplace_back(local()), number(axis.size)}));
    body.push_back(make(Let, {hi.emplace_back(local()), number(0)}));
  }
  auto visit = [&](auto& visit, Node n) -> Node {
    if (n->op != Store || !same(n->args[0], input))
      return rebuilt(n, [&](Node x) { return visit(visit, x); });
    // Capture the address once, inside the store's original validity
    // guard. Its expression can itself read the element being replaced.
    std::vector<Node> steps;
    auto coords = axes(n->args[1]);
    if (!box.empty()) {
      for (Node& x : coords) {
        Node slot = local();
        steps.push_back(make(Let, {slot, x}));
        x = slot;
      }
      Node index = n->args[1]->op == Index ? replace(n->args[1], {.args = coords}) : coords.front();
      n = replace(n, {.args = {{input, index, n->args[2]}}});
    }
    steps.push_back(n);
    steps.push_back(make(Assign, {touched, number(1)}));
    for (size_t k = 0; k < box.size(); ++k) {
      Node x = coords[k];
      steps.push_back(make(Assign, {lo[k], lower(lo[k], x)}));
      steps.push_back(make(Assign, {hi[k], upper(hi[k], x)}));
    }
    return make(Block, VOID, {}, {}, steps);
  };
  for (Node s : loop->body) body.push_back(visit(visit, s));
  // Capture addresses once. All local launches use the same coordinates,
  // but a more distant consumer may need a wider neighborhood.
  for (auto& [to, job] : packets) {
    Node n = local(), work = number(job.box.empty() ? job.count : lanes);
    for (int k = 0; k < int(job.box.size()); ++k) {
      auto [size, before, after] = job.box[k];
      Node start = upper(number(0), op(Sub, lo[k], number(before)));
      Node end = lower(number(size), op(Add, hi[k], number(after + 1)));
      Node width = local();
      body.push_back(make(Let, {width, upper(number(0), op(Sub, end, start))}));
      body.push_back(make(Store, {to, number(4 + 2*k), start}));
      body.push_back(make(Store, {to, number(5 + 2*k), width}));
      work = op(Mul, work, width);
    }
    body.push_back(make(Let, {n, choose(op(Equal, touched, number(1)), work, number(0))}));
    body.push_back(make(Publish, {to, n}));
  }
  // Expose the single writer to versionLoop. A multi-input map keeps its shape comparisons.
  if (loop->args.size() == 2 && loop->args[1]->op == Length)
    loop = replace(loop, {.args = {{loop->args[0], number(1)}}});
  loop = replace(loop, {.body = body});
}

// Union all paths through the parent's outputs before adding the next offset.
// Pointwise reads also preserve multi-axis mappings and groups of lanes per cell.
Window compose(const Program& p, const Work& from, Node loop, const Reuse& parent, const Reuse& child) {
  if (from.box.empty()) return {};
  int64_t before = 0, after = 0;
  for (auto input : child.inputs) {
    if (!parent.outputs.has(input)) continue;  // Other writers still invalidate the entire result.
    auto reads = neighborhood(p, loop, child, input, from.count);
    if (reads.size() != 1 || reads.front().size != from.count) return {};
    before = std::max(before, reads.front().before);
    after = std::max(after, reads.front().after);
  }
  if (!before && !after) return from.box;
  if (from.box.size() != 1 || from.box.front().size != from.count) return {};
  // Each radius is bounded by the launch size. Saturate after every step,
  // keeping the writer's signed 32-bit endpoint arithmetic in range too.
  return {{from.count, std::min(from.count, from.box.front().before + before),
                       std::min(from.count, from.box.front().after + after)}};
}

void relay(Program& p, string_view root, string_view publisher, Packets& packets, size_t limit) {
  std::deque<string_view> pending{root};
  while (!pending.empty()) {
    auto name = pending.front();
    pending.pop_front();
    auto& parent = p.reuse.at(name);
    auto& from = packets.at(parent.packets.front());
    for (auto& [key, child] : p.reuse) {
      // Only the immediate parent may advance this edge. Other writers
      // invalidate normally, and the publisher must not also change the child.
      if (!child.packets.empty() || !child.writers.has(name) || child.writers.has(publisher) ||
          parent.writers.has(key) || !child.transient.empty() ||
          std::ranges::none_of(child.inputs, [&](auto a) { return parent.outputs.has(a); }) ||
          std::ranges::any_of(child.outputs, [&](auto a) { return parent.outputs.has(a); })) continue;
      auto& loops = p.functions.at(child.function).body;
      if (loops.size() != 1 || !is(loops.front(), Parallel, Scan) ||
          fixedExtent(loops.front()->args[1], child.fixed(p)) != from.count) continue;
      auto box = compose(p, from, loops.front(), parent, child);
      Node packet;
      for (auto& [to, job] : packets)
        if (job.box == box) packet = to;
      if (!packet) {
        if (packets.size() >= limit) continue;
        packet = p.temporary("vgWork", Size{4 + 2 * int64_t(box.size())});
        packets[packet] = {from.count, box};
      }
      child.packets.push_back(packet);
      child.publisher = publisher;
      child.writers[name] = 2;
      pending.push_back(key);
    }
  }
}

// A fresh intermediate contains no old values. Compute the affected output
// first, then take the inverse relation to cover every read of that output.
// If either relation is unknown both stages must run in full on any write.
Window temporary(Program& p, const Reuse& first, const Reuse& last, Window& input) {
  auto loop = p.functions.at(last.function).body.front();
  auto reads = neighborhood(p, loop, last, first.transient, first.extent);
  if (input.size() != 1 || reads.size() != 1 || input.front().size != first.extent) {
    input.clear();
    return {};
  }
  auto& a = input.front();
  auto& b = reads.front();
  auto sum = [&](int64_t x, int64_t y) { return std::min(first.extent, x + y); };
  AxisWindow output{first.extent, sum(a.before, b.before), sum(a.after, b.after)};
  a.before = sum(output.before, b.after);
  a.after = sum(output.after, b.before);
  return {output};
}

void track(Program& p, string_view name, Reuse& reuse, Table<size_t>& emitted, RegionMode mode, Packets& all) {
  if (!reuse.publisher.empty()) return;
  auto& loops = p.functions.at(reuse.function).body;
  auto fixed = reuse.fixed(p);
  std::vector<int64_t> counts;
  for (Node loop : loops) {
    if (!is(loop, Parallel, Scan)) return;
    auto size = fixedExtent(loop->args[1], fixed);
    // Vulkan guarantees at least 65535 groups on the first axis.
    if (size <= 0 || size > 65535LL * GROUP_SIZE) return;
    counts.push_back(size);
  }
  Table<Node> writers;
  Set<Node> inputs;
  for (auto& [key, _] : reuse.writers)
    if (Node a = writer(p, key, reuse)) writers[key] = a, inputs.add(a);
  if (writers.empty()) return;
  Window box;
  if (inputs.size() == 1 && mode != RegionMode::Whole)
    box = neighborhood(p, loops.front(), reuse, (*inputs.begin())->name, counts.front());
  for (auto& [key, a] : writers)
    for (Node n : walk(p.functions.at(key).body))
      if (n->op == Store && same(n->args[0], a) && axes(n->args[1]).size() != box.size()) box.clear();
  // The stage 31 size sweep measured cheaper whole commands through 32 groups
  // for simple one-dimensional work. Keep the zero-work path in both cases.
  const bool small = reuse.transient.empty() && mode == RegionMode::Automatic && loops.size() == 1 &&
                     counts.front() <= 32 * GROUP_SIZE &&
                     box.size() == 1 && box.front().size == counts.front() && reuse.inputs.size() == 1 &&
                     reuse.outputs.size() == 1 && p.arrays.at(*reuse.outputs.begin()).first->rank == 1 &&
                     !contains(loops.front(), Call, Builtin, For, While);
  if (small) box.clear();
  Reuse* last = nullptr;
  Window demand;
  if (!reuse.transient.empty()) {
    if (!reuse.outputs.has(reuse.transient) || writers.size() != 1) return;
    for (auto& [key, r] : p.reuse)
      if (r.transient == reuse.transient && r.inputs.has(r.transient)) last = &r;
    if (!last || !last->writers.has(name) || last->writers.has(writers.begin()->first)) return;
    demand = temporary(p, reuse, *last, box);
  }
  int64_t lanes = counts.front();
  for (auto axis : box) lanes /= axis.size;
  // Bound generated code per writer, independently of device descriptor limits.
  // Equal full counts share a packet. A local first launch needs its own.
  constexpr size_t budget = 8;
  Set<int64_t> sizes;
  for (size_t i = 0; i < counts.size(); ++i) {
    sizes.add(i == 0 && !box.empty() ? 0 : counts[i]);
    if (sizes.size() > budget) return;
  }
  auto fits = [&](string_view key) { return emitted[key] + sizes.size() + (last && demand != box) <= budget; };
  if (std::ranges::none_of(writers, [&](auto& item) { return fits(item.first); })) return;
  reuse.small = small;
  Packets packets;
  Table<Node, int64_t> full;
  for (auto size : counts) {
    const bool local = packets.empty() && !box.empty();
    Node packet = full.get(size);
    if (!packet) {
      packet = p.temporary("vgWork", Size{local ? 4 + 2 * int64_t(box.size()) : 4});
      packets[packet] = {size, local ? box : Window{}};
      if (!local) full[size] = packet;
    }
    reuse.packets.push_back(packet);
  }
  if (last) {
    Node packet = reuse.packets.front();
    if (demand != box) {
      packet = p.temporary("vgWork", Size{4 + 2 * int64_t(demand.size())});
      packets[packet] = {reuse.extent, demand};
    }
    last->packets.push_back(packet);
    last->publisher = writers.begin()->first;
    last->writers[name] = 2;
  } else if (counts.size() == 1 && writers.size() == 1) {
    auto publisher = writers.begin()->first;
    relay(p, name, publisher, packets, budget - emitted[publisher]);
  }
  for (auto& [packet, work] : packets) all[packet] = work;
  for (auto& [key, a] : writers) {
    if (!fits(key)) continue;  // Keep the ordinary full invalidation for this writer.
    emitted[key] += packets.size();
    instrument(p, p.functions.at(key).body.front(), a, lanes, packets);
    reuse.writers[key] = 2;
  }
}

// An interval, optionally relative to one coordinate of the output.
struct Offset {
  bool relative;
  int64_t lo, hi;
};

struct Relation {
  const Linear& defs;
  Node lane;
  int64_t count, stride, size;
  int budget = 1024;

  // Successive positive divisions of a nonnegative lane are equivalent
  // to division by their product. The outermost axis needs no remainder.
  bool coordinate(Node x) const {
    int64_t divisor = stride;
    if (is(x, Mod) && same(x->args[1], number(size))) x = defs.resolve(x->args[0]);
    else if (count / stride != size) return false;
    while (is(x, Div) && is(x->args[1], Literal)) {
      auto part = int64_t(constant(x->args[1]).number);
      if (part <= 0 || divisor % part) return false;
      divisor /= part;
      x = defs.resolve(x->args[0]);
    }
    return divisor == 1 && same(x, lane);
  }

  std::optional<Offset> bounds(Node x) {
    if (--budget < 0) return {};
    x = defs.resolve(x);
    if (coordinate(x)) return Offset{true, 0, 0};
    if (is(x, Literal)) {
      auto value = int64_t(constant(x).number);
      return Offset{false, value, value};
    }
    if (same(x, lane)) return Offset{false, 0, count - 1};
    if (!is(x, Add, Sub, Select, Mod, Mul)) return {};
    auto a = bounds(x->args[x->op == Select]), b = bounds(x->args.back());
    if (!a || !b) return {};
    auto [r, l, h] = *a;
    if (x->op == Select) {
      if (r != b->relative) return {};
      l = std::min(l, b->lo), h = std::max(h, b->hi);
    } else if (x->op == Mod) {
      if (l < 0 || b->relative || b->lo <= 0) return {};
      return Offset{false, 0, b->hi - 1};
    } else if (x->op == Mul) {
      if (r || b->relative || l < 0 || b->lo < 0) return {};
      l *= b->lo, h *= b->hi;
    } else if (x->op == Sub) {
      if (b->relative) return {};
      l -= b->hi, h -= b->lo;
    } else {
      if (r && b->relative) return {};
      r |= b->relative;
      l += b->lo, h += b->hi;
    }
    if (l < INT32_MIN || h + (r ? size - 1 : 0) > INT32_MAX) return {};
    return Offset{r, l, h};
  }
};

Window expansion(const Program& p, Node loop, Node input, int64_t count, Window box) {
  if (loop->op != Parallel || contains(loop, Barrier, Publish, Merge, Return, Assign)) return {};
  // A fixed map uses the compiler's lane variable instead of a source index.
  if (!(loop->name.empty() && loop->args[0]->op == Var) &&
      !(loop->name == "map" && same(loop->args[0], lane()))) return {};
  auto defs = linearForms(loop);
  Node lane = loop->args[0];
  bool used = false;
  auto include = [&](Node index) {
    auto coords = axes(index);
    if (coords.size() != box.size()) return false;
    int64_t stride = count;
    for (size_t k = 0; k < box.size(); ++k) {
      auto& axis = box[k];
      stride /= axis.size;
      auto delta = Relation{defs, lane, count, stride, axis.size}.bounds(coords[k]);
      if (!delta || !delta->relative) return false;
      // A read at i+d means that a write to x invalidates x-d.
      axis.before = std::max(axis.before, std::min(axis.size, delta->hi));
      axis.after = std::max(axis.after, std::min(axis.size, -delta->lo));
    }
    used = true;
    return true;
  };
  for (Node n : walk(loop->body)) {
    if (n->op == Store && !same(n->args[1], lane)) return {};
    if (n->op == Load && same(n->args[0], input) && !include(n->args[1])) return {};
    if (n->op != Call) continue;
    auto fn = p.functions.find(n->name);
    if (!fn || fn->params.size() != n->args.size()) return {};
    Table<Node, Node> actual;
    for (size_t k = 0; k < fn->params.size(); ++k) actual[fn->params[k]] = n->args[k];
    for (Node s : walk(fn->body)) {
      if (is(s, Call, Assign, Store)) return {};
      if (s->op != Load || !same(s->args[0], input)) continue;
      // No helper local may accidentally resolve to a caller's definition.
      for (Node x : walk(s->args[1]))
        if (x->op == Var && !actual.has(x)) return {};
      if (!include(substitute(s->args[1], actual))) return {};
    }
  }
  return used ? box : Window{};
}
Window neighborhood(const Program& p, Node loop, const Reuse& r, string_view key, int64_t count) {
  auto slot = r.slot(key);
  auto fixed = r.fixed(p);
  if (!fixed.has(slot)) return {};
  auto size = fixed.at(slot).second.number.value_or(0);
  if (size <= 0 || count % size) return {};
  Window box;
  for (auto n : p.shapes.get(key, {size})) box.push_back({n});
  return expansion(p, loop, var(fixed.at(slot).first, slot), count, std::move(box));
}
}

string_view reuseSetting() {
  auto mode = std::getenv("VG_REUSE");
  return mode ? mode : "";
}

Table<std::pair<int, int>> changeWindows(const Program& p) {
  Table<std::pair<int, int>> windows;
  if (p.results.empty() || reuseSetting() == "whole") return windows;
  // A checked launch and its unchecked alternatives share one argument layout.
  // Only the original batch determines which lanes can be skipped.
  for (auto& batch : p.plan) {
    if (!batch.tests.empty() || !batch.versions.empty() || !batch.owners.empty() || batch.turn || batch.schedule) continue;
    auto key = p.results.find(batch.function);
    if (!key || key->inputs.size() != 1 || key->outputs.size() != 1 || !key->shapes.empty()) continue;
    Node loop = p.functions.at(batch.function).body.front();
    // bindLengths may have replaced Length with a device count. For an
    // indirect launch the host has no lane count to pass to the shader.
    if (!loop->name.empty() || loop->args[1]->op != Length || contains(loop, Call)) continue;
    // vg_needed checks the bound and the predecessor before using this proof.
    constexpr int limit = INT32_MAX / 2;
    for (auto& [name, type, _] : batch.arrays)
      if (key->inputs.has(name)) {
        auto box = expansion(p, loop, var(type, name), limit, {{limit}});
        if (!box.empty()) windows[batch.function] = {box[0].before, box[0].after};
      }
  }
  return windows;
}

void regions(Program& program, RegionMode mode) {
  Table<size_t> emitted;
  // Analyze every binding against the original body. Only the final mapping
  // from command coordinates to lanes belongs to the shared computation.
  Packets all;
  for (auto& [name, reuse] : program.reuse) track(program, name, reuse, emitted, mode, all);
  for (auto& [_, r] : program.reuse) {
    if (r.packets.empty()) continue;
    auto& work = all.at(r.packets.front());
    std::vector<int64_t> dims;
    int64_t lanes = work.count;
    for (auto axis : work.box) dims.push_back(axis.size), lanes /= axis.size;
    if (work.box.size() == 1) r.before = work.box.front().before, r.after = work.box.front().after;
    if (bindRegion(program, r, dims, lanes))
      remap(program.functions.at(r.function).body.front(), r, work.box, lanes);
  }
  // A full consumer must never read a partially reconstructed temporary,
  // even if another binding chose an incompatible command interface.
  for (auto& [_, r] : program.reuse)
    if (!r.transient.empty() && r.inputs.has(r.transient) && r.packets.empty())
      for (auto& [key, parent] : program.reuse)
        if (parent.transient == r.transient && parent.outputs.has(r.transient))
          for (auto& [writer, kind] : parent.writers) kind = 0;
}
}
