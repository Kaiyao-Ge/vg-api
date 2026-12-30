#include "collectives.hpp"

#include <functional>

#include "streams.hpp"

namespace vg {
bool integerSum(Node loop) {
  return is(loop, Reduce, Scan) && loop->name == "sum" && loop->body.back()->args.back()->type == I32;
}

string_view definition(Node loop) { return loop->op == Scan ? "vgScan" : "vgSum"; }

Node serial(const Program& program, Node loop) {
  Node index = loop->args[0], count = loop->args[1];
  auto last = loop->body.back()->args;
  auto& fn = program.library.at(definition(loop));
  Node source = fn.params.at(0), out = fn.params.at(1), region = fn.body.at(0);
  Node iteration = *std::ranges::find_if(region->body, [](Node s) { return s->op == For; });
  Node cursor = iteration->args[0]->args[0];
  Table<Node, Node> lane, bindings;
  lane[index] = cursor;
  auto before = each(loop->body.drop(1), [&](Node s) { return substitute(s, lane); });
  bindings[out] = last[0];
  bindings[make(Length, I32, {source})] = count;
  bindings[make(Load, I32, {source, cursor})] = substitute(last[2], lane);
  // A serial reduction has one physical lane but visits N logical items.
  Node position = make(Assign, {make(BuiltinVar, I32, {}, "vgIteration"), cursor});
  iteration = replace(iteration, {.body = Nodes{position} + (Nodes(before) + iteration->body)});
  auto body = each(region->body, [&](Node s) { return substitute(s->op == For ? iteration : s, bindings); });
  return make(Parallel, loop->args, "serial", body, loop->site);
}

namespace {
using Partial = std::function<Node(Type kind, int64_t size)>;

// Scan the complete blocks' last elements into upper, then add them to the next blocks.
std::pair<Node, Node> carryPasses(Node index, Node lower, Node upper) {
  const Type kind = lower->type->element;
  Node width = number(GROUP_SIZE);
  Node end = make(Add, I32, {make(Mul, I32, {index, width}), number(GROUP_SIZE - 1)});
  Node total = make(Load, kind, {lower, end});
  Node carry = make(Scan, {index, make(Length, I32, {upper})}, "sum", {make(Store, {upper, index, total})});

  Node previous = make(Sub, I32, {make(Div, I32, {index, width}), number(1)});
  Node value = make(Add, kind, {make(Load, kind, {lower, index}), make(Load, kind, {upper, previous})});
  Node store = make(Store, {lower, index, value});
  Node guard = make(If, {make(GreaterEqual, BOOL, {index, width})}, {}, {store});
  return {carry, make(Parallel, {index, make(Length, I32, {lower})}, "offsets", {guard})};
}

// Scan each block, then nest the carry passes until one block remains.
std::vector<Node> scanPasses(Node loop, int64_t size, const Partial& partial) {
  if (size <= GROUP_SIZE) return {loop};
  Node to = loop->body.back()->args[0];
  // The last block has no successor, so its sum never needs to be read.
  const int64_t count = (size - 1) / GROUP_SIZE;
  auto [carry, add] = carryPasses(loop->args[0], to, partial(to->type, count));
  return Nodes{loop} + (Nodes(scanPasses(carry, count, partial)) + Nodes{add});
}
}

void splitCollectives(Program& program, bool reference) {
  // Reuse partial arrays by type and extent. The scheduler tracks each use.
  std::vector<std::tuple<Type, int64_t, Node>> partials;
  Partial partial = [&](Type kind, int64_t size) {
    for (auto& [k, n, array] : partials)
      if (k == kind && n == size) return array;
    Node array = program.temporary(text("vgPartial", partials.size()), Size{size}, kind);
    partials.push_back({kind, size, array});
    return array;
  };

  auto passes = [&](Node loop, const Table<Array>& fixed) -> std::vector<Node> {
    if (!is(loop, Reduce, Scan) || (reference && integerSum(loop))) return {loop};
    Node index = loop->args[0], count = loop->args[1];
    auto known = count->op == Length ? fixed.find(count->args[0]->name) : nullptr;
    const int64_t size = known ? known->second.number.value() : 0;
    Node to = loop->body.back()->args[0], value = loop->body.back()->args[2];
    if (loop->op == Scan) {
      if (known) return scanPasses(loop, size, partial);
      // The host repeats both passes over as many levels as the length needs.
      Node lower = program.temporary("vgLower", {}, to->type), upper = program.temporary("vgUpper", {}, to->type);
      program.levels[lower->name] = to, program.levels[upper->name] = to;
      auto [carry, add] = carryPasses(index, lower, upper);
      return {loop, carry, add};
    }
    // Only the Vulkan reduction writes one partial per workgroup.
    Node group = make(BuiltinVar, I32, {}, "vgGroup"), store = make(Store, {to, group, value});
    auto before = loop->body.drop(1);
    loop = replace(loop, {.body = before + Nodes{store}});
    if (known && size <= GROUP_SIZE) return {loop};
    // Without a known length this binding can target the scalar directly for a single group.
    Node part = known ? partial(to->type, std::min<int64_t>(GROUP_SIZE, (size + GROUP_SIZE - 1) / GROUP_SIZE))
                      : replace(partial(to->type, GROUP_SIZE), {.op = Partials, .args = {{to}}});
    Node first = replace(store, {.args = {{part, group, value}}});
    Node load = make(Load, part->type->element, {part, index});
    Node last = replace(store, {.args = {{to, group, load}}});
    return {replace(loop, {.body = before + Nodes{first}}),
            replace(loop, {.args = {{index, make(Length, I32, {part})}}, .body = {{last}}})};
  };

  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    auto fixed = program.fixed(name);
    // The same scan tree works for every binding if the source has just
    // one possible extent. A published prefix can be shorter than its room.
    if (!reference) {
      auto live = program.live(name);
      for (Node param : fn.params) {
        if (!param->type->array() || live.has(param->name)) continue;
        auto sizes = program.capacities.find({name, param->name});
        if (sizes && sizes->size() == 1 && sizes->begin()->value_or(0) > 0)
          fixed[param->name] = {param->type, {*sizes->begin()}};
      }
    }
    std::vector<Node> body;
    for (Node loop : fn.body)
      for (Node stage : passes(loop, fixed)) body.push_back(stage);
    fn.body = body;
  }
}
}
