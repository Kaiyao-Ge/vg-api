#include "host.hpp"

#include "flow.hpp"
#include "streams.hpp"

namespace vg {
std::optional<Traversal> continuous(Node loop) {
  Node init = loop->args[0], test = loop->args[1], step = loop->args[2];
  if (init->op != Let || test->op != Less || step->op != Assign || loop->body.size() != 1) return {};
  Node i = init->args[0], start = init->args[1], end = test->args[1];
  if (i->type != I32 || !same(test->args[0], i) || !same(step->args[0], i) || same(end, i) ||
      !same(step->args[1], make(Add, I32, {i, number(1)})) || !is(start, Var, Literal, Global) ||
      !is(end, Var, Literal, Global, Length))
    return {};

  Node s = loop->body[0];
  // A compound assignment binds its index once before reading the old value.
  if (s->op == Sequence && s->body.size() == 1 && s->body[0]->op == Let && same(s->body[0]->args[1], i)) {
    Table<Node, Node> temporary;
    temporary[s->body[0]->args[0]] = i;
    s = substitute(s->args[0], temporary);
  }
  if (!is(s, Assign, Let, Store, Call)) return {};
  if (is(s, Assign, Let) && (same(s->args[0], i) || same(s->args[0], end) || s->args[0]->type->resource())) return {};
  Table<Node, Node> loads;
  auto item = [](Type type) { return make(BuiltinVar, type, {}, "vgItem"); };
  for (Node n : walk(s)) {
    if ((n->op == Call && n->name != "print") || n->name == "nextFrame") return {};
    if (is(n, Sequence, Select, Word, Snapshot, Length, Allocate, Pack)) return {};
    if (n->op == Load) {
      Node a = n->args[0];
      if (!same(n->args[1], i) || a->op != Var || !among(a->type->element, I32, F32)) return {};
      loads[n] = item(n->type);
    }
  }
  if (loads.empty() && s->op == Store && same(s->args[1], i))
    if (Node a = s->args[0]; a->op == Var && among(a->type->element, I32, F32))
      loads[make(Load, a->type->element, s->args.first(2))] = item(a->type->element);
  // Unconditional writes already coalesce in ArrayStore.
  if (loads.size() != 1) return {};
  auto [load, element] = *loads.begin();
  Node array = load->args[0];
  if (end->op == Length && !same(end->args[0], array)) return {};
  Node body = substitute(s, loads);
  if (s->op == Store) {
    if (!s->name.empty() || !same(s->args.first(2), load->args)) return {};
    body = make(Assign, {element, body->args[2]});
  }
  return Traversal{array, i, start, end, s->op == Store, body};
}

Uses arrayUses(const Program& program) {
  Flow flow = follow(program.source, program.exports);
  auto keys = [flow = std::move(flow)](std::optional<string_view> fn, string_view name) {
    return reach(flow.sources, flow.variables(fn, name));
  };
  Set<Variable> gpu, host, merged;
  auto update = [&](Set<Variable>& set, string_view fn, string_view array) {
    for (auto& key : keys(fn, array)) set.add(key);
  };
  for (auto& batch : program.plan) {
    for (auto& [name, type, mode] : batch.arrays)
      if (mode != "size") update(gpu, batch.function, name);
    for (Node n : walk(batch.loops[0]))
      if (n->op == Merge) update(merged, batch.function, n->args[0]->name);
  }
  for (auto& [name, fn] : program.functions) {
    if (fn.external)
      for (size_t i = 0; i < fn.params.size(); ++i)
        if (!(*fn.external)[i].empty()) update(host, name, fn.params[i]->name);
    for (Node n : walk(fn.stage == "cpu" ? program.steps(name) : program.entering.get(name))) {
      if (is(n, Load, Store, Word)) update(host, name, n->args[0]->name);
      if (n->op == Slice) update(gpu, name, resourceName(n));
      if (n->op == Reshape) update(gpu, name, n->args[0]->name);  // Its elements continue under another shape.
      if (n->op == Build) {
        for (Node a : n->args) update(gpu, name, a->name);
        for (Node a : n->args.skip(1)) update(host, name, a->name);  // The indices are checked once.
      }
    }
  }
  return [=](std::optional<string_view> fn, string_view name) -> string_view {
    auto objects = keys(fn, name);
    auto in = [](const Set<Variable>& set) { return [&](const Variable& key) { return set.has(key); }; };
    if (std::ranges::any_of(objects, in(merged))) return "Gpu";  // Every atomic on mapped memory would cross the bus.
    if (!std::ranges::all_of(objects, in(gpu))) return "Host";
    return std::ranges::any_of(objects, in(host)) ? "Shared" : "Gpu";
  };
}

Node localUses(Node node, string_view function, const Uses& use) {
  if (node->op == Let && node->args[0]->type->name == "Array" && node->args[1]->op == Allocate) {
    Node to = node->args[0], value = node->args[1];
    if (value->args.size() > size_t(to->type->rank)) return node;  // Already proved private scratch.
    Node hint = make(BuiltinVar, VOID, {}, text("ArrayUse::", use(function, to->name)));
    return replace(node, {.args = {{to, replace(value, {.args = value->args + Nodes{hint}})}}});
  }
  if (node->body.empty()) return node;
  return replace(node, {.body = each(node->body, [&](Node s) { return localUses(s, function, use); })});
}
}
