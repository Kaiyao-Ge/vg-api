#include "shapes.hpp"

namespace vg {
Node lane() { return make(BuiltinVar, I32, {}, "vgIndex"); }

std::vector<Node> axes(Node x) {
  return is(x, Index, Range) ? std::vector(x->args.begin(), x->args.end()) : std::vector{x};
}

Node shape(Node array) {
  if (array->type->rank == 1) return make(Length, I32, {array});
  std::vector<Node> sides;
  for (int k = 0; k < array->type->rank; ++k) sides.push_back(make(Axis, I32, {array}, show(k)));
  return make(Range, I32, sides);
}

Node hidden(Program& program, Node value) {
  for (auto& [name, known] : program.axes)
    if (same(known, value)) return make(Global, I32, {}, name);
  auto name = program.temporary("vgAxis", {}, I32)->name;
  program.axes[name] = value;
  return make(Global, I32, {}, name);
}

Node flatten(Program& program, Node node, Nodes params, const Table<Node>& sources) {
  Node index = node->args.empty() ? node : node->args[0];
  std::vector<Node> counts;

  auto extent = [&](Node a, int k) {
    if (auto source = sources.find(a->name)) a = *source;
    auto sides = program.shapes.find(a->name);
    if (!has(params, a) && sides && !program.capacities.has({{}, a->name})) return number(sides->at(k));
    return hidden(program, make(Axis, I32, {a}, show(k)));
  };
  auto visit = [&](auto& visit, Node n) -> Node {
    auto change = [&](Node x) { return visit(visit, x); };
    if (n->op == Axis) return extent(n->args[0], n->name[0] - '0');
    if (n->op == Length && n->args[0]->type->image()) {
      Node size = extent(n->args[0], 0);
      for (int k = 1; k < n->args[0]->type->rank; ++k) size = make(Mul, I32, {size, extent(n->args[0], k)});
      return size;
    }
    if (n->args.empty() && n->body.empty()) return n;
    // The other arguments are host tests that select a shader. Only Vulkan has more than one per launch.
    if (n->op == Valid && program.target != "vulkan") n = replace(n, {.args = n->args.first(2)});
    auto args = each(n->args, change);
    if (is(n, Load, Store, Reserve, Owned) && n->args[1]->op == Index && !n->args[0]->type->image()) {
      auto at = axes(args[1]);
      std::vector<Node> sizes;
      for (size_t k = 0; k < at.size(); ++k) sizes.push_back(extent(n->args[0], int(k)));
      Node address = at[0];
      if (same(n->args[1], index) && same(sizes, counts)) address = lane();
      else
        for (size_t k = 1; k < at.size(); ++k) address = make(Add, I32, {make(Mul, I32, {address, sizes[k]}), at[k]});
      args[1] = address;
    }
    return replace(n, {.args = args, .body = each(n->body, change)});
  };

  if (index->op != Index) return visit(visit, node);
  // The body may overwrite an element that a count is loaded from, so the count is read before the launch.
  for (Node n : axes(node->args[1])) counts.push_back(contains(n, Load) ? hidden(program, n) : visit(visit, n));
  std::vector<Node> prefix;
  Node rest = lane();
  for (size_t k = counts.size(); --k;) {
    Node outer = program.temporary("vgRow", {}, I32);
    Node inner = make(Sub, I32, {rest, make(Mul, I32, {outer, counts[k]})});
    prefix.push_back(make(Let, {outer, make(Div, I32, {rest, counts[k]})}));
    prefix.push_back(make(Let, {index->args[k], inner}));
    rest = outer;
  }
  prefix.push_back(make(Let, {index->args[0], rest}));
  node = visit(visit, node);
  return replace(node, {.args = {{replace(index, {.body = prefix}), replace(node->args[1], {.args = counts})}}});
}

Node unfold(Node loop) {
  Node index = loop->args[0];
  if (index->op != Index) return loop;
  return replace(loop, {.args = Nodes{lane()} + loop->args.skip(1), .body = index->body + loop->body});
}
}
