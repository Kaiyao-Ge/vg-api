#include "flow.hpp"

namespace vg {
std::vector<Edge> streamEdges(Nodes steps) {
  std::vector<Edge> result(steps.size());
  Table<int, Node> current;
  for (size_t i = 0; i < steps.size(); ++i) {
    if (!steps[i]) continue;
    Set<Node> sources;
    for (Node source : steps[i]->args.skip(1).drop(1))
      if (sources.add(source)) result[i].inputs.push_back({source, current.get(source)});
    Node to = steps[i]->args[0];
    result[i].output = {to, current[to] = int(i) + 1};
  }
  return result;
}

Variable Flow::variable(std::optional<string_view> function, string_view name) const {
  if (Variable local{function, name}; own.has(local)) return local;
  return {{}, name};
}
std::vector<Variable> Flow::variables(std::optional<string_view> function, string_view name) const {
  return reach(borrowed, std::vector{variable(function, name)});
}

Flow follow(const Table<Function>& functions, const Set<>& exports) {
  Flow flow;
  Edges calls;
  std::vector<Variable> parts;
  for (auto& [name, fn] : functions)
    for (Node p : fn.params) flow.own.add({name, p->name});

  // A table may escape through assignments and returns. A column of a given record
  // type conservatively includes all its rows, not a fixed-size sample row.
  auto column = [&](Node cell) {
    Variable key{{}, text("@column.", cell->args[0]->type->element->name, ".", cell->args[2]->name)};
    flow.sizes[key].add(std::nullopt);
    return key;
  };
  // One of the values of this expression may become the value of `to`.
  auto give = [&](auto& give, const Variable& to, Node expr, string_view owner, bool argument = false) -> void {
    auto taken = [&](Node from) {
      Variable own{owner, {}, expr};
      give(give, own, from, owner);
      flow.limits[to].add(own);
    };
    if (expr->op == Sequence) {
      give(give, to, expr->args[0], owner, argument);
    } else if (expr->op == Select) {
      for (Node arm : expr->args.skip(1)) give(give, to, arm, owner, argument);
    } else if (is(expr, Var, ObjectField)) {
      auto from = expr->op == Var ? flow.variable(owner, expr->name) : column(expr);
      flow.sources[to].add(from);
      if (argument) calls[from].add(to);
    } else if (expr->op == Slice) {
      if (argument) parts.push_back(to);
      flow.sizes[to].add(std::nullopt);
    } else if (expr->op == Call && functions.has(expr->name)) {
      flow.sources[to].add({expr->name, {}});
    } else if (expr->op == Allocate) {
      Nodes shape = expr->args.first(expr->type->rank);
      if (std::ranges::all_of(shape, [](Node n) { return n->op == Literal; })) {
        int64_t size = 1;
        for (Node n : shape) size *= integer(n);
        flow.sizes[to].add(size);
      } else if (is(shape[0], Capacity, Length) && shape.size() == 1) {
        taken(shape[0]->args[0]);
      } else {
        flow.sizes[to].add(std::nullopt);
      }
    } else if (expr->op == Reshape) {
      taken(expr->args[0]);
    } else if (expr->op != Slot) {  // Its value comes later.
      flow.sizes[to].add(std::nullopt);
    }
  };

  for (auto& [owner, fn] : functions) {
    if (fn.stage != "cpu") continue;
    auto nodes = walk(fn.body);
    for (Node n : nodes)
      if (n->op == Let) flow.own.add({owner, n->args[0]->name});
    for (Node n : nodes) {
      if (is(n, Let, Assign) && n->args[0]->type->array() && is(n->args[0], Var, ObjectField)) {
        auto a = n->args[0];
        give(give, a->op == Var ? flow.variable(owner, a->name) : column(a), n->args[1], owner);
      } else if (n->op == Return && !n->args.empty() && n->args[0]->type->array()) {
        give(give, {owner, {}}, n->args[0], owner);
      } else if (n->op == Call && functions.has(n->name)) {
        auto& callee = functions.at(n->name);
        for (size_t i = 0; i < callee.params.size(); ++i) {
          Node p = callee.params[i], a = n->args[i];
          Variable param{n->name, p->name};
          // A fixed prefix borrows elements, never the parent's length or allocation.
          if (callee.writable.has(p->name) && is(a, Var, ObjectField)) {
            auto from = a->op == Var ? flow.variable(owner, a->name) : column(a);
            flow.borrowed[param].add(from);
            calls[from].add(param);
          } else if (p->type->array()) give(give, param, a, owner, true);
        }
      }
    }
  }
  for (auto& k : reach(calls, std::move(parts))) flow.projected.add(k);
  for (auto name : exports)
    for (Node p : functions.at(name).params) flow.sizes[{name, p->name}].add(std::nullopt);
  // What a function assigns to a writable parameter reaches the variable of the caller.
  auto spread = [&](auto& table) {
    for (auto& [key, _] : flow.borrowed)
      if (auto found = table.find(key)) {
        auto given = *found;
        for (auto& k : reach(flow.borrowed, std::vector{key})) table[k].add(given);
      }
  };
  spread(flow.sources), spread(flow.sizes), spread(flow.limits);
  for (auto& [key, found] : flow.borrowed) flow.sources[key].add(found);
  return flow;
}
}
