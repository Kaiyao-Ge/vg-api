#include "reuse.hpp"

#include "access.hpp"
#include "streams.hpp"

namespace vg {
namespace {
// A result key describes observations, not where the buffers happen to live.
// A check that succeeded on identical inputs cannot start failing on a hit.
// Host prologues still run before querying, including on a zero-length launch.
bool complete(const Program& p, string_view name, ResultInputs& r) {
  auto& fn = p.functions.at(name);
  if (fn.body.size() != 1 || !is(fn.body.front(), Parallel)) return false;
  Node loop = fn.body.front(), count = loop->args[1];
  if (!is(count, Length) || !is(count->args[0], Var) || loop->args.size() != 2) return false;
  r.domain = count->args[0]->name;
  for (Node s : p.entering.get(name))
    if (!is(s, Fits)) return false;
  Table<Type> arrays;
  for (Node param : fn.params) {
    if (param->type->array()) arrays[param->name] = param->type;
    else if (among(param->type, I32, BOOL, F32)) r.scalars.add(param->name);
    else return false;
  }
  auto access = inspect(loop, p.functions);
  if (access.ordered) return false;
  auto safe = [&](Nodes body) {
    for (Node n : walk(body)) {
      if (is(n, Merge, Share, Publish, Barrier, Sample, Discard, CheckedCount) || n->type->image())
        return false;
      if (p.target == "native" && n->type == F32) return false;
      if (n->op == Global || (n->op == Var && p.values.has(n->name))) {
        if (!p.values.has(n->name) || !among(n->type, I32, BOOL, F32)) return false;
        r.scalars.add(n->name);
      }
      if (is(n, Axis, Capacity)) return false;
    }
    return true;
  };
  if (contains(loop, Return) || !safe(fn.body)) return false;
  for (auto& [_, helper] : helpers(p, fn.body))
    if (helper.external || !safe(helper.body)) return false;
  for (auto& [key, mode] : access.uses) {
    if (r.scalars.has(key) && mode == "read") continue;
    Type a = arrays.get(key);
    if (!a && p.arrays.has(key)) a = p.arrays.at(key).first;
    if (!a || a->name != "Array" || a->rank != 1 || p.countOnly.has(key)) return false;
    if (mode == "write" && overwrites(loop, var(a, key))) r.outputs.add(key);
    else if (mode == "read") r.inputs.add(key);
    else if (mode == "size") r.shapes.add(key);
    else return false;
  }
  return !r.outputs.empty() && !r.inputs.empty();
}
}

void resultInputs(Program& p) {
  // Static bindings can additionally carry a GPU invalidation command. Do
  // not maintain a second history for the same call.
  Set<> deviceScalars;
  for (Node to : scalarOutputs(p)) deviceScalars.add(to->name);
  Set<> linked;
  for (auto& [_, r] : p.reuse) {
    if (r.actual.empty() || !r.writers.empty() || !r.transient.empty()) linked.add(r.function);
    for (auto& [writer, _] : r.writers)
      if (auto source = p.reuse.find(writer)) linked.add(source->function);
  }
  for (auto& [name, fn] : p.functions) {
    if (!fn.entry() || linked.has(name) || (!p.reuseRejected.has(name) && !p.reuse.has(name))) continue;
    ResultInputs key;
    if (!complete(p, name, key)) continue;
    if (std::ranges::any_of(key.scalars, [&](auto s) { return deviceScalars.has(s); })) continue;
    p.results[name] = std::move(key);
  }
  std::erase_if(p.reuse.rows, [&](auto& item) {
    if (!p.results.has(item.second.function)) return false;
    p.axes.erase(item.second.state->name);
    return true;
  });
}

// Identify a private, fully overwritten link between two ordinary calls.
// Nothing is hoisted: the original local allocation and its release stay
// in the CPU function. Only the edge and its extent survive in the proof.
void localResults(Program& p, const Table<std::vector<Table<string_view>>>& bindings,
                  const Table<string_view>& unknown) {
  Table<int> calls;
  for (auto& [name, fn] : p.functions)
    if (fn.stage == "cpu")
      for (Node n : walk(fn.body))
        if (n->op == Call) ++calls[n->name];

  for (auto& [owner, scopes] : bindings) {
    auto& fn = p.functions.at(owner);
    if (fn.stage != "cpu") continue;
    Set<const Op*> scratch;
    // A private edge has exactly one producer and one consumer. Observing
    // it, even once, requires its entire value. Keep that case ordinary.
    auto pair = [&](Node let, Node left, Node right) {
      if (!is(let, Let) || let->args.size() != 2 || !is(let->args[1], Allocate) ||
          let->args[1]->args.size() != 1 || !is(left, Call) || !is(right, Call)) return;
      Node tmp = let->args[0], count = let->args[1]->args[0];
      if (tmp->type->name != "Array" || tmp->type->rank != 1) return;
      int uses = 0;
      for (Node n : walk(fn.body)) if (same(n, tmp)) ++uses;
      if (uses != 3) return;
      auto pure = [&](Node call) {
        ResultInputs key;
        return p.reuseRejected.has(call->name) && calls.at(call->name) == (left->name == right->name ? 2 : 1) &&
               call->args.size() == 2 && complete(p, call->name, key) && key.scalars.empty() &&
               key.inputs.size() == 1 && key.outputs.size() == 1 && key.shapes.empty();
      };
      if (!pure(left) || !pure(right)) return;
      std::vector<Reuse> steps;
      Set<> sources, destinations;
      for (auto& scope : scopes) {
        auto slot = [&](Node a) { return scope.get(a->name, a->name); };
        auto edge = fresh(p.reserved, "vgLocal");
        auto stage = [&](Node call, bool first, Reuse& r) {
          auto& step = p.functions.at(call->name);
          r.function = call->name;
          r.transient = edge;
          auto access = p.effects(step.body.front());
          for (size_t i = 0; i < 2; ++i) {
            Node a = call->args[i];
            auto formal = step.params[i]->name;
            bool local = same(a, tmp), output = access.get(formal) == "write";
            if (!is(a, Var) || (!output && access.get(formal) != "read") || local != (first == output)) return false;
            auto object = local ? edge : slot(a);
            if (!local) {
              auto array = p.arrays.find(object);
              if (!array || !p.declarations.has(object) || unknown.has(object) ||
                  p.capacities.has({{}, object}) || !p.fixed(call->name).has(object)) return false;
              r.extent = array->second.number.value_or(0);
            }
            r.actual[formal] = object;
            (output ? r.outputs : r.inputs).add(object);
          }
          return r.extent > 0 && r.inputs.size() == 1 && r.outputs.size() == 1;
        };
        Reuse a, b;
        if (!stage(left, true, a) || !stage(right, false, b) || a.extent != b.extent) return;
        auto src = *a.inputs.begin(), dst = *b.outputs.begin();
        // Each call must select one binding using just its surviving endpoint.
        if (src == dst || !sources.add(src) || !destinations.add(dst)) return;
        if (count->op == Literal) {
          if (fixedExtent(count, {}) != a.extent) return;
        } else if (count->op != Length || !is(count->args[0], Var) ||
                   !among(slot(count->args[0]), src, dst)) return;
        // Outside writes to the retained value invalidate both calls.
        a.outputs.add(dst);
        steps.push_back(std::move(a));
        steps.push_back(std::move(b));
      }
      for (auto& step : steps) appendReuse(p, std::move(step));
      scratch.add(let.at);
    };
    auto visit = [&](auto& visit, Nodes body) -> void {
      for (size_t i = 2; i < body.size(); ++i) pair(body[i-2], body[i-1], body[i]);
      for (Node s : body) if (!s->body.empty()) visit(visit, s->body);
    };
    visit(visit, fn.body);
    if (scratch.empty()) continue;
    // Every observed element is defined before its first read, also on
    // a clipped dispatch. Clearing the rest would cost a full array write.
    auto mark = [&](auto& mark, Node n) -> Node {
      if (scratch.has(n.at)) {
        Node init = n->args[1];
        return allocation(n->args[0], Size{.node = init->args[0]}, false, init->site);
      }
      return rebuilt(n, [&](Node child) { return mark(mark, child); });
    };
    fn.body = each(fn.body, [&](Node n) { return mark(mark, n); });
  }
}
}
