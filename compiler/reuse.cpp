#include "reuse.hpp"

#include "access.hpp"
#include "streams.hpp"

namespace vg {
int64_t fixedExtent(Node count, const Table<Array>& fixed) {
  if (count->op == Literal && count->type == I32) return integer(count);
  auto a = count->op == Length ? fixed.find(count->args[0]->name) : nullptr;
  return a ? a->second.number.value_or(0) : 0;
}

namespace {
// Only entries that can run again. Count a loop body twice and stop expanding each callee at two calls.
void visits(const Program& p, Table<int>& calls, string_view name) {
  if (calls[name] >= 2) return;
  ++calls[name];
  auto& fn = p.functions.at(name);
  if (fn.stage != "cpu") return;
  auto visit = [&](auto& visit, Node n) -> void {
    if (n->op == Call && p.functions.has(n->name)) visits(p, calls, n->name);
    for (Node a : n->args) visit(visit, a);
    for (Node s : n->body) visit(visit, s);
    if (is(n, For, While))
      for (Node s : walk(n))
        if (s->op == Call && p.functions.has(s->name)) visits(p, calls, s->name);
  };
  for (Node s : fn.body) visit(visit, s);
}

using Slots = Table<string_view>;

// Visit a CPU body once per distinct resource environment, irrespective of
// how many paths reach it. Only names flow through a call. The actual
// arguments, including snapshots and effectful expressions, stay in the IR.
struct Conditions {
  Table<string_view> unknown;
  Table<std::vector<Node>> calls;
  Table<std::vector<Slots>> bindings;
  Table<Set<>> borrowed;
  bool exhausted = false;

  explicit Conditions(const Program& p) {
    for (Node to : scalarOutputs(p))
      if (to->op == Global) unknown.add(to->name, "global scalar can change");
    std::deque<std::pair<string_view, Slots>> pending;
    pending.emplace_back("main", Slots{});
    size_t work = 0;
    while (!pending.empty()) {
      auto [name, scope] = std::move(pending.front());
      pending.pop_front();
      auto& seen = bindings[name];
      if (std::ranges::any_of(seen, [&](const Slots& other) { return other.rows == scope.rows; })) continue;
      seen.push_back(scope);
      auto& fn = p.functions.at(name);
      if (fn.entry()) continue;
      auto slot = [&](Node a) { return scope.get(a->name, a->name); };
      for (Node n : walk(p.steps(name))) {
        // A recursive permutation of parameters can have exponentially
        // many environments. Never use an incomplete set of writer facts.
        if (++work > 262144) {
          exhausted = true;
          return;
        }
        if (n->op == Slice) {
          auto root = resourceName(n);
          unknown.add(scope.get(root, root), "array has a projected binding");
        }
        if (is(n, Assign, Reshape, Clear)) {
          Node to = assignedVariable(n);
          if (to->op == Global) unknown.add(to->name, "global scalar can change");
          if (to->type->array()) unknown.add(slot(to), "array can be rebound, reshaped or cleared");
        }
        if (n->op == Store && scope.has(n->args[0]->name))
          unknown.add(slot(n->args[0]), "external call or writable borrow");
        auto callee = n->op == Call ? p.functions.find(n->name) : nullptr;
        if (!callee) continue;
        Slots actual;
        for (size_t i = 0; i < n->args.size(); ++i) {
          Node a = n->args[i], param = callee->params[i];
          const bool write = callee->writable.has(param->name);
          if (param->type->resource()) {
            auto key = slot(a);
            bool known = a->op == Var && p.arrays.has(key) && p.declarations.has(key);
            actual[param->name] = known ? key : string_view{};
            if (known && write && callee->entry()) borrowed[n->name].add(key);
            if (known && !callee->external) continue;
          }
          if ((a->type->array() && callee->external) || write)
            for (Node v : walk(a))
              if (v->type->array() || v->op == Global)
                unknown.add(slot(v), "external call or writable borrow");
        }
        if (callee->entry()) calls[n->name].push_back(n);
        if (!callee->external) pending.emplace_back(n->name, std::move(actual));
      }
    }
  }
};

string_view coverage(const Program& p, Nodes body, const Table<Array>& fixed, const Table<string_view>& unknown,
                     Reuse& result) {
  // A later loop may read an earlier output of this entry. A read before its first write would instead
  // depend on the result of the previous call, so that array cannot be an output of a reusable entry.
  Set<> scratch;
  for (Node loop : body) {
    if (!is(loop, Parallel, Scan)) return "requires a parallel loop or scan";
    const auto size = fixedExtent(loop->args[1], fixed);
    if (size <= 0) return "iteration count is not fixed and positive";
    auto access = inspect(loop, p.functions);
    if (access.ordered) return "ordered effects";
    for (auto& [slot, mode] : access.uses) {
      auto key = result.actual.get(slot, slot);
      if (auto reason = unknown.find(key)) return text(key, ": ", *reason);
      if (mode == "read" && p.values.has(key) && p.values.at(key)->type == I32) continue;
      auto a = p.arrays.find(key);
      if (!a || p.countOnly.has(key) || !a->second.number) return text("no fixed storage for ", key);
      if (mode == "write") {
        if (result.inputs.has(key) || !result.outputs.add(key)) return text("overlapping uses of ", key);
        // The stream library's stable scatter publishes a new prefix. All other outputs must fill every slot.
        if (loop->name == "compact" && contains(loop, Publish)) continue;
        if (!fixed.has(slot) || a->second.number != size ||
            (loop->op != Scan && !overwrites(loop, var(a->first, slot))))
          return text("cannot prove a complete overwrite of ", key);
        // Only lowerStreams adds scan targets without a source declaration. Every nonempty
        // update reruns the full scan before the scatter, even after a local candidate update.
        if (loop->op == Scan && p.names.has(key) && !p.declarations.has(key)) scratch.add(key);
      } else if (writes(mode)) return text("reads and writes ", key);
      else if (!fixed.has(slot)) return text("variable length of ", key);
      else if (mode == "read" && !result.outputs.has(key)) result.inputs.add(key);
    }
  }
  for (auto key : scratch) result.outputs.erase(key);
  if (result.inputs.empty()) return "no array input";
  if (result.outputs.empty()) return "no array output";
  return {};
}

string_view candidate(const Program& p, string_view name, const Conditions& facts, Reuse& result) {
  auto& fn = p.functions.at(name);
  for (size_t i = 0; i < fn.params.size(); ++i) {
    Node param = fn.params[i];
    if (param->type->name == "Array") {
      auto key = result.actual.at(param->name);
      if (key.empty() || p.capacities.has({{}, key})) return text("dynamic binding of ", param->name);
      continue;
    }
    if (!among(param->type, I32, F32, BOOL)) return text("requires a constant scalar argument for ", param->name);
    auto& calls = facts.calls.at(name);
    Node first = calls.front()->args[i], value = first;
    while (is(value, Cast, Neg)) value = value->args[0];
    bool fixed = value->op == Literal ||
                 (value->op == Global && value->type == I32 && !facts.unknown.has(value->name));
    if (!fixed || !std::ranges::all_of(calls, [&](Node call) { return same(first, call->args[i]); }))
      return text("argument ", param->name, " is not the same constant at every call");
  }
  for (Node s : p.entering.get(name))
    if (s->op != Fits) return "entry has additional host operations";
  auto fixed = result.fixed(p);
  auto check = [&](Nodes roots) -> string_view {
    for (Node n : walk(roots)) {
      if (n->op == Global || (n->op == Var && p.values.has(n->name))) {
        if (auto reason = facts.unknown.find(n->name)) return text(n->name, ": ", *reason);
        if (n->type != I32 || !p.values.has(n->name)) return text("unsupported capture ", n->name);
      }
      if (is(n, Merge, Share, Sample)) return text("unsupported operation ", vg::name(n->op));
      if (n->type->image()) return text("image access ", n->name);
      if (p.target == "native" && n->type == F32) return "native floating-point operation";
      // Shape queries need no storage binding, so Access alone does not list all their operands.
      if (is(n, Axis, Capacity, Length) && !fixed.has(n->args[0]->name))
        return text("variable shape of ", n->args[0]->name);
    }
    return {};
  };
  if (auto reason = check(fn.body); !reason.empty()) return reason;
  for (auto& [key, helper] : helpers(p, fn.body)) {
    if (helper.external) return text("external call to ", key);
    if (auto reason = check(helper.body); !reason.empty()) return reason;
  }
  Set<> distinct;
  for (auto& [slot, key] : result.actual)
    if (!distinct.add(key)) return text("aliased argument ", slot);
  for (Node loop : fn.body) {
    auto uses = p.effects(loop);
    for (auto& [key, _] : uses)
      if (!result.actual.has(key) && distinct.has(key)) return text("also captures ", key);
    if (loop->op != Parallel || loop->name == "compact" || result.actual.empty()) continue;
    for (Node a : directArrays(loop, loop->body))
      if (fixed.has(a->name) && fixed.at(a->name).second.number < fixedExtent(loop->args[1], fixed))
        return text("short input ", a->name);
    for (Node n : walk(loop->body))
      if (n->op == Store && !same(n->args[1], loop->args[0])) return "non-pointwise store";
  }
  return coverage(p, fn.body, fixed, facts.unknown, result);
}

}

string_view Reuse::slot(string_view object) const {
  for (auto& [param, key] : actual)
    if (key == object) return param;
  return object;
}

Table<Array> Reuse::fixed(const Program& p) const {
  auto arrays = p.fixed(function);
  auto live = p.live(function);
  for (Node formal : p.functions.at(function).params) {
    auto param = formal->name;
    if (!actual.has(param) || live.has(param)) continue;
    auto key = actual.at(param);
    if (!transient.empty() && key == transient) arrays[param] = {formal->type, {extent}};
    else if (auto a = p.arrays.find(key); a && !p.capacities.has({{}, key}) && !p.lengths.has({{}, key}))
      arrays[param] = *a;
  }
  return arrays;
}

string_view appendReuse(Program& p, Reuse result) {
  auto name = result.function;
  auto key = p.reuse.has(name) ? text(name, "#", p.reuse.size()) : name;
  auto flag = fresh(p.reserved, text("vgReuse_", key));
  result.state = make(Global, I32, {}, flag);
  if (p.target == "vulkan") p.axes[flag] = result.state;
  p.reuse[key] = std::move(result);
  p.reuseRejected.erase(name);
  return key;
}

bool bindRegion(Program& p, Reuse& r, const std::vector<int64_t>& dimensions, int64_t lanes) {
  // The body depends on the coordinate system, not on the cumulative
  // expansion. The chosen command supplies the actual origin and widths.
  if (auto slots = p.regions.find(r.function)) {
    const bool linear = dimensions.size() == 1 && slots->dimensions.size() == 1;
    // Two full passes with equal extents can use one command slot. Do not
    // alias them if a later binding needs two different dispatch sizes.
    auto& layout = p.reuse.at(slots->binding).packets;
    Table<Node, Node> commands;
    bool compatible = layout.size() == r.packets.size();
    for (size_t i = 0; compatible && i < layout.size(); ++i) {
      commands.add(layout[i], r.packets[i]);
      compatible = same(commands.at(layout[i]), r.packets[i]);
    }
    if (!compatible || (!linear && slots->dimensions != dimensions) || (!dimensions.empty() && slots->lanes != lanes)) {
      r.packets.clear();
      r.publisher = {};
      r.before = r.after = -1;
      for (auto& [_, kind] : r.writers) kind = 0;
    }
    return false;
  }
  for (auto& [key, candidate] : p.reuse)
    if (&candidate == &r) p.regions[r.function] = {key, dimensions, lanes};
  return !dimensions.empty();
}

void reuseResults(Program& p) {
  Table<int> calls;
  if (p.exports.empty()) {
    if (!p.functions.has("main")) return;
    visits(p, calls, "main");
  } else {
    for (auto name : p.exports) {
      visits(p, calls, name);
      visits(p, calls, name);
    }
  }
  if (!p.exports.empty() || calls.at("main") != 1) {
    for (auto& [name, fn] : p.functions)
      if (fn.entry() && calls.get(name) >= 2)
        p.reuseRejected[name] = p.exports.empty() ? "recursive main" : "exported program";
    return;
  }
  Conditions facts(p);
  for (auto& [name, fn] : p.functions) {
    if (!fn.entry() || calls.get(name) < 2) continue;
    if (facts.exhausted || !facts.bindings.has(name)) {
      p.reuseRejected[name] = "call analysis budget exhausted";
      continue;
    }
    std::vector<Reuse> results;
    for (auto& actual : facts.bindings.at(name)) {
      auto& result = results.emplace_back();
      result.function = name;
      result.actual = actual;
      if (auto reason = candidate(p, name, facts, result); !reason.empty()) {
        p.reuseRejected[name] = reason;
        break;
      }
    }
    if (!p.reuseRejected.has(name))
      for (auto& result : results) appendReuse(p, std::move(result));
  }
  if (!facts.exhausted) localResults(p, facts.bindings, facts.unknown);
  if (p.reuse.empty()) return;

  // An execution advances the dependencies of just this binding. A
  // nonreusable writer invalidates all the slots it may change.
  auto link = [&](string_view writer, string_view key) {
    auto source = p.reuse.find(writer);
    for (auto& [name, r] : p.reuse) {
      if (source && !r.transient.empty() && r.transient == source->transient && r.outputs.has(r.transient))
        continue;
      if (writer != name && (r.inputs.has(key) || r.outputs.has(key))) r.writers[writer] = 0;
    }
  };
  for (auto& [writer, r] : p.reuse)
    for (auto key : r.outputs) link(writer, key);
  for (auto& [writer, fn] : p.functions) {
    if (!fn.entry() || p.reuse.has(writer)) continue;
    if (auto borrowed = facts.borrowed.find(writer))
      for (auto key : *borrowed) link(writer, key);
    for (Node loop : fn.body)
      for (auto& [key, mode] : p.effects(loop))
        if (writes(mode) && std::ranges::none_of(fn.params, [&](Node param) { return param->name == key; }))
          link(writer, key);
  }
}

std::string Reuse::decision(const Batch& batch, const Program& program) const {
  auto slots = program.regions.find(function);
  const bool remapped = slots && !packets.empty() && occurs(program.reuse.at(slots->binding).state, batch.loops);
  auto result = join("reuse if unchanged: ", listed(inputs, ", "), " -> ", listed(outputs, ", "));
  if (small) result += " (small launch, skip lane remapping)";
  for (auto& [name, kind] : writers) {
    result += join(", ", name, kind ? remapped ? " conditional region" : " conditional full" : " full");
    if (kind && !publisher.empty()) result += join(" via ", publisher);
    if (kind && before >= 0 && remapped)
      result += join(" (expand left ", show(before), ", right ", show(after), ")");
  }
  return result;
}
}
