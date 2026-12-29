#include "reuse.hpp"

#include "access.hpp"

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

// A snapshot only reads its source. Direct CPU element stores invalidate the result where
// they execute. Rebinding a handle or passing it for writeback can also change its length.
struct Conditions {
  Table<string_view> unknown;
  Table<std::vector<Node>> calls;

  explicit Conditions(const Program& p) {
    for (Node to : scalarOutputs(p))
      if (to->op == Global) unknown.add(to->name, "global scalar can change");
    for (auto& [name, fn] : p.functions) {
      if (fn.stage != "cpu") continue;
      for (Node n : walk(p.steps(name))) {
        if (n->op == Assign) {
          Node to = assignedVariable(n);
          if (to->op == Global) unknown.add(to->name, "global scalar can change");
          if (to->type->array()) unknown.add(to->name, "array can be rebound");
        }
        if (is(n, Reshape, Clear)) unknown.add(assignedVariable(n)->name, "array is reshaped or cleared");
        auto callee = n->op == Call ? p.functions.find(n->name) : nullptr;
        if (!callee) continue;
        // Check every call site, even after visits() has counted two calls.
        if (callee->entry()) calls[n->name].push_back(n);
        for (size_t i = 0; i < n->args.size(); ++i) {
          Node a = n->args[i], param = callee->params[i];
          if ((a->type->array() && callee->external) || callee->writable.has(param->name))
            for (Node v : walk(a))
              if (v->type->array() || v->op == Global)
                unknown.add(v->name, "external call or writable borrow");
        }
      }
    }
  }
};

string_view candidate(const Program& p, string_view name, const Conditions& facts, Reuse& result) {
  auto& fn = p.functions.at(name);
  for (size_t i = 0; i < fn.params.size(); ++i) {
    Node param = fn.params[i];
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
  auto fixed = p.fixed(name);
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
  // A later loop may read an earlier output of this entry. A read before its first write would instead
  // depend on the result of the previous call, so that array cannot be an output of a reusable entry.
  for (Node loop : fn.body) {
    if (!is(loop, Parallel, Scan)) return "requires a parallel loop or scan";
    const auto size = fixedExtent(loop->args[1], fixed);
    if (size <= 0) return "iteration count is not fixed and positive";
    auto access = inspect(loop, p.functions);
    if (access.ordered) return "ordered effects";
    for (auto& [key, mode] : access.uses) {
      if (auto reason = facts.unknown.find(key)) return text(key, ": ", *reason);
      if (mode == "read" && p.values.has(key) && p.values.at(key)->type == I32) continue;
      auto a = p.arrays.find(key);
      if (!a || p.countOnly.has(key) || !a->second.number) return text("no fixed storage for ", key);
      if (mode == "write") {
        if (result.inputs.has(key) || !result.outputs.add(key)) return text("overlapping uses of ", key);
        // The stream library's stable scatter publishes a new prefix. All other outputs must fill every slot.
        if (loop->name == "compact" && contains(loop, Publish)) continue;
        if (!fixed.has(key) || a->second.number != size ||
            (loop->op != Scan && !overwrites(loop, var(a->first, key))))
          return text("cannot prove a complete overwrite of ", key);
      } else if (writes(mode)) return text("reads and writes ", key);
      else if (!fixed.has(key)) return text("variable length of ", key);
      else if (mode == "read" && !result.outputs.has(key)) result.inputs.add(key);
    }
  }
  if (result.inputs.empty()) return "no array input";
  if (result.outputs.empty()) return "no array output";
  return {};
}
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
  Conditions facts(p);
  for (auto& [name, fn] : p.functions) {
    if (!fn.entry() || calls.get(name) < 2) continue;
    Reuse result;
    string_view reason;
    if (!p.exports.empty()) reason = "exported program";
    else if (calls.at("main") != 1) reason = "recursive main";
    else reason = candidate(p, name, facts, result);
    if (!reason.empty()) {
      p.reuseRejected[name] = reason;
      continue;
    }
    auto flag = fresh(p.reserved, text("vgReuse_", name));
    result.state = make(Global, I32, {}, flag);
    // Only a shader that remaps lanes needs this host value as a hidden launch argument.
    if (p.target == "vulkan") p.axes[flag] = result.state;
    p.reuse[name] = std::move(result);
  }
  if (p.reuse.empty()) return;
  for (auto& [writer, fn] : p.functions) {
    if (!fn.entry()) continue;
    for (Node loop : fn.body)
      for (auto& [key, mode] : p.effects(loop)) {
        if (!writes(mode)) continue;
        for (auto& [name, r] : p.reuse)
          if (writer != name && (r.inputs.has(key) || r.outputs.has(key))) r.writers[writer] = 0;
      }
  }
}

std::string Reuse::decision(const Batch& batch) const {
  auto result = join("reuse if unchanged: ", listed(inputs, ", "), " -> ", listed(outputs, ", "));
  if (small) result += " (small launch, skip lane remapping)";
  for (auto& [name, kind] : writers) {
    result += join(", ", name, kind ? occurs(state, batch.loops) ? " conditional region" : " conditional full" : " full");
    if (kind && !publisher.empty()) result += join(" via ", publisher);
  }
  return result;
}
}
