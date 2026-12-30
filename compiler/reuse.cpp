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
    for (auto& [key, mode] : access.uses) {
      if (auto reason = unknown.find(key)) return text(key, ": ", *reason);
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
        // Only lowerStreams adds scan targets without a source declaration. Every nonempty
        // update reruns the full scan before the scatter, even after a local candidate update.
        if (loop->op == Scan && p.names.has(key) && !p.declarations.has(key)) scratch.add(key);
      } else if (writes(mode)) return text("reads and writes ", key);
      else if (!fixed.has(key)) return text("variable length of ", key);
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
  return coverage(p, fn.body, fixed, facts.unknown, result);
}

// Accept small forwarding wrappers, including intervening CPU observations. Neither a local
// binding nor a store through a borrow may become an operation on the caller's global slot.
bool forwards(const Program& p, const Function& fn) {
  auto nodes = walk(fn.body);
  if (nodes.size() > 128) return false;
  bool found = false;
  for (Node n : nodes) {
    if (is(n, Let, Assign, Store, Share, Reshape, Clear, While, For)) return false;
    if (n->op != Call) continue;
    auto callee = p.functions.find(n->name);
    if (!callee || callee->external) {
      if (std::ranges::any_of(n->args, [](Node a) { return a->type->resource(); })) return false;
    } else {
      if (callee->result != VOID || n->args.empty()) return false;
      found = true;
    }
  }
  return found;
}

// Group *all* sites before changing a signature. Only bare, distinct global slots can be
// removed from argument evaluation. Share, local values and ambiguous calls stay untouched.
bool bindCalls(Program& p, const Table<int>& counts, bool entries) {
  constexpr size_t variants = 2;
  Table<Table<int, Node>> sites;
  auto collect = [&](auto& collect, Node n, int times) -> void {
    if (n->op == Call && !n->args.empty() && counts.get(n->name) >= 2 && sites[n->name].size() <= variants)
      sites[n->name][n] += times;
    if (is(n, For, While)) times = 2;
    for (Node a : n->args) collect(collect, a, times);
    for (Node s : n->body) collect(collect, s, times);
  };
  for (auto& [name, fn] : p.functions)
    if (fn.stage == "cpu")
      for (Node s : fn.body) collect(collect, s, counts.get(name));

  Table<string_view, Node> replacements;
  for (auto& [name, calls] : sites) {
    const auto fn = p.functions.at(name);
    if (fn.entry() != entries || fn.external || fn.result != VOID || calls.size() > variants ||
        !std::ranges::all_of(fn.params, [](Node a) { return a->type->name == "Array"; }) ||
        !p.source.has(name) || (!entries && !forwards(p, fn))) continue;
    auto before = p.entering.get(name);
    if (std::ranges::any_of(before, [](Node n) { return n->op != Fits; })) continue;
    // Check the unbound function, including nested calls. A global also captured by the
    // callee could change while a by-value parameter still denotes its old contents.
    auto captures = p.effects(make(Call, fn.params, name));
    auto fixed = p.fixed(name);
    Table<Table<Node, Node>, Node> bindings;
    for (auto& [call, times] : calls) {
      if (times < 2) break;
      Set<> used;
      Table<Node, Node> actual;
      for (size_t i = 0; i < fn.params.size(); ++i) {
        Node a = call->args[i];
        if (a->op != Var || !p.arrays.has(a->name) || !p.declarations.has(a->name) ||
            p.capacities.has({{}, a->name}) || captures.has(a->name) || !used.add(a->name)) break;
        actual[fn.params[i]] = a;
      }
      if (actual.size() != fn.params.size()) break;
      if (entries) {
        auto body = each(fn.body, [&](Node s) { return substitute(s, actual); });
        Reuse trial;
        if (!coverage(p, body, fixed, {}, trial).empty()) break;
        // A statically known extent can turn a runtime length or conflict check into a
        // compile-time error, even for a call that never executes. Keep those calls generic.
        bool fits = true;
        for (Node loop : body) {
          if (loop->op != Parallel || loop->name == "compact") continue;
          for (Node a : directArrays(loop, loop->body))
            if (fixed.has(a->name) && fixed.at(a->name).second.number < fixedExtent(loop->args[1], fixed))
              fits = false;
          for (Node n : walk(loop->body))
            if (n->op == Store && !same(n->args[1], loop->args[0])) fits = false;
        }
        if (!fits) break;
      }
      bindings[call] = std::move(actual);
    }
    if (bindings.size() != calls.size()) continue;

    const auto source = p.source.at(name);
    for (auto& [call, actual] : bindings) {
      auto key = name;
      if (call.at != calls.begin()->first.at) {
        do key = fresh(p.reserved, name); while (p.functions.has(key));
        p.names[key] = p.names.get(name, name);
      }
      auto bind = [&](Node s) { return substitute(s, actual); };
      auto specialize = [&](Function copy) {
        copy.params.clear();
        copy.writable = {};
        copy.body = each(copy.body, bind);
        return copy;
      };
      p.functions[key] = specialize(fn);
      // bindLengths obtains its published outputs from the original stream operations.
      p.source[key] = specialize(source);
      if (!before.empty()) p.entering[key] = each(before, bind);
      replacements[call] = key;
    }
  }
  if (replacements.empty()) return false;
  auto rewrite = [&](auto& rewrite, Node n) -> Node {
    if (n->op == Call)
      if (auto name = replacements.find(n)) return replace(n, {.args = Nodes{}, .name = *name});
    return rebuilt(n, [&](Node a) { return rewrite(rewrite, a); });
  };
  for (auto* table : {&p.functions, &p.source})
    for (auto& [_, fn] : *table)
      if (fn.stage == "cpu") fn.body = each(fn.body, [&](Node s) { return rewrite(rewrite, s); });
  return true;
}
}

void bindResults(Program& p) {
  if (!p.exports.empty() || !p.functions.has("main")) return;
  Table<int> calls;
  visits(p, calls, "main");
  if (calls.at("main") != 1) return;
  // Each successful pass removes parameters from at least one wrapper. Newly exposed calls
  // may bind another wrapper. Limit total work even on long chains.
  constexpr int budget = 8;
  for (int i = 0; i < budget && bindCalls(p, calls, false); ++i) {
    calls = {};
    visits(p, calls, "main");
  }
  bindCalls(p, calls, true);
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
    if (kind && before >= 0 && occurs(state, batch.loops))
      result += join(" (expand left ", show(before), ", right ", show(after), ")");
  }
  return result;
}
}
