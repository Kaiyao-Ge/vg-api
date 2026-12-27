#include "streams.hpp"

#include "flow.hpp"
#include "layout.hpp"
#include "shapes.hpp"

namespace vg {
Node expression(const Size& size) { return size.node ? size.node : number(size.number.value()); }

Node allocation(Node array, const Size& size, bool zeros, const Site* site) {
  Node use = make(BuiltinVar, VOID, {}, zeros ? "ArrayUse::Gpu" : "ArrayUse::Overwrite");
  Node fresh = make(Allocate, array->type, {expression(size), use}, array->name, {}, site);
  return make(size.node ? Let : Assign, {array, fresh});
}

Node single(Nodes statements, string_view name) { return make(Parallel, {lane(), number(1)}, name, statements); }

Node element(Node origin) {
  return make(Input, origin->type->element, origin->type->name == "Mesh" ? Nodes() : Nodes{origin});
}

Node stream(Node origin) { return make(Stream, type("Stream", origin->type->element), {origin, element(origin)}); }

bool defines(Nodes steps, Node array) {
  for (Node s : steps)
    if (occurs(array, {s}))
      return is(s, Map, Filter, Scan) && same(s->args[0], array) && !occurs(array, s->args.skip(1));
  return true;
}

Node substitute(Node expr, const Table<Node, Node>& bindings) {
  if (auto found = bindings.find(expr)) return *found;
  return rebuilt(expr, [&](Node n) { return substitute(n, bindings); });
}

Node rename(Node node, const Table<string_view>& names) {
  if (is(node, Var, MeshRef, Global, Call))
    if (auto name = names.find(node->name)) node = replace(node, {.name = *name});
  return rebuilt(node, [&](Node n) { return rename(n, names); });
}

Function expanded(Program& program, string_view name, const Site* site) {
  Function fn = program.library.at(name);
  Table<string_view> names;
  for (Node n : walk(fn.body))
    if (is(n, Let, Scan)) names[n->args[0]->name] = program.temporary(n->args[0]->name, {})->name;
  auto moved = [&](auto& moved, Node node) -> Node {
    auto change = [&](Node n) { return moved(moved, n); };
    auto at = node->site;
    if (site && at) {
      Site inside = *site;
      inside.inside = at->inside;
      at = place(inside);
    }
    return replace(node, {.args = each(node->args, change), .body = each(node->body, change), .site = at});
  };
  for (Node& s : fn.body) s = moved(moved, rename(s, names));
  return fn;
}

Table<bool> overwritten(Nodes steps, string_view name) {
  Table<bool> found, written;
  auto write = [&](Node node) {
    const bool resized = is(node, Map, Filter, Scan) && node->args[0]->type->rank == 1;
    for (auto& [k, mode] : inspect(node, {}).uses)
      if (writes(mode)) written[k] |= resized;
  };
  auto visit = [&](auto& visit, Node node) -> void {
    // A later pass reads what an earlier one wrote. A filter or draw cannot read its target.
    if (is(node, For, While, Coverage) || (node->op == Filter && node->type == VOID)) write(node);
    for (Nodes list : {node->args, node->body})
      for (Node child : list) visit(visit, child);
    if (node->name == name)
      for (auto& [k, resized] : written) found[k] = resized;
    if (is(node, Store, Merge)) write(node);
  };
  auto used = [&](Node s) { return std::ranges::any_of(walk(s), [&](Node n) { return n->name == name; }); };
  while (!steps.empty() && !used(steps.back())) steps = steps.drop(1);
  for (Node s : steps) visit(visit, s), write(s);
  return found;
}

string_view fusedName(const Table<Function>& functions, Nodes calls) {
  std::string name = "fused";
  for (Node c : calls) name += join("_", c->name);
  while (functions.has(name)) name += "_next";
  return keep(name);
}

void dropUncalled(Table<Function>& functions, const Set<>& exports, Set<> names) {
  for (auto& [_, fn] : functions)
    for (Node n : walk(fn.body))
      if (n->op == Call) names.erase(n->name);
  for (auto name : names)
    if (!exports.has(name)) functions.erase(name);
}

namespace {
using Steps = std::vector<Node>;  // Several stream operations of one launch, or one statement.
using Arrays = Table<Array>;

// Returns true if the expression reads only its element inputs and global values, and writes nothing.
bool pointwise(Node expr, const Program& program) {
  auto uses = program.effects(expr);
  return std::ranges::all_of(uses, [&](auto& use) { return program.values.has(use.first) && use.second == "read"; });
}

Size extentOf(Node array, const Arrays& arrays) {
  auto known = arrays.find(array->name);
  if (!known) return {.node = array};
  auto& size = known->second;
  if (!size.node || size.node->op != Capacity) return size;
  // A parameter's length is equal to itself, even when its value is unknown.
  Node source = size.node->args[0];
  return same(source, array) ? Size{.node = source} : extentOf(source, arrays);
}

// Lift only whole-array loops where all reads and the store use this index.
Node inferMap(Node loop, const Arrays& arrays, const Program& program, const Table<Node, Node>& bindings) {
  if (loop->op != Parallel || loop->body.empty()) return {};
  Node index = loop->args[0], count = loop->args[1], store = loop->body.back();
  if (store->op != Store || !store->name.empty() || !same(store->args[1], index)) return {};
  Node to = store->args[0], expr = store->args[2];
  // Inline single-use locals only. Never drop a statement or duplicate its work.
  for (size_t i = loop->body.size() - 1; i--;) {
    Node s = loop->body[i];
    if (s->op != Let) return {};
    if (std::ranges::count_if(walk(expr), [&](Node n) { return same(n, s->args[0]); }) != 1) return {};
    Table<Node, Node> local;
    local[s->args[0]] = s->args[1];
    expr = substitute(expr, local);
  }

  Table<Node, Node> reads;
  for (Node n : walk(expr))
    if (n->op == Load) reads[n] = element(n->args[0]);
  if (reads.empty()) return {};
  for (auto& [r, _] : reads)
    if (!r->name.empty() || !same(r->args[1], index)) return {};
  expr = substitute(expr, reads);
  // A helper with variables of its own is like a loop with them.
  if (occurs(index, {expr}) || contains(expr, Sequence) || !pointwise(expr, program)) return {};

  // Bind before proving coverage. A legal prefix write is not a map.
  auto bound = [&](Node a) { return bindings.get(a, a); };
  Steps args{bound(to)};
  Set<Node> sources;
  for (auto& [r, _] : reads)
    if (Node source = bound(r->args[0]); sources.add(source)) args.push_back(source);
  count = substitute(count, bindings);
  Size size;
  if (count->op == Length) {
    // Equal capacities prove nothing about a device-produced extent.
    if (program.lengths.has({{}, count->args[0]->name})) return {};
    size = extentOf(count->args[0], arrays);
  } else if (count->op == Literal) {
    size = {int64_t(constant(count).number)};
  } else {
    return {};
  }
  if (std::ranges::any_of(args, [&](Node a) { return extentOf(a, arrays) != size; })) return {};
  args.push_back(substitute(expr, bindings));
  return make(Map, args, {}, {}, loop->site);
}

// Maps and scans preserve length. A reduction produces one scalar.
Nodes domain(Node step) { return step->args.drop(1).skip(step->op == Reduce); }

// Give each write a fresh element value, then inline single-use expressions.
Node materialize(Nodes steps, const Arrays& arrays, const Set<>& live, const Set<Node>& removed) {
  Node index = lane();
  Table<Node, Node> outputs;
  std::vector<std::pair<Node, Node>> definitions;
  auto edges = streamEdges(steps);
  for (size_t i = 0; i < steps.size(); ++i) {
    Node expr = steps[i]->args.back();
    Table<Node, Node> inputs;
    for (auto& [a, v] : edges[i].inputs)
      inputs[element(a)] = v ? definitions[v - 1].first : make(Load, a->type->element, {a, index});
    Node result = make(BuiltinVar, expr->type, {}, text("vgStep", i));
    definitions.push_back({result, substitute(expr, inputs)});
    // Keep the final write last, even when a scan overwrites an earlier map.
    outputs.erase(edges[i].output.first);
    outputs[edges[i].output.first] = result;
  }

  std::erase_if(outputs.rows, [&](auto& row) { return removed.has(row.first); });
  auto written = [&](Node var) {
    return std::ranges::any_of(outputs, [&](auto& row) { return same(row.second, var); });
  };
  Table<int, Node> uses;
  for (auto& [_, expr] : definitions)
    for (Node n : walk(expr))
      if (n->op == BuiltinVar) ++uses[n];
  for (auto& [_, var] : outputs) ++uses[var];
  Steps body;
  Table<Node, Node> inlined;
  for (auto& [var, value] : definitions) {
    Node expr = substitute(value, inlined);
    // Finish all reads before publishing multiple outputs, including in-place writes.
    if (uses[var] > 1 || (outputs.size() > 1 && written(var))) body.push_back(make(Let, {var, expr}));
    else inlined[var] = expr;
  }
  Node last = steps.back();
  for (auto& [to, var] : outputs) {
    Node value = inlined.get(var, var);
    const bool total = last->op == Reduce && same(to, last->args[0]);
    if (total && !to->type->array()) body.push_back(make(Assign, {to, value}));
    else body.push_back(make(Store, {to, total ? number(0) : index, value}));
  }

  // Only arrays with storage outside the group have a length to give. Known lengths were compared before.
  // A live result takes the length of the inputs. If it is one of them, its old length gives the count.
  Set<Node> old, grown, bounds;
  for (auto& edge : edges)
    for (auto& [a, version] : edge.inputs)
      if (!version) old.add(a);
  for (Node s : steps)
    if (live.has(s->args[0]->name) && s->op != Reduce) grown.add(s->args[0]);
  auto both = std::ranges::find_if(steps, [&](Node s) { return old.has(s->args[0]) && grown.has(s->args[0]); });
  bounds.add(both == steps.end() ? steps[0]->args[1] : (*both)->args[0]);
  Node compared = last;  // An error names the step whose inputs differ.
  for (Node s : steps) {
    auto parts = domain(s);
    auto differs = [&](Node a) {
      return live.has(a->name) || extentOf(a, arrays) != extentOf(parts[0], arrays);
    };
    if (!std::ranges::any_of(parts, differs)) continue;
    compared = s;
    for (Node a : parts)
      if (old.has(a) || (!grown.has(a) && !removed.has(a))) bounds.add(a);
  }
  Steps args{index};
  for (Node a : bounds) args.push_back(make(Length, I32, {a}));
  const bool total = is(last, Reduce, Scan);
  return make(total ? last->op : Parallel, args, total ? last->name : "map", body, compared->site);
}

// Returns false if two of the lengths certainly differ. This is an error if the step `runs` in every execution.
bool equalLengths(Node node, const Arrays& arrays, const Table<std::vector<int64_t>>& shapes, bool runs) {
  Set<std::vector<int64_t>> sizes;
  std::string names;
  for (Node a : domain(node)) {
    names += join(names.empty() ? "" : ", ", a->name);
    auto known = arrays.find(a->name);
    auto shape = shapes.find(a->name);
    if (known && shape) sizes.add(*shape);
    else if (known && !known->second.node) sizes.add({known->second.number.value_or(-1)});
  }
  if (sizes.size() > 1 && runs)
    fail("E0202", join(name(node->op), " requires equal lengths for ", names), node->site);
  return sizes.size() < 2;
}

// Resolve a stream operation without moving any CPU work onto the GPU.
Node streamAt(Node s, const Arrays& arrays, const Program& program, bool fuse) {
  if (streams(s) || s->op == Filter) return s;
  if (s->op == Parallel && fuse) return inferMap(s, arrays, program, {});
  auto fn = s->op == Call ? program.functions.find(s->name) : nullptr;
  if (!fn || !fn->entry() || fn->body.size() != 1) return {};
  if (std::ranges::any_of(walk(s->args), [](Node n) { return !is(n, Var, Global, Literal, Cast, Neg); })) return {};
  for (Node a : s->args)
    if (a->type->array() && (!arrays.has(a->name) || program.lengths.has({{}, a->name})))
      return {};  // Locals and returned handles can alias any live storage.
  Table<Node, Node> bindings;
  for (size_t i = 0; i < fn->params.size(); ++i) bindings[fn->params[i]] = s->args[i];
  if (streams(fn->body[0])) return substitute(fn->body[0], bindings);
  return fuse ? inferMap(fn->body[0], arrays, program, bindings) : Node{};
}

Node fusedCall(Table<Function>& functions, Nodes calls, const Steps& steps) {
  // The arrays are globals. Capture only the scalar/value locals by value.
  Set<Node> params;
  for (Node n : walk(steps))
    if (n->op == Var && !n->type->array()) params.add(n);
  Steps args(params.begin(), params.end());
  Node call = make(Call, args, fusedName(functions, calls), {}, calls[0]->site);
  auto& fn = functions[call->name];
  fn.stage = "gpu", fn.params = args, fn.body = steps;
  return call;
}

// A producer and every consumer of its value must share one interval. Return where the intervals end.
// ends[i] is the last step that must share a launch with step i. Only a proven pair of neighbours reaches
// back over the barrier, the first step that later ones can join.
std::vector<size_t> groups(Nodes operations, const Arrays& arrays, const Set<>& dynamic) {
  std::vector<size_t> ends;
  for (size_t i = 0; i < operations.size(); ++i) ends.push_back(i);
  int barrier = 0, compared = 0;  // The last step that compares lengths at run time, counted from one.
  Size size;
  auto edges = streamEdges(operations);
  for (size_t i = 0; i < operations.size(); ++i) {
    Node step = operations[i], prev = i ? operations[i - 1] : Node{};
    const int here = int(i);
    if (!step) {
      barrier = here + 1;
      continue;
    }
    auto& [inputs, output] = edges[i];
    Node to = output.first;
    auto only = [&](Node a) { return inputs.size() == 1 && same(inputs[0].first, a) && inputs[0].second == here; };
    auto parts = domain(step);
    if (std::ranges::any_of(parts, [&](Node a) { return dynamic.has(a->name); })) {
      // Fuse only pairs with a single proven input edge. A compacted
      // value has a different index, so never span filter -> map -> sum.
      if (prev && only(prev->args[0]) && !same(to, prev->args[0]) && (i < 2 || ends[i - 2] != i - 1) &&
          // Scatter may write a different index before another lane reads it.
          ((prev->op == Filter && step->op == Map && !same(prev->args[1], to) && arrays.has(prev->args[1]->name)) ||
           (prev->op == Map && is(step, Reduce, Scan))))
        ends[i - 1] = i;
      barrier = here + 1;
      continue;
    }
    if (std::ranges::any_of(parts, [&](Node a) { return !arrays.has(a->name); })) {
      // An array here may alias another one. Fuse the step only with the map directly before it, and only if its single
      // input is the result of that map and it writes to the same array.
      if (prev && prev->op == Map && only(to)) ends[i - 1] = i;
      barrier = here + 1;
      continue;
    }
    auto length = extentOf(inputs[0].first, arrays);
    const bool compares = std::ranges::any_of(parts, [&](Node a) { return extentOf(a, arrays) != length; });
    // One launch reports only one position, so it can compare the lengths of only one step.
    if (size != length || (compares && compared > barrier)) barrier = here, size = length;
    if (compares) compared = here + 1;
    for (auto& [_, producer] : inputs)
      if (producer > barrier) ends[producer - 1] = i;
    if (step->op != Map) barrier = here + 1;  // A scan/reduction must complete before its consumers.
  }

  // Merge overlapping intervals, including two producers feeding the same join.
  std::vector<size_t> result;
  for (size_t i = 0, end = 0; i < ends.size(); ++i) {
    end = std::max(end, ends[i]);
    if (i == end) result.push_back(i + 1);
  }
  return result;
}

Arrays knownArrays(const Program& program, const Function& fn) {
  Arrays result;
  for (auto& [name, array] : program.arrays)
    if (!program.capacities.has({{}, name}) && std::ranges::none_of(fn.params, [&](Node p) { return p->name == name; }))
      result[name] = array;
  return result;
}

// All surviving callers, helper bodies and fusion intervals share one liveness check.
//
// A parameter belongs to the caller, and is not the global array of the same name.
std::pair<Set<Node>, Set<Node>> internalArrays(const Table<Function>& functions,
                                               const Table<std::vector<Steps>>& regions) {
  Set<Node> visible, lengths, standaloneFilters, filtered, otherWrites;
  for (auto& [name, fn] : functions) {
    auto note = [&](Set<Node>& found, Node array) {
      if (!has(fn.params, array)) found.add(array);
    };
    auto observe = [&](auto& observe, Node node) -> void {
      if (node->op == Length) return note(lengths, node->args[0]);
      if (node->type->array()) note(visible, node);
      for (Nodes list : {node->args, node->body})
        for (Node child : list) observe(observe, child);
    };
    std::vector<Steps> region;
    if (auto known = regions.find(name)) region = *known;
    else for (Node s : fn.body) region.push_back({s});
    for (auto& group : region) {
      if (group.size() == 1) {
        Nodes parts = group;
        if (group[0]->op == Filter) note(standaloneFilters, group[0]->args[0]), parts = group[0]->args.skip(1);
        for (Node n : parts) observe(observe, n);
        continue;
      }
      Set<Node> sinks;
      auto edges = streamEdges(group);
      for (size_t i = 0; i < group.size(); ++i) {
        for (auto& [source, definition] : edges[i].inputs) {
          if (!definition) note(visible, source);
          sinks.erase(source);
        }
        sinks.add(edges[i].output.first);
        note(group[i]->op == Filter ? filtered : otherWrites, edges[i].output.first);
      }
      for (Node a : sinks) note(visible, a);
    }
  }
  // All definitions of a handle share its storage. Only a filter can
  // publish a length independently of materializing its elements.
  Set<Node> hidden, counts;
  for (auto* set : {&filtered, &standaloneFilters})
    for (Node a : *set)
      if (lengths.has(a) && !visible.has(a) && !otherWrites.has(a)) counts.add(a);
  for (auto* set : {&filtered, &otherWrites})
    for (Node a : *set)
      if (!visible.has(a) && !lengths.has(a) && !standaloneFilters.has(a)) hidden.add(a);
  hidden.add(counts);
  return {hidden, counts};
}

Node standalone(Node s, Node proof) {
  // Keep original locals and expressions. A proven whole-array traversal
  // needs only the same index and bound spelling as an explicit map.
  if (s->op != Parallel || !proof || s->body.size() > 1) return s;
  Table<Node, Node> index;
  index[s->args[0]] = lane();
  return replace(s, {.args = {{lane(), make(Length, I32, {proof->args[1]})}}, .name = "map",
                     .body = each(s->body, [&](Node n) { return substitute(n, index); })});
}

// Substitute a filter, and the map of its result, into the library functions that write it.
Steps compact(Program& program, Nodes steps, const Set<>& live, bool countOnly) {
  Node selected = steps[0]->args[0], source = steps[0]->args[1], predicate = steps[0]->args[2];
  Node to = selected, value = element(selected);
  if (steps.size() > 1) to = steps[1]->args[0], value = steps[1]->args[2];

  auto expand = [&](string_view name) {
    auto fn = expanded(program, name, steps[0]->site);
    Nodes inputs = Nodes(fn.params).drop(1);
    Table<Node, Node> bindings;
    for (Node p : inputs) bindings[p] = source;
    bindings[fn.params.back()] = to;
    for (Node n : walk(fn.body)) {
      if (n->op == Input) {
        bindings[n] = predicate;
      } else if (n->op == Load && has(inputs, n->args[0])) {
        Table<Node, Node> item;
        item[element(selected)] = replace(n, {.type = source->type->element, .args = {{source, n->args[1]}}});
        bindings[n] = substitute(value, item);
      }
    }
    return each(fn.body, [&](Node s) { return substitute(s, bindings); });
  };

  if (countOnly && same(to, selected)) return expand("vgCount");
  // An increasing inclusive rank assigns one distinct slot per survivor.
  auto body = expand("vgCompact");
  for (Node& s : body)
    if (s->op == Parallel) s = replace(s, {.name = "compact"});
  if (live.has(source->name)) body = body + expand("vgEmpty");
  if (countOnly) {
    // Both names must retain the count even if one gets reassigned.
    Table<Node, Node> copies;
    for (Node n : walk(body))
      if (n->op == Publish) copies[n] = replace(n, {.args = Nodes{selected} + n->args});
    for (Node& s : body) s = substitute(s, copies);
  }
  return body;
}
}

void lowerStreams(Program& program) {
  const bool fuse = program.merge;
  auto functions = program.functions;
  Table<std::vector<Steps>> regions;
  Set<> replaced;
  Table<Function> helpers;
  for (auto& [name, fn] : program.functions) {
    if (!fn.entry() && fn.stage != "cpu") continue;
    auto arrays = knownArrays(program, fn);
    auto live = program.live(name);
    // A parameter that is passed by value keeps its contents, so it shares no storage with an array that a step writes.
    // Its shape is unknown, and joined steps compare only numbers of elements.
    auto separate = arrays;
    for (Node p : fn.entry() ? fn.params : std::vector<Node>())
      if (p->type->array() && p->type->rank == 1 && !fn.writable.has(p->name)) separate[p->name] = {p->type, program.room(name, p)};

    auto fused = [&](Nodes body, bool runs) {
      Steps operations;
      for (Node s : body) {
        Node node = streamAt(s, arrays, program, fuse);
        if (node) {
          const bool variable = std::ranges::any_of(domain(node), [&](Node a) { return live.has(a->name); });
          const bool equal = variable || node->op == Filter || equalLengths(node, arrays, program.shapes, runs);
          if (!fuse || !equal || (variable && is(s, Parallel, Call)) || !pointwise(node->args.back(), program))
            node = {};
        }
        operations.push_back(node);
      }
      std::vector<Steps> result;
      size_t start = 0;
      for (size_t end : groups(operations, separate, live)) {
        auto statements = body.subspan(start, end - start);
        Steps steps(operations.begin() + start, operations.begin() + end);
        start = end;
        if (statements.size() == 1) {
          result.push_back({standalone(statements[0], steps[0])});
        } else if (fn.entry()) {
          result.push_back(steps);
        } else {
          for (Node s : statements) replaced.add(s->name);
          Node call = fusedCall(functions, statements, steps);
          regions[call->name] = {steps};
          result.push_back({call});
        }
      }
      return result;
    };
    // The statements of a loop or a branch form a list of their own.
    auto calls = [&](auto& calls, Nodes body, bool runs) -> Steps {
      auto inner = each(body, [&](Node s) { return replace(s, {.body = calls(calls, s->body, false)}); });
      Steps result;
      for (auto& group : fused(inner, runs)) result.push_back(group[0]);
      return result;
    };
    if (fn.entry()) regions[name] = fused(fn.body, true);
    else functions[name].body = calls(calls, fn.body, name == "main");
  }

  dropUncalled(functions, program.exports, replaced);
  program.functions = std::move(functions);
  Set<Node> removed, counts;
  if (fuse) std::tie(removed, counts) = internalArrays(program.functions, regions);

  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    auto arrays = knownArrays(program, fn);
    auto live = program.live(name);
    Set<Node> hidden;
    for (Node a : removed)
      if (!has(fn.params, a)) hidden.add(a);
    auto& entering = program.entering[name];

    auto lower = [&](auto& lower, const Steps& steps, Steps& out) -> void {
      Node first = steps[0];
      if (steps.size() > 1 && live.has(first->args[0]->name) && !hidden.has(first->args[0])) {
        // Observed intermediate results also own a length snapshot.
        for (Node s : steps) lower(lower, {s}, out);
      } else if (first->op == Filter) {
        // The library returns ordinary scan and parallel statements.
        Node to = first->args[0];
        for (Node s : compact(program, steps, live, counts.has(to) && hidden.has(to))) {
          for (Node n : walk(s))
            if (n->op == Call && program.library.has(n->name) && !program.functions.has(n->name) &&
                !helpers.has(n->name))
              helpers[n->name] = expanded(program, n->name, first->site);
          if (s->op != Scan) {
            lower(lower, {s}, out);
            continue;
          }
          Node ranks = s->args[0], own = make(Length, I32, {ranks});
          auto size = program.room(name, first->args[1]);
          program.arrays[ranks->name] = {ranks->type, size}, program.names[ranks->name] = "ranks";
          if (size.node) entering.push_back(allocation(ranks, size));
          Steps scans;
          lower(lower, {s}, scans);
          for (Node scan : scans) {  // Only the source has a length.
            Steps args(scan->args.begin(), scan->args.end());
            std::erase_if(args, [&](Node n) { return same(n, own); });
            out.push_back(replace(scan, {.args = args}));
          }
        }
      } else if (streams(first)) {
        for (Node s : Nodes(steps).drop(1)) {
          Node to = s->args[0], source = s->args[1];
          // The launch cannot compare the length of a result without storage.
          if (hidden.has(to) && !live.has(to->name) && extentOf(source, arrays) != extentOf(to, arrays))
            entering.push_back(make(Fits, {make(Capacity, I32, {source}), make(Capacity, I32, {to})}, "equal", {},
                                    s->site));
        }
        out.push_back(materialize(steps, arrays, live, hidden));
      } else {
        out.push_back(first);
      }
    };
    Steps body;
    for (auto& group : regions.at(name)) lower(lower, group, body);
    fn.body = body;
  }
  for (auto& [name, fn] : helpers) program.functions[name] = fn;
  // Without storage, a result still has a capacity.
  Table<Node, Node> sizes;
  for (Node a : removed) sizes[make(Capacity, I32, {a})] = expression(program.arrays.at(a->name).second);
  std::erase_if(program.entering.rows, [&](auto& row) { return !program.functions.has(row.first); });
  for (auto& [name, steps] : program.entering) {
    for (Node& s : steps) s = substitute(s, sizes);
    auto users = program.functions.at(name).body;
    for (Node s : steps)
      if (s->op == Fits) users.push_back(s);
    users = walk(users);
    // A temporary that nobody uses any more needs neither zeros nor storage.
    std::erase_if(steps, [&](Node s) {
      const bool unused = s->op != Fits && !has(users, s->args[0]);
      if (unused) removed.add(s->args[0]);
      return unused;
    });
    for (Node& s : steps)
      if (s->op == Let && counts.has(s->args[0]))
        s = replace(s, {.args = {{s->args[0], replace(s->args[1], {.op = Counted})}}});
  }
  std::ranges::sort(removed.rows, {}, [](Node a) { return a->name; });
  for (Node a : removed) {
    program.eliminated[a->name] = program.arrays.at(a->name);
    program.arrays.erase(a->name);
  }
  program.countOnly = {};
  for (Node a : counts) program.countOnly.add(a->name);
}
}
