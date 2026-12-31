#include "domains.hpp"

#include <functional>

#include "access.hpp"
#include "flow.hpp"
#include "streams.hpp"

namespace vg {
namespace {
using Sizes = Set<Size>;  // An empty size is only known at run time.

// The one size of this set, if it is known.
Size only(const Sizes& sizes) { return sizes.size() == 1 ? *sizes.begin() : Size{}; }

// The largest of these numbers and expressions of the CPU.
Size largest(const Sizes& sizes) {
  Size result;
  for (auto& n : sizes)
    if (n.number && (!result.number || *n.number > *result.number)) result = n;
  for (auto& n : sizes) {
    if (!n.node) continue;
    Node other = result ? expression(result) : n.node;
    result = {.node = same(other, n.node) ? n.node
                      : make(Select, I32, {make(Greater, BOOL, {n.node, other}), n.node, other})};
  }
  return result;
}

// This length as an expression of the CPU at the call. No node if the GPU computes a part of it.
Node knownBefore(Node size, Nodes steps, const Program& program, string_view name) {
  Table<Node, Node> values;  // Of numbers and lengths of temporaries so far. No node if only the GPU knows it.
  Set<> written;             // What the steps so far write.
  auto known = [&](Node x) {
    return std::ranges::none_of(walk(x), [&](Node n) {
      if (auto value = values.find(n)) return !*value;
      return is(n, Call, Sequence, Load) || (n->op == Global && written.has(n->name));
    });
  };
  auto valued = [&](Node x) { return known(x) ? substitute(x, values) : Node{}; };
  for (Node s : steps) {
    if (s->name == "scalar" && s->body.back()->op == Store) {
      auto args = s->body.back()->args;
      values[make(Load, args[2]->type, args.first(2))] = valued(args[2]);
    } else if (is(s, Declared, Map, Filter, Scan) && program.names.has(s->args[0]->name)) {
      Node size = s->op == Declared ? s->args[1] : make(Length, I32, {s->args[1]});
      values[make(Length, I32, {s->args[0]})] = s->op == Filter ? Node{} : valued(size);
    }
    for (auto& [k, mode] : program.effects(s))
      if (writes(mode)) written.add(k);
  }
  size = valued(size);
  if (!size) return {};
  Table<Node, Node> lengths;  // Of parameters, global arrays and temporaries with a constant length.
  auto live = program.live(name);
  bool device = false;
  for (Node n : walk(size))
    if (n->op == Length) {
      if (auto room = program.room(name, n->args[0])) lengths[n] = expression(room);
      device |= live.has(n->args[0]->name) && !program.names.has(n->args[0]->name);
    }
  return device ? Node{} : substitute(size, lengths);
}

struct Computed {
  Node step;
  std::vector<Node> before;
};
}

void inferLengths(Program& program, const Set<>& reached, Set<>& used) {
  auto& arrays = program.arrays;
  auto& names = program.names;
  auto& declarations = program.declarations;
  auto live = program.lengths;
  std::vector<std::pair<string_view, Function>> entries;
  Table<Node, Node> sized;    // A temporary -> the array whose length it was declared with.
  Table<Computed> computed;  // A temporary -> the declaration that computes its length and the steps before.
  Set<Node> replaced;  // Declarations that only decide lengths, because the next use replaces every zero.
  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    std::vector<Node> body;
    for (size_t i = fn.body.size(); i--;) {
      Node s = fn.body[i];
      if (s->op == Declared) computed[s->args[0]->name] = {s, {fn.body.begin(), fn.body.begin() + i}};
      else if (s->name == "declared" && defines(body, s->args[0])) replaced.add(s);
      else body.insert(body.begin(), s);
    }
    for (Node s : fn.body) {
      if (s->name != "declared") continue;
      if (s->op == Map) sized[s->args[0]] = s->args[1];
      if (!occurs(s->args[0], body)) used.erase(s->args[0]->name);
    }
    entries.push_back({name, fn});
    std::erase_if(entries.back().second.body, [](Node s) { return s->op == Declared; });
  }
  Table<Function> sources;
  for (auto& [name, fn] : program.source)
    if (reached.has(name)) sources[name] = fn;
  Flow flow = follow(sources, program.exports);
  for (auto& [name, fn] : entries)
    for (Node p : fn.params) flow.own.add(Variable{name, p->name});
  Set<> inferred;  // All of these are global.
  for (auto& [a, array] : arrays)
    if (array.second == Size{} && !computed.has(a)) inferred.add(a);
  Edges limits = flow.sources;
  for (auto& [k, found] : flow.limits) limits[k].add(found);
  Set<Variable> assigned;
  auto assign = [&](const Variable& k) {
    if (!k.function && k.name && arrays.has(*k.name)) assigned.add(k);
  };
  for (auto& [k, _] : limits) assign(k);
  for (auto& [k, _] : flow.sizes) assign(k);
  Table<Set<Node>, Node> made;  // A temporary -> what it is made from.
  for (auto& [name, fn] : entries)
    for (Node s : fn.body)
      if (is(s, Map, Filter, Scan))
        if (Node to = s->args[0]; inferred.has(to->name) && names.has(to->name)) {
          Node source = sized.get(to, s->args[1]);
          made[to].add(source);
          limits[{{}, to->name}].add(flow.variable(name, source->name));
        }

  auto alive = [&](const Variable& k) { return !k.expr && k.name && live.has({k.function, *k.name}); };
  auto variable = [&](std::optional<string_view> function, string_view a, const Edges& edges) {
    return std::ranges::any_of(reach(edges, flow.variables(function, a)), alive);
  };
  // Bounds of all values that a variable may have. An empty bound is only known at run time.
  auto bounds = [&](std::optional<string_view> function, string_view a) {
    Sizes found;
    for (auto& k : reach(limits, flow.variables(function, a))) {
      if (auto sizes = flow.sizes.find(k))
        for (auto& n : *sizes) found.add(Size{n});
      if (k.function || !k.name || !arrays.has(*k.name)) continue;
      auto& size = arrays.at(*k.name).second;
      // Those without a size are still to be inferred.
      if (computed.has(*k.name) || size != Size{}) found.add(computed.has(*k.name) ? Size{} : size);
    }
    return found;
  };
  // As above, but an array as long as another one has no known capacity if the length of that one varies.
  auto capacities = [&](std::optional<string_view> function, string_view a) {
    auto found = bounds(function, a);
    for (auto& k : reach(limits, flow.variables(function, a)))
      if (k.expr && (k.expr->op == Reshape || k.expr->args[0]->op == Length) &&
          std::ranges::any_of(reach(flow.sources, std::vector{k}), alive))
        found.add(Size{});
    return found;
  };
  // The arrays that decide the capacity of a: parameters, global arrays and those with a length of their own.
  auto origins = [&](Node a) {
    auto found = reach(made, std::vector{a});
    std::erase_if(found, [&](Node x) { return made.has(x); });
    return found;
  };
  auto rooms = [&](string_view function, Node a) {
    std::vector<std::pair<Node, Size>> result;
    for (Node x : origins(a)) {
      auto size = only(capacities(function, x->name));
      result.push_back({x, size ? size : Size{.node = make(Capacity, I32, {x})}});
    }
    return result;
  };
  // Give a temporary its capacity as soon as the length of another one or a launch needs it.
  std::function<Size(string_view, Node)> capacity = [&](string_view function, Node a) {
    auto declared = computed.find(a->name);
    if ((made.has(a) || declared) && !arrays.at(a->name).second) {
      Size size;
      if (made.has(a)) {
        Sizes sizes;
        for (auto& [x, n] : rooms(function, a)) sizes.add(computed.has(x->name) ? capacity(function, x) : n);
        size = largest(sizes);
      } else {
        size.node = knownBefore(declared->step->args[1], declared->before, program, function);
        if (!size.node)
          fail("E0202", join("The length of ", names.at(a->name), " must be known before the GPU starts. It can use "
                             "parameters, global values and lengths, but nothing that the GPU computes. Pass it as a "
                             "parameter, then the CPU waits for it"), declared->step->site);
      }
      arrays[a->name] = {a->type, size};
    }
    return program.room(function, a);
  };
  // The largest known length of an argument. Returns 0 if it depends on a parameter whose length some caller does not
  // give. For a global array that is assigned, unknown lengths are ignored here and checked at run time.
  auto bound = [&](string_view function, Node a) {
    int64_t result = 0;
    bool unknown = false;
    for (auto& n : bounds(function, a->name))
      if (n == Size{}) unknown = true;
      else result = std::max(result, n.number.value());
    auto& params = program.functions.at(function).params;
    const bool given = std::ranges::any_of(origins(a), [&](Node x) { return has(params, x); });
    return unknown && given ? 0 : result;
  };

  // Definitions may appear after consumers. Each bound grows only to an
  // existing source capacity. A selection creates a fresh extent.
  for (bool changed = true; changed;) {
    changed = false;
    for (auto& [name, fn] : entries)
      for (Node s : fn.body) {
        if (!is(s, Map, Filter, Scan)) continue;
        Node to = s->args[0], source = s->args[1];
        if (s->op == Filter && same(to, source) && reached.has(name))
          fail("E0203", "filter cannot compact in-place", s->site);
        // If the destination is a parameter, every array that it may refer to takes the length of the result.
        const bool varies = s->op == Filter || std::ranges::any_of(s->args.drop(1), [&](Node a) {
          return variable(name, a->name, flow.sources);
        });
        if (flow.projected.has({name, to->name})) {
          if (s->op == Filter)
            fail("E0103", "filter cannot replace a fixed array prefix. Use a separate array", s->site);
          // If every caller passes a prefix, use the ordinary equal-length proof (including
          // checked device counts). A shared entry may also need to publish into a whole array.
          auto origins = flow.variables(name, to->name);
          if (std::ranges::all_of(origins, [&](auto& k) { return flow.projected.has(k); })) continue;
        }
        if (made.has(to)) {
          auto differs = [&] {
            auto sizes = rooms(name, to);
            return std::ranges::any_of(sizes, [&](auto& x) { return x.second != sizes[0].second; });
          };
          if (varies || differs()) changed |= live.add({{}, to->name});
          continue;
        }
        for (auto& k : flow.variables(name, to->name)) {
          const bool fresh = !k.function && inferred.has(*k.name) && !same(to, source);
          if (fresh) {
            auto& size = arrays.at(*k.name).second;
            const auto larger = std::max(bound(name, source), size.number.value_or(0));
            changed |= larger != size.number.value_or(0);
            size = larger ? Size{larger} : Size{};
          }
          auto other = [&] {
            auto sizes = bounds(name, source->name);
            return std::ranges::any_of(sizes, [&](auto& n) { return n != arrays.at(*k.name).second; });
          };
          // An array without a declared length also takes the length of each result.
          if (varies || (fresh && (assigned.has(k) || variable(name, source->name, limits) || other())))
            changed |= live.add({k.function, *k.name});
        }
      }
  }

  std::vector<Owner> all;
  for (auto* set : {&flow.own, &assigned})
    for (auto& k : *set) all.push_back({k.function, *k.name});
  std::ranges::sort(all);
  for (auto& [function, a] : all) {
    if (variable(function, a, flow.sources)) live.add({function, a});
    if (function && !program.functions.at(*function).entry()) continue;
    auto& sizes = program.capacities[{function, a}] = {};
    for (auto& n : capacities(function, a)) sizes.add(n.number);
  }
  program.lengths = {};
  for (auto& [function, a] : live)
    if (function || arrays.has(a)) program.lengths.add({function, a});
  for (auto& [name, fn] : entries) {
    Set<Node> variables;
    for (Node a : walk(fn.body))
      if (a->op == Var && used.has(a->name)) variables.add(a);
    for (Node a : variables)
      if (made.has(a) || computed.has(a->name)) capacity(name, a);
  }
  for (auto& [key, array] : arrays) {
    if (array.second || !used.has(key)) continue;
    auto name = names.get(key, key);
    fail("E0202", join("Cannot infer capacity for ", name, ": a global array needs an input whose length the compiler "
                       "knows, or a number, as in ", name, "(16)"), declarations.get(key));
  }
  // The CPU allocates a result before it calls the entry with the temporary that decides the capacity.
  Table<Node, Node> sizes;
  for (auto& [a, array] : arrays)
    if (array.second && names.has(a)) sizes[make(Capacity, I32, {var(array.first, a)})] = expression(array.second);
  for (auto& [name, fn] : program.functions)
    if (fn.stage == "cpu") {
      fn.body = each(fn.body, [&](Node s) { return substitute(s, sizes); });
      program.source[name] = fn;
    }

  for (auto& [name, fn] : entries) {
    // A temporary starts with zeros in every call. Its declaration is a launch only if its length varies.
    std::erase_if(fn.body, [&](Node s) {
      return s->name == "declared" && (replaced.has(s) || !live.has({{}, s->args[0]->name}));
    });
    program.functions[name] = program.source[name] = fn;
    auto& entering = program.entering[name];
    Set<Node> started;
    for (Node a : walk(fn.body)) {
      if (a->op != Var || !names.has(a->name) || !declarations.has(a->name) || !started.add(a)) continue;
      auto& size = arrays.at(a->name).second;
      const bool zeros = !defines(fn.body, a);
      if (size && (zeros || size.node)) entering.push_back(allocation(a, size, zeros, declarations.at(a->name)));
    }

    Set<Node> checks;
    Table<Node, Node> origin;
    for (Node s : fn.body) {
      if (s->op == Reduce && reached.has(name) && s->name != "sum")
        for (Node a : s->args.skip(1).drop(1))
          if (variable(name, a->name, flow.sources))
            fail("E0202", join(s->name, " requires fixed-length arrays"), s->site);
      if (!is(s, Map, Filter, Scan)) continue;
      Node to = s->args[0], source = s->args[1];
      origin[to] = origin.get(source, source);  // Scratch storage may exceed what this call needs.
      if (!same(to, source) && (!made.has(to) || sized.has(to)) && variable(name, to->name, flow.sources)) {
        Node room = make(Capacity, I32, {origin[to]}), own = make(Capacity, I32, {to});
        if (!same(room, own))
          checks.add(make(Fits, {room, own}, flow.projected.has({name, to->name}) ? "mixed" : "", {}, s->site));
      }
    }
    entering.insert(entering.end(), checks.begin(), checks.end());
  }
}

void inlineScalars(Program& program) {
  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    auto live = program.live(name);
    Set<> slots;  // Each of these scalar results is written once.
    std::vector<Node> counts, body;
    for (Node s : fn.body)
      if (s->op == Parallel) counts.push_back(s->args[1]);

    auto stable = [&](Node x, Node to, Nodes later) {
      auto reads = program.effects(x);
      for (Node n : walk(x))
        if (n->op == Axis) reads.add(n->args[0]->name, "size");
      auto written = overwritten(later, to->name);
      return std::ranges::all_of(reads, [&](auto& read) {
        auto& [k, mode] = read;
        return mode == "size" ? !live.has(k) : (program.values.has(k) || slots.has(k)) && !written.has(k);
      });
    };

    Table<Node, Node> values;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      Node s = values.empty() ? fn.body[i] : substitute(fn.body[i], values);
      Node to = s->op == Reduce ? s->args[0] : s->name == "scalar" ? s->body[0]->args[0] : Node{};
      if (to && to->type->array() && !has(fn.params, to) && program.arrays.has(to->name)) {
        slots.add(to->name);
        if (s->op != Reduce) {
          Node expr = s->body[0]->args.back(), value = make(Load, expr->type, {to, number(0)}), size = anyLayer(expr);
          // Bound substitution growth for chains such as x = y+y. No launch size can call a function.
          if (walk(size).size() <= 64 && stable(size, to, Nodes(fn.body).skip(i + 1)) &&
              !(contains(size, Call) && occurs(value, counts))) {
            values[value] = size;
            if (same(size, expr)) {
              program.arrays.erase(to->name);
              continue;
            }
          }
        }
      }
      body.push_back(s);
    }
    if (values.empty()) continue;
    fn.body = body;
    program.source[name] = fn;
  }
}

void bindScalars(Program& program) {
  Table<Node, Node> scalars;
  std::vector<Node> initial;
  for (Node target : scalarOutputs(program)) {
    if (target->type->array()) continue;
    Node array = scalars[target] = var(arrayOf(target->type), target->name);
    program.arrays[array->name] = {array->type, {1}};
    initial.push_back(make(Store, {array, number(0), program.values.at(target->name)}));
    program.values.erase(target->name);
  }
  if (scalars.empty()) return;
  if (!program.exports.empty()) program.startup = program.startup + initial;

  auto bind = [&](auto& bind, Node node) -> Node {
    auto change = [&](Node n) { return bind(bind, n); };
    if (node->op == Global)
      if (auto array = scalars.find(node)) return make(Load, node->type, {*array, number(0)});
    if (is(node, Assign, Store))
      if (auto array = scalars.find(node->args[0]))
        return make(Store, {*array, node->op == Assign ? number(0) : node->args[1], change(node->args.back())});
    return rebuilt(node, change);
  };
  auto all = [&](Nodes steps) { return each(steps, [&](Node s) { return bind(bind, s); }); };
  for (auto& [name, fn] : program.functions) fn.body = (name == "main" ? Nodes(initial) : Nodes()) + all(fn.body);
  for (auto& [_, steps] : program.entering) steps = all(steps);
}

void bindLengths(Program& program) {
  struct Binding {
    Owner owner;
    Node array, packet;
  };
  const bool vulkan = program.target == "vulkan";
  std::deque<Binding> packets;
  // Helpers come first, so that a launch sees which lengths they read.
  std::vector<string_view> order;
  for (bool entry : {false, true})
    for (auto& [name, fn] : program.functions)
      if (fn.entry() == entry && fn.stage == "gpu") order.push_back(name);

  for (auto name : order) {
    auto& fn = program.functions.at(name);
    const auto owner = fn.owner.empty() ? name : fn.owner;
    auto live = program.live(owner);
    std::vector<Node> before;
    // Arrays with the same number in `extents` have equal lengths, because one launch wrote them or because they were
    // compared. If the device compared them, `counts` holds the packet with the common count.
    Table<int, Node> extents;
    Table<Node, int> counts;
    int last = 0;

    auto packet = [&](Node a) {
      Owner key{has(program.functions.at(owner).params, a) ? std::optional(owner) : std::nullopt, {}};
      for (auto& p : packets)
        if (p.owner == key && same(p.array, a)) return p.packet;
      return packets.emplace_back(key, a, program.temporary(text("vgLength_", a->name), {})).packet;
    };
    auto bind = [&](auto& bind, Node node) -> Node {
      auto change = [&](Node n) { return bind(bind, n); };
      if (node->op == Publish) {
        auto args = each(node->args.drop(1), packet);
        args.push_back(change(node->args.back()));
        return replace(node, {.args = args});
      }
      if (node->op == Length && live.has(node->args[0]->name)) return make(DeviceLength, I32, {packet(node->args[0])});
      if (node->op == Store && live.has(node->args[0]->name)) packet(node->args[0]);  // A new version may need it.
      return rebuilt(node, change);
    };
    // The device takes a live count from its packet. The host knows the others.
    auto lower = [&](Node loop, std::vector<Node>& out) {
      std::vector<Node> published;
      for (Node n : walk(loop))
        if (n->op == Publish)
          for (Node a : n->args.drop(1)) published.push_back(a);
      auto publish = [&] {
        ++last;
        for (Node a : published) extents[a] = last;
      };
      if (!is(loop, Parallel, Scan, Reduce) || loop->args[1]->op != Length) {
        out.push_back(bind(bind, loop));
        return publish();
      }
      auto sizes = loop->args.skip(1);
      auto body = each(loop->body, [&](Node s) { return bind(bind, s); });
      Node to = loop->name == "map" || loop->op == Scan ? loop->body.back()->args[0] : Node{}, source;
      Table<Node, int> sources;
      for (Node size : sizes) {
        Node a = size->args[0];
        if (!extents.has(a)) extents[a] = ++last;
        sources.add(extents[a], size);
        if (!source && live.has(a->name)) source = a;
      }
      int common = sources.begin()->first;
      const bool hosted = !source && (!to || !live.has(to->name));
      if (sources.size() > 1 && !hosted) {
        std::vector<Node> lengths;
        for (auto& [e, size] : sources) {
          auto count = counts.find(e);
          lengths.push_back(count ? make(DeviceLength, I32, {*count}) : bind(bind, size));
        }
        Node n = lengths[0];
        for (Node other : Nodes(lengths).skip(1))
          n = make(CheckedCount, I32, {faultBuffer(program), n, other}, {}, {}, loop->site);
        auto [count, check] = publishCount(program, n);
        counts[common = ++last] = count;
        for (auto& [_, e] : extents)
          if (sources.has(e)) e = common;
        out.push_back(check);
      }
      publish();
      if (to) extents[to] = common;
      if (hosted) return out.push_back(replace(loop, {.body = body}));
      if (!source) source = sizes[0]->args[0];
      // After a difference the checked count is zero, while each array still has a length.
      Node count = counts.has(common) ? counts.at(common) : packet(source);
      // The host chooses groups of a reduction from the capacity. The shader stops at the exact count.
      Node size = loop->op == Reduce ? make(DeviceLength, I32, {count}, source->name)
                  : make(Indirect, I32, {count, to && live.has(to->name) ? packet(to) : count}, source->name);
      out.push_back(replace(loop, {.args = {{loop->args[0], size}}, .body = body}));
    };

    Set<Node> results;
    if (auto steps = program.source.find(name); fn.entry() && steps)
      for (Node s : steps->body)
        if (is(s, Map, Filter, Scan) && !same(s->args[0], s->args[1]) && live.has(s->args[0]->name) &&
            (has(fn.params, s->args[0]) || program.arrays.has(s->args[0]->name)))
          results.add(s->args[0]);
    if (vulkan) {
      std::vector<Node> body;
      for (Node loop : fn.body) lower(loop, body);
      fn.body = body;
    }
    if (!fn.entry()) continue;
    Set<> used, written;
    for (Node s : fn.body)
      for (auto& [k, mode] : program.effects(s)) (writes(mode) ? written : used).add(k);
    // Only shaders read lengths from packets.
    for (Node a : results) {
      Node grow = make(Grow, INTEGERS, {a});
      before.push_back(vulkan ? make(Let, {packet(a), grow}) : grow);
    }
    for (auto& [key, a, p] : packets)
      if ((!key.first || key.first == name) && !results.has(a) &&
          (used.has(p->name) || written.has(p->name) || written.has(a->name)))
        before.push_back(make(Let, {p, make(Packet, p->type, {a})}));
    auto& entering = program.entering[name];
    entering.insert(entering.end(), before.begin(), before.end());
  }
}
}
