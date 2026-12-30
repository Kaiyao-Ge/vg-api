#include "elements.hpp"

#include "access.hpp"
#include "flow.hpp"
#include "versions.hpp"

namespace vg {
namespace {
bool plain(Node loop) { return loop->op == Parallel && among(loop->name, "", "map"); }

// How a loop uses an array.
struct Accesses {
  int own = 0;         // Loads of the element of the iteration, and stores of the whole element.
  bool other = false;  // Any other use of the contents.
};
Accesses accesses(const Program& program, Node loop, Node array, Nodes nodes) {
  Accesses result;
  auto visit = [&](auto& visit, Node n) -> void {
    if (is(n, Load, Store) && same(n->args[0], array) && same(n->args[1], loop->args[0]) && n->name.empty()) {
      ++result.own;
      for (Node x : n->args.skip(2)) visit(visit, x);
      return;
    }
    result.other |= same(n, array) || (n->op == Call && capturedReads(program, n).has(array->name));
    for (Node x : operands(n) + n->body) visit(visit, x);
  };
  for (Node n : nodes) visit(visit, n);
  return result;
}

// Returns true if this statement stores the whole element that has the index of the iteration. An image rounds the
// values that it stores, so its elements never count.
bool element(Node s, Node loop, Node array) {
  return s->op == Store && s->name.empty() && !array->type->image() && same(s->args[0], array) &&
         same(s->args[1], loop->args[0]);
}

// The arrays whose own element a statement of the loop body stores in every iteration.
Set<Node> stored(Node loop) {
  Set<Node> result;
  for (Node s : loop->body)
    if (s->op == Store && s->args[0]->op == Var && element(s, loop, s->args[0])) result.add(s->args[0]);
  return result;
}

// Later reads and stores use a local variable from the first store on. What precedes it reads the old value.
Node forwarded(Program& program, Node loop) {
  if (!plain(loop) || contains(loop, Return)) return loop;
  std::vector<Node> body(loop->body.begin(), loop->body.end());
  for (Node a : stored(loop)) {
    size_t first = 0;
    while (!element(body[first], loop, a)) ++first;
    auto [own, other] = accesses(program, loop, a, Nodes(body).skip(first + 1));
    auto before = program.effects(make(Block, {}, {}, Nodes(body).first(first)));
    if (!own || other || writes(before.get(a->name))) continue;
    Node store = body[first], value = program.temporary(a->name, {}, a->type->element);
    auto change = [&](auto& change, Node n) -> Node {
      n = rebuilt(n, [&](Node x) { return change(change, x); });
      if (!is(n, Load, Store) || !same(n->args[0], a)) return n;
      if (n->op == Load) return value;
      store = n;
      return make(Assign, {value, n->args[2]}, {}, {}, n->site);
    };
    body[first] = make(Let, {value, store->args[2]}, {}, {}, store->site);
    for (size_t i = first + 1; i < body.size(); ++i) body[i] = change(change, body[i]);
    body.push_back(replace(store, {.args = store->args.first(2) + Nodes{value}}));
  }
  return replace(loop, {.body = body});
}

// Finds the arrays whose contents somebody may still read, from the end of each function to its start. A variable
// stands for its own value, so a write to one name never changes what another one needs.
struct Readers {
  using Arrays = Set<Variable>;
  Program& program;
  const Set<>& joined;
  const Flow flow = follow(program.functions, program.exports);
  Table<Arrays> exits = {};  // What the callers of a function may read after it.
  struct Summary {
    Arrays reads, overwrites;
  };
  Table<Summary> summaries = {};
  bool record = false;  // Extend `exits`.
  Demands* calls = nullptr;

  // Where control goes at a break, a continue and a return.
  struct Targets {
    Arrays leave, next, exit;
    Table<Arrays, const Op*>& loops;  // What each loop may read, as far as known. This keeps nested loops fast.
  };

  Arrays globals() const {
    Arrays result;
    for (auto& [name, _] : program.arrays) result.add({{}, name});
    return result;
  }

  // Returns true if the range is certainly that of the array.
  bool whole(string_view name, Node loop, Node a) const {
    auto order = overwrites(loop, a);
    return order && std::ranges::any_of(loop->args.skip(1), [&](Node n) {
      return covers(program, name, n, a, *order) == true;
    });
  }

  // The parts of an expression run from left to right, and its statements before them. It reads the arrays that it
  // names after all of them, as in s[f(&s)].
  void read(string_view name, Node node, Arrays& live) {
    if (node->op == Call && program.functions.has(node->name)) return call(name, node, live, false);
    auto add = [&](Node n) {
      if (n->type->array() && n->op == Var) live.add(flow.variable(name, n->name));
    };
    add(node);
    const auto parts = operands(node), steps = node->body + parts;
    for (Node n : parts) add(n);
    for (size_t i = steps.size(); i--;) read(name, steps[i], live);
  }

  void call(string_view name, Node node, Arrays& live, bool statement) {
    auto& callee = program.functions.at(node->name);
    auto argument = [&](const Variable& v) -> std::optional<Variable> {
      if (!v.function) return v;
      for (size_t i = 0; i < callee.params.size(); ++i)
        if (callee.params[i]->name == v.name && node->args[i]->op == Var)
          return flow.variable(name, node->args[i]->name);
      return {};
    };
    if (!callee.external) {
      auto [reads, overwrites] = summary(node->name);
      if (record) {
        Arrays after;
        for (auto& v : live)
          if (!v.function) after.add(v);
        for (Node p : callee.params) {
          Variable own{node->name, p->name};
          auto a = argument(own);
          if (callee.writable.has(p->name) && (!a || live.has(*a))) after.add(own);
        }
        exits[node->name].add(after);
        if (calls)
          if (auto demand = calls->find(node.at))
            for (auto& v : after)
              if (v.function) demand->here.add(*v.name);
      }
      // A call in an expression does not always run.
      for (auto& v : overwrites)
        if (auto a = argument(v); a && statement) live.erase(*a);
      for (auto& v : reads)
        if (auto a = argument(v)) live.add(*a);
    }
    for (size_t i = node->args.size(); i--;)
      if (callee.external || node->args[i]->op != Var) read(name, node->args[i], live);
  }

  void statements(string_view name, Nodes body, Arrays& live, const Targets& to) {
    for (size_t i = body.size(); i--;) statement(name, body[i], live, to);
  }

  void statement(string_view name, Node s, Arrays& live, const Targets& to) {
    if (is(s, Return, Break, Continue)) {
      live = s->op == Return ? to.exit : s->op == Break ? to.leave : to.next;
      for (Node n : s->args) read(name, n, live);
    } else if (s->op == If) {
      auto [yes, no] = branches(s);
      auto other = live;
      statements(name, yes, live, to), statements(name, no, other, to);
      live.add(other);
      read(name, s->args[0], live);
    } else if (is(s, For, While)) {
      const auto after = live;
      const bool counts = s->op == For;
      live.add(to.loops.get(s.at));
      size_t known;
      do {
        known = live.size();
        read(name, s->args[counts], live);
        auto next = live;
        if (counts) statement(name, s->args[2], next, to);
        auto round = next;
        statements(name, s->body, round, {after, next, to.exit, to.loops});
        live.add(round);
      } while (known != live.size());
      to.loops[s.at] = live;
      if (counts) statement(name, s->args[0], live, to);
    } else if (is(s, Block, Sequence)) {
      for (Node n : s->args) statement(name, n, live, to);
      statements(name, s->body, live, to);
    } else if (s->op == Call && program.functions.has(s->name)) {
      call(name, s, live, true);
    } else if (is(s, Let, Assign) && s->args[0]->op == Var && s->args[0]->type->array()) {
      live.erase(flow.variable(name, s->args[0]->name));
      read(name, s->args[1], live);
    } else {
      // A store keeps the other elements, so it neither reads the array nor replaces it.
      read(name, is(s, Let, Store) ? replace(s, {.args = s->args.skip(1)}) : s, live);
    }
  }

  void launch(string_view name, Node loop, Arrays& live) const {
    for (Node a : stored(loop))
      if (plain(loop) && whole(name, loop, a)) live.erase(flow.variable(name, a->name));
    for (auto& [array, mode] : program.effects(loop))
      if (mode.starts_with("read")) live.add(flow.variable(name, array));
  }

  // What the function may read, if `live` is what somebody may read after it.
  Arrays before(string_view name, Arrays live) {
    auto& fn = program.functions.at(name);
    Table<Arrays, const Op*> loops;
    const Targets to{{}, {}, live, loops};
    if (fn.entry())
      for (size_t i = fn.body.size(); i--;) launch(name, fn.body[i], live);
    statements(name, fn.entry() ? program.entering.get(name) : fn.body, live, to);
    return live;
  }

  Summary summary(string_view name) {
    if (auto known = summaries.find(name)) return *known;
    auto all = globals();
    for (Node p : program.functions.at(name).params)
      if (p->type->array()) all.add({name, p->name});
    summaries[name] = {all, {}};  // For a recursive call.
    const bool outer = std::exchange(record, false);
    Summary result{before(name, {}), {}};
    auto kept = before(name, all);
    for (auto& v : all)
      if (!kept.has(v)) result.overwrites.add(v);
    record = outer;
    return summaries[name] = result;
  }

  // Follow the calls from where the program starts.
  void follows() {
    if (program.exports.empty()) {
      if (program.functions.has("main")) exits["main"];
      else exits[""] = globals();  // A program of loops shows its last image.
    }
    Arrays shared;  // Any export can follow.
    for (auto name : program.exports)
      for (auto& v : summary(name).reads)
        if (!v.function) shared.add(v);
    for (auto name : program.exports) {
      exits[name] = shared;
      for (Node p : program.functions.at(name).params) exits[name].add({name, p->name});
    }
    record = true;
    auto size = [&] {
      size_t total = exits.size();
      for (auto& [_, live] : exits) total += live.size();
      return total;
    };
    for (size_t known = 0; known != size();) {
      known = size();
      for (size_t i = 0; i < exits.size(); ++i) {
        auto [name, live] = exits.rows[i];
        if (!program.functions.at(name).entry()) before(name, live);
      }
    }
  }

  // The loop without the stores that nobody reads.
  Node needed(string_view name, Node loop, const Arrays& live) const {
    if (!plain(loop)) return loop;
    auto dynamic = program.live(name);
    auto body = loop->body;
    std::vector<Node> result;
    for (size_t i = 0; i < body.size(); ++i) {
      Node s = body[i], a = s->op == Store ? s->args[0] : Node{};
      bool unread = a && a->op == Var && element(s, loop, a) && !live.has(flow.variable(name, a->name)) &&
                    !dynamic.has(a->name);
      if (unread) {
        auto [own, other] = accesses(program, loop, a, body.skip(i + 1));
        unread = !own && !other;
      }
      // The launch still reports a range that exceeds an array.
      auto safe = [&](Node array) { return joined.has(name) || whole(name, loop, array); };
      if (!unread || !safe(a)) result.push_back(s);
      else if (mayFail(program, s->args.skip(2)) || !std::ranges::all_of(directArrays(loop, s->args.skip(2)), safe))
        result.push_back(make(Let, {program.temporary(a->name, {}, a->type->element), s->args[2]}, {}, {}, s->site));
    }
    Node changed = replace(loop, {.body = result});
    // A launch without any effect stays as it is.
    const auto uses = program.effects(changed);
    return std::ranges::any_of(uses, [](auto& use) { return writes(use.second); }) ? changed : loop;
  }

  // A partial write needs the old pixels only if somebody needs the result. Follow all uses of a
  // local image through writable arguments. One reader anywhere keeps the whole connected group.
  void images() const {
    Table<size_t, Variable> first;
    for (auto& [name, fn] : program.functions) {
      if (!fn.entry() || fn.body.size() != 1 || program.exports.has(name) || !program.entering.get(name).empty()) continue;
      Node loop = fn.body.front();
      auto targets = colors(loop);
      if (targets.size() < 2 || loop->args[3]->op != Var) continue;
      auto anchor = std::ranges::find_if(fn.params, [&](Node p) { return same(p, targets.front()); });
      if (anchor == fn.params.end()) continue;
      for (Node p : fn.params)
        if (has(Nodes(targets).skip(1), p) && !occurs(p, loop->body) && !occurs(p, loop->args.first(3)))
          first[{name, p->name}] = anchor - fn.params.begin();
    }
    if (first.empty()) return;
    Edges links;
    Arrays keep;
    for (auto& [owner, fn] : program.functions) {
      if (fn.stage != "cpu") continue;
      auto nodes = walk(fn.body);
      Set<> changed;
      for (Node s : nodes)
        if (s->op == Assign) changed.add(assignedVariable(s)->name);
      for (auto& [param, actuals] : flow.borrowed)
        if (!program.functions.at(*param.function).entry())
          for (auto& v : actuals)
            if (v.function == owner) changed.add(*v.name);

      // A previous allocation of identical, immutable dimensions already checks capacity. It must
      // also be the first target of every draw, so removing an image cannot hide a size mismatch.
      Table<Nodes> sizes;
      for (Node s : fn.body) {
        if (s->op != Let || s->args[1]->op != Allocate || s->args[0]->type->name != "Image") continue;
        auto args = s->args[1]->args;
        if (args.size() == 3 && !changed.has(s->args[0]->name) && std::ranges::all_of(args.first(2), [&](Node n) {
              return n->op == Literal || (n->op == Var && !changed.has(n->name));
            })) sizes[s->args[0]->name] = args.first(2);
      }
      auto use = [&](auto& use, Node s) -> void {
        auto args = s->args;
        if (s->op == Var && s->type->image()) keep.add(flow.variable(owner, s->name));
        if (s->op == Let && sizes.has(args[0]->name)) return;
        if (s->op == Clear && args[0]->op == Var && std::ranges::all_of(walk(args[1]), [](Node n) {
              return is(n, Literal, Cast, Construct);
            })) return;
        auto callee = s->op == Call ? program.functions.find(s->name) : nullptr;
        for (size_t i = 0; i < args.size(); ++i) {
          Node a = args[i];
          if (callee && a->type->image()) {
            Variable param{s->name, callee->params[i]->name};
            if (auto index = first.find(param)) {
              Node base = args[*index];
              if (a->op == Var && base->op == Var && sizes.has(a->name) && sizes.has(base->name) &&
                  sizes.index(base->name) < sizes.index(a->name) && same(sizes.at(base->name), sizes.at(a->name))) {
                auto v = flow.variable(owner, a->name);
                links[param].add(v), links[v].add(param);
                continue;
              }
              keep.add(param);
            }
          }
          use(use, a);
        }
        for (Node n : s->body) use(use, n);
      };
      for (Node s : fn.body) use(use, s);
    }
    for (auto& v : reach(links, std::vector<Variable>(keep.begin(), keep.end()))) links.erase(v);
    if (links.empty()) return;

    auto functions = program.functions;
    for (auto& [owner, fn] : functions) {
      auto gone = [&](Node n) { return n->op == Var && links.has({owner, n->name}); };
      if (fn.entry()) {
        if (!std::erase_if(fn.params, gone)) continue;
        Node loop = fn.body.front();
        std::vector<Node> targets, fields;
        for (size_t i = 0; Node image : colors(loop)) {
          if (!gone(image)) fields.push_back(number(i));
          else fn.writable.erase(image->name);
          ++i;
        }
        // Evaluate the entire record once, including checks in fields with no storage.
        auto emit = [&](auto& emit, Node s) -> Node {
          if (s->op == Emit) return replace(s, {.args = s->args + Nodes(fields)});
          return rebuilt(s, [&](Node n) { return emit(emit, n); });
        };
        for (Node a : loop->args)
          if (!gone(a)) targets.push_back(a);
        fn.body = {replace(loop, {.args = targets, .body = each(loop->body, [&](Node n) { return emit(emit, n); })})};
      } else if (fn.stage == "cpu") {
        auto cut = [&](auto& cut, Node s) -> Node {
          if (is(s, Let, Clear) && gone(s->args[0])) return make(Block, {});
          s = rebuilt(s, [&](Node n) { return cut(cut, n); });
          if (s->op != Call || !std::ranges::any_of(s->args, gone)) return s;
          std::vector<Node> args;
          for (Node a : s->args)
            if (!gone(a)) args.push_back(a);
          return replace(s, {.args = args});
        };
        fn.body = each(fn.body, [&](Node s) { return cut(cut, s); });
      }
    }
    program.functions = functions;
  }
};
}

void resultDemand(Program& program, Demands& calls) {
  const Set<> joined;
  Readers readers{program, joined};
  readers.calls = &calls;
  readers.follows();
  for (auto& [call, demand] : calls)
    if (auto live = readers.exits.find(call->name))
      for (auto& v : *live)
        if (v.function) demand.combined.add(*v.name);
}

void keepElements(Program& program, const Set<>& joined) {
  if (!program.merge) return;
  for (auto& [name, fn] : program.functions)
    if (fn.entry()) fn.body = each(fn.body, [&](Node loop) { return forwarded(program, loop); });
  auto functions = program.functions;
  Readers readers{program, joined};
  readers.follows();
  for (auto& [name, live] : readers.exits) {
    auto& fn = functions.at(name);
    if (!fn.entry()) continue;
    for (size_t i = fn.body.size(); i--;) {
      fn.body[i] = readers.needed(name, fn.body[i], live);
      readers.launch(name, fn.body[i], live);
    }
  }
  program.functions = functions;
  readers.images();
}
}
