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
};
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
}
}
