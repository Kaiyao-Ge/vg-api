#include "join.hpp"

#include "access.hpp"
#include "disjoint.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "versions.hpp"

namespace vg {
namespace {
// In one launch. The analysis compares all accesses. A CPU slows down if a loop runs through more large arrays at once
// than its caches and prefetchers follow (measured: 12 arrays are as fast as separate loops, 16 take 2.7 times as long).
constexpr size_t mostArrays = 12, mostLoops = 16;

// Returns true if the CPU can evaluate the expression before a launch that precedes it.
bool movable(Node expr) {
  return std::ranges::all_of(walk(expr), [](Node n) {
    // The launch may report an error, and a division by zero must not come first.
    if (is(n, Div, Mod)) return n->type != I32 || (n->args[1]->op == Literal && integer(n->args[1]) > 0);
    if (n->op == Builtin) return !among(n->name, "nextFrame", "textAt");  // One ends the frame, the other can fail.
    return is(n, Var, Global, Literal, Cast, Neg, Not, BitNot, Add, Sub, Mul, BitAnd, BitOr, BitXor, ShiftLeft,
              ShiftRight, Less, LessEqual, Greater, GreaterEqual, Equal, NotEqual, Select, Member, Construct, Length,
              Axis);
  });
}

// Returns true if the loop reads an array that a parameter holds after it has written the same array by another name.
// The parameter still has the old contents then.
bool readsOld(Node loop, const Table<Node, Node>& bindings) {
  Set<Node> written;
  auto alias = [&](Node a) {
    Node array = bindings.get(a, a);
    return std::ranges::any_of(written, [&](Node w) { return !same(w, a) && same(bindings.get(w, w), array); });
  };
  auto visit = [&](auto& visit, Node node) -> bool {
    if (is(node, For, While))  // The next pass reads what this one has written.
      for (Node n : walk(node))
        if (n->op == Store) written.add(n->args[0]);
    for (Node n : operands(node) + node->body)
      if (visit(visit, n)) return true;
    if (node->op == Store) written.add(node->args[0]);
    return node->type->array() && node->op == Var && alias(node);
  };
  return std::ranges::any_of(loop->body, [&](Node s) { return visit(visit, s); });
}

// One loop, or several that were joined. It uses the array variables of the caller and has scalar parameters of its
// own.
struct Group {
  std::vector<Node> steps;         // The original statements.
  Node loop = {};                  // Without the checks that `tests` cover.
  std::vector<Node> ranges = {};   // The extents of its axes, as expressions of the caller.
  Set<Node> tests = {};            // If they hold, the ranges are equal and the checks that `loop` lacks pass.
  Table<Node, Node> params = {};   // Each parameter and its argument.
  Table<Set<std::optional<int64_t>>, Node> sizes = {};  // Possible capacities of the array parameters.
  Set<Node> renewed = {};          // The arrays that move to new storage, because the loop still reads old elements.
  const Site* site = nullptr;      // The call that an error names.
  bool checked = false;            // A subscript can still fail.
  bool natural = false;            // The launch certainly accepts the range.
};

struct Joiner {
  Program& program;
  string_view name;
  const Function fn = program.functions.at(name);
  const Table<Array> fixed = program.fixed(name);
  const Set<> live = program.live(name);
  Set<> joined = {};   // The functions that some calls no longer need.
  Set<> created = {};  // The functions that launch several loops as one.

  std::optional<int64_t> known(Node n) const {
    if (n->op == Literal) return integer(n);
    if (is(n, Length, Axis)) {
      const auto array = n->args[0]->name;
      auto sides = program.shapes.find(array);
      if (!fixed.has(array)) return {};
      return n->op == Axis && sides ? sides->at(n->name[0] - '0') : fixed.at(array).second.number;
    }
    if (!is(n, Add, Sub, Mul)) return {};
    auto a = known(n->args[0]), b = known(n->args[1]);
    if (!a || !b) return {};
    int64_t value;
    if (n->op == Add ? __builtin_add_overflow(*a, *b, &value)
        : n->op == Sub ? __builtin_sub_overflow(*a, *b, &value)
                       : __builtin_mul_overflow(*a, *b, &value)) return {};
    if (n->type == I32 && (value < INT32_MIN || value > INT32_MAX)) return {};
    return value;
  }

  // Returns true if no axis of this range is negative and an int holds the number of elements. A launch then accepts it,
  // unless the device has a lower limit.
  bool natural(Node count) const {
    auto sides = axes(count);
    if (is(sides[0], Length, Axis) && (sides.size() == 1 || same(count, shape(sides[0]->args[0])))) return true;
    int64_t total = 1;
    return std::ranges::all_of(sides, [&](Node n) {
      auto side = known(n);
      return side && *side >= 0 && !__builtin_mul_overflow(total, *side, &total) && total <= INT32_MAX;
    });
  }

  // Returns true if the CPU knows this value. It may have to wait for any other value, such as an int that holds the
  // length of a filter result.
  bool ready(Node n) const {
    if (is(n, Length, Axis)) return !live.has(n->args[0]->name);
    return n->op == Literal || (is(n, Add, Sub, Mul) && std::ranges::all_of(n->args, [&](Node a) { return ready(a); }));
  }

  // Adds a comparison unless it certainly holds. Returns false if it certainly fails or would have to wait.
  bool require(Set<Node>& tests, Node test) const {
    auto a = known(test->args[0]), b = known(test->args[1]);
    if (same(test->args[0], test->args[1])) return true;
    if (a && b) return test->op == Equal ? *a == *b : test->op == LessEqual ? *a <= *b : *a >= *b;
    tests.add(test);
    return std::ranges::all_of(test->args, [&](Node n) { return ready(n); });
  }

  // Returns true if no iteration stores into an element that another one stores or, with `loads`, reads.
  bool separate(Node loop, Node array, bool loads) const {
    auto uses = program.effects(loop);
    Set<Node> steady;
    for (Node n : walk(loop)) {
      if (n->op == Var && uses.get(n->name) == "read") steady.add(n);
      if (loads && n->op == Call && capturedReads(program, n).has(array->name)) return false;
    }
    return disjoint(loop, array, steady, loads);
  }

  // The loop that this statement launches. Returns std::nullopt if it cannot be joined with others.
  std::optional<Group> single(Node step) const {
    auto entry = step->op == Call ? program.functions.find(step->name) : nullptr;
    if (step->op == Call && (!entry || !entry->entry() || entry->body.size() != 1 ||
                             !program.entering.get(step->name).empty() || !std::ranges::all_of(step->args, movable)))
      return {};
    Node loop = entry ? entry->body[0] : step;
    if (loop->op != Parallel || !among(loop->name, "", "map")) return {};
    auto unknown = program.live(entry ? step->name : name);
    for (auto& [key, mode] : program.effects(loop))
      if (unknown.has(key) || (writes(mode) && program.values.has(key))) return {};
    for (Node n : walk(loop))
      if (is(n, Return, Publish) || (n->type->resource() && n->type->name != "Array")) return {};

    Group group{.steps = {step}, .site = step->site};
    Table<Node, Node> outer, inner;
    for (size_t i = 0; entry && i < entry->params.size(); ++i) {
      Node p = entry->params[i], a = step->args[i];
      if (p->type->array() && a->op != Var) return {};
      outer[p] = a;
      inner[p] = a->op == Var ? a : program.temporary(p->name, {}, p->type);
      if (a->op == Var && !has(fn.params, a) && program.arrays.has(a->name)) continue;
      group.params[inner[p]] = a;
      if (p->type->array()) group.sizes.add(a, program.capacities.get({step->name, p->name}));
    }
    if (readsOld(loop, outer)) return {};
    // The names of the loop must differ from those of the caller and of the other loops.
    auto rename = [&](Node v) { inner[v] = program.temporary(v->name, {}, v->type); };
    for (Node n : axes(loop->args[0])) rename(n);
    for (Node n : walk(loop->body))
      if (n->op == Let) rename(n->args[0]);

    Node count = loop->args[1], range = substitute(count, outer);
    group.ranges = axes(range), group.natural = natural(range);
    auto holds = [&](Node test) { return require(group.tests, substitute(test, outer)); };
    // A joined launch has only the first loop's site. Cover every original dispatch check before changing it, even
    // when the range itself might fail. A per-element check would report a different error, and too late.
    for (Node a : directArrays(loop, loop->body))
      if (!holds(make(LessEqual, BOOL, {count, make(Length, I32, {a})}))) return {};
    for (Node length : loop->args.skip(2)) {
      // A map requires equal shapes.
      auto sides = [](Node n) { return axes(n->op == Length ? shape(n->args[0]) : n); };
      auto expected = sides(count), found = sides(length);
      if (expected.size() != found.size()) return {};
      for (size_t k = 0; k < found.size(); ++k)
        if (!holds(make(Equal, BOOL, {expected[k], found[k]}))) return {};
    }
    group.loop = loop;
    if (auto [plain, tests] = unchecked(loop, 2); !tests.empty()) {
      auto before = group.tests;
      if (std::ranges::all_of(tests, holds)) group.loop = plain;
      else group.tests = before;
    }
    group.checked = mayFail(program, {group.loop});
    group.loop = substitute(replace(group.loop, {.args = group.loop->args.first(2), .name = ""}), inner);
    for (Node n : walk(group.loop)) {
      if (n->op != Store || group.renewed.has(n->args[0])) continue;
      if (!separate(group.loop, n->args[0], false)) return {};  // The launch would have to track the writers.
      if (!separate(group.loop, n->args[0], true)) group.renewed.add(n->args[0]);
    }
    return group;
  }

  // Puts the next loop behind the others if this keeps all results and errors.
  bool append(Group& group, const Group& next) const {
    if (group.steps.size() == mostLoops) return false;
    // The first error must be the one that the first of the original loops reports.
    if (next.checked && (group.checked || !group.natural)) return false;
    // The old and the new storage of all these arrays would exist at the same time.
    if (!group.renewed.empty() && !next.renewed.empty()) return false;
    auto before = program.effects(group.loop), after = program.effects(next.loop);
    // The CPU would compute the next range after the writes of these loops.
    for (Node n : next.ranges)
      for (auto& [key, mode] : program.effects(n))
        if (mode != "size" && writes(before.get(key))) return false;
    auto lanes = axes(group.loop->args[0]), own = axes(next.loop->args[0]);
    if (lanes.size() != own.size()) return false;
    auto tests = group.tests;
    tests.add(next.tests);
    Table<Node, Node> index;
    for (size_t k = 0; k < lanes.size(); ++k) {
      if (!require(tests, make(Equal, BOOL, {group.ranges[k], next.ranges[k]}))) return false;
      index[own[k]] = lanes[k];
    }
    if (fn.entry() && !tests.empty()) return false;
    auto body = each(next.loop->body, [&](Node s) { return substitute(s, index); });
    Node loop = replace(group.loop, {.body = group.loop->body + Nodes(body)});

    auto uses = program.effects(loop);
    auto renewed = group.renewed;
    renewed.add(next.renewed);
    Set<Node> arrays;
    for (Node n : walk(loop))
      if (n->type->array() && n->op == Var) arrays.add(n);
    if (arrays.size() > mostArrays) return false;
    for (Node a : arrays) {
      const bool both = before.get(a->name, "size") != "size" && after.get(a->name, "size") != "size";
      if (writes(uses.get(a->name)) && !separate(loop, a, both || !renewed.has(a))) return false;
    }

    group.loop = loop, group.tests = tests, group.renewed = renewed;
    group.steps += next.steps;
    if (next.checked) group.checked = true, group.site = next.site;
    for (auto& [p, a] : next.params) group.params[p] = a;
    for (auto& [a, sizes] : next.sizes) group.sizes.add(a, sizes);
    return true;
  }

  // The statement that runs all loops of the group.
  Node launch(const Group& group) {
    if (group.steps.size() == 1) return group.steps[0];
    if (fn.entry()) return group.loop;
    for (Node s : group.steps) joined.add(s->name);
    const auto title = fusedName(program.functions, group.steps);
    auto uses = program.effects(group.loop);
    std::vector<Node> args;
    Function made;
    made.stage = "gpu", made.body = {group.loop};
    for (auto& [p, a] : group.params) {
      made.params.push_back(p), args.push_back(a);
      if (!p->type->array()) continue;
      if (writes(uses.get(p->name))) made.writable.add(p->name);
      program.capacities[{title, p->name}] = group.sizes.at(p);
    }
    program.functions[title] = program.source[title] = made;
    created.add(title);
    Node call = make(Call, args, title, {}, group.site);
    if (group.tests.empty()) return call;
    Node test;
    for (Node t : group.tests) test = test ? make(Select, BOOL, {test, t, boolean(false)}) : t;
    return make(If, {test}, {}, {call, make(Else, Nodes(), {}, group.steps)});
  }

  std::vector<Node> statements(Nodes body) {
    std::vector<Node> result, values;
    std::optional<Group> group;
    auto finish = [&] {
      if (group) result.push_back(launch(*group));
      group.reset(), result += values, values.clear();
    };
    for (Node s : body) {
      if (!fn.entry()) s = replace(s, {.body = statements(s->body)});
      auto next = single(s);
      if (group && next && append(*group, *next)) {
        result += values, values.clear();
        continue;
      }
      // The arguments of a later call do not depend on the loops before it.
      if (group && !fn.entry() && s->op == Let && !s->args[0]->type->resource() && movable(s->args[1])) {
        values.push_back(s);
        continue;
      }
      finish();
      if (next) group = next;
      else result.push_back(s);
    }
    finish();
    return result;
  }
};
}

Set<> joinLoops(Program& program) {
  Set<> joined, created;
  if (!program.merge) return created;
  auto functions = program.functions;
  for (auto& [name, fn] : functions) {
    if (!fn.entry() && fn.stage != "cpu") continue;
    Joiner joiner{program, name};
    program.functions[name].body = joiner.statements(fn.body);
    joined.add(joiner.joined), created.add(joiner.created);
    if (!joiner.joined.empty()) program.source[name] = program.functions[name];
  }
  dropUncalled(program.functions, program.exports, joined);
  for (auto name : joined)
    if (!program.functions.has(name)) program.entering.erase(name);
  return created;
}
}
