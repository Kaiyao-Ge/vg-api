#include "access.hpp"

#include <numeric>
#include <set>

#include "instructions.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "vgtypes.hpp"

namespace vg {
namespace {
using Path = std::vector<std::pair<Node, bool>>;

std::optional<Code> negated(Code op) {
  switch (op) {
    case Equal: return NotEqual;
    case NotEqual: return Equal;
    case Less: return GreaterEqual;
    case Greater: return LessEqual;
    case LessEqual: return Greater;
    case GreaterEqual: return Less;
    default: return {};
  }
}

// Both arms of an if or a select.
Arms arms(Node node) {
  return node->op == If ? branches(node) : Arms{node->args.subspan(1, 1), node->args.skip(2)};
}
}

// Subscripts with the branch conditions under which a lane evaluates them.
static std::vector<std::pair<Node, Path>> accesses(Nodes statements) {
  std::vector<std::pair<Node, Path>> result;
  auto visit = [&](auto& visit, Node node, const Path& path) -> void {
    if (is(node, For, While)) return;  // The nested loop may run zero times. Check inside it.
    if (is(node, If, Select)) {
      Node test = node->args[0];
      visit(visit, test, path);
      // Ignore guards that the compiler added, so that an access inside them still counts as unconditional.
      Path yes = path, no = path;
      if (!is(test, Valid, Claim, Owned)) yes.push_back({test, true});
      no.push_back({test, false});
      auto [then, other] = arms(node);
      for (Node s : then) visit(visit, s, yes);
      for (Node s : other) visit(visit, s, no);
      return;
    }
    if (is(node, Load, Store)) result.push_back({node, path});
    for (Nodes list : {node->args, node->body})
      for (Node child : list) visit(visit, child, path);
  };
  for (Node s : statements) visit(visit, s, {});
  return result;
}

// Returns false for an access in a function that the loop calls. Its error names the position there, so it always has a
// check of its own.
static bool inLoop(Node node, Node loop) {
  return !node->site || !loop->site || node->site->function == loop->site->function;
}

Set<Node> directArrays(Node loop, Nodes statements) {
  Set<Node> result;
  if (is(loop->args[1], Range, Indirect)) return result;  // These launches check subscripts one by one.
  for (auto& [node, path] : accesses(statements))
    if (path.empty() && same(node->args[1], loop->args[0]) && inLoop(node, loop)) result.add(node->args[0]);
  return result;
}

bool mayFail(const Program& program, Nodes nodes) {
  auto fails = [](Nodes nodes) {
    return std::ranges::any_of(walk(nodes), [](Node n) {
      return n->op == Valid || (n->op == Sample && n->name == "cube") || (n->op == Var && n->type == DEPTH);
    });
  };
  return fails(nodes) || std::ranges::any_of(helpers(program, nodes), [&](auto& helper) { return fails(helper.second.body); });
}

std::vector<string_view> dispatchArrays(const Program& program, const Batch& batch, Node loop) {
  Node count = loop->args[1];
  if (count->op == Length && program.live(batch.function).has(count->args[0]->name)) return {};
  auto live = program.changing(batch.function);
  Set<> names;
  for (Node a : directArrays(loop, loop->body))
    if (!live.has(batch.origin(a->name))) names.add(a->name);
  std::vector<string_view> result(names.begin(), names.end());
  std::ranges::sort(result);
  return result;
}

std::optional<std::pair<int64_t, int64_t>> affine(Node expr, Node index) {
  if (same(expr, index)) return {{1, 0}};
  if (expr->op == Literal && expr->type == I32) return {{0, integer(expr)}};
  if (expr->op == Neg)
    if (auto x = affine(expr->args[0], index)) return {{-x->first, -x->second}};
  if (is(expr, Add, Sub)) {
    auto x = affine(expr->args[0], index), y = affine(expr->args[1], index);
    const int sign = expr->op == Add ? 1 : -1;
    if (x && y) return {{x->first + sign * y->first, x->second + sign * y->second}};
  }
  return {};
}

std::optional<std::vector<int>> overwrites(Node loop, Node array, Nodes readers) {
  bool needed = false;
  auto own = [&](Node n) { return !n->args.empty() && same(n->args[0], array); };
  Node place = loop->args[0];
  auto lanes = axes(place);
  std::vector<int> order(lanes.size());
  std::iota(order.begin(), order.end(), 0);
  auto stores = [&](Nodes nodes) {
    auto all = walk(nodes);
    std::erase_if(all, [&](Node n) { return !is(n, Store, Merge) || !own(n); });
    return all;
  };
  // p[y, x] in a loop over (x, y) is also one element per lane. This accepts it only for a single store at the end.
  if (auto all = stores(loop->body); lanes.size() == 2 && all.size() == 1 && stores(loop->body.last(1)).size() == 1)
    if (Node turned = make(Index, place->type, {lanes[1], lanes[0]}); same(all[0]->args[1], turned))
      place = turned, order = {1, 0};
  // How many paths up to here have stored the element: 0 none, 1 some, 2 all.
  auto run = [&](auto& run, Nodes nodes, int done) -> int {
    auto visit = [&](Node node, int done) {
      if (is(node, If, Select)) {
        done = run(run, node->args.first(1), done);
        auto [yes, no] = arms(node);
        const int then = run(run, yes, done), other = run(run, no, done);
        return then == other || node->args[0]->op == Valid ? then : 1;
      }
      if (is(node, For, While)) {  // It may run zero times, and its test follows its body.
        if (!done) done = std::ranges::any_of(walk(node), [&](Node n) { return n->op == Store && own(n); });
        run(run, node->args + node->body, done);
        return done;
      }
      const int after = run(run, node->args + node->body, done);
      if (node->op == Store && own(node)) {
        if (node->name.empty() && affine(node->args[1], place) == std::pair<int64_t, int64_t>(1, 0)) return 2;
        needed |= !node->name.empty() && after < 2;
        return std::max(after, 1);
      }
      needed |= after == 1 && ((node->op == Load && own(node)) || has(readers, node));
      needed |= after < 2 && node->op == Merge && own(node);
      return after;
    };
    for (Node n : nodes) done = visit(n, done);
    return done;
  };
  return run(run, loop->body, 0) == 2 && !needed ? std::optional(order) : std::nullopt;
}

// The lanes [first, count - tail) certainly pass these guards. Returns std::nullopt if a guard has another form. The
// caller then reports no conflict. `trim` returns k if an expression equals count - k.
static std::optional<std::pair<int64_t, int64_t>> lanes(const Path& path, Node index, auto trim) {
  int64_t first = 0, tail = 0;
  for (auto& [test, yes] : path) {
    auto other = negated(test->op);
    if (!other) return {};
    Node a = test->args[0], b = test->args[1];
    Code op = yes ? test->op : *other;
    if (among(op, Greater, GreaterEqual)) std::swap(a, b), op = op == Greater ? Less : LessEqual;
    if (same(a, index) && b->op == Literal && b->name == "0" && op == NotEqual) {
      first = std::max<int64_t>(first, 1);
    } else if (!among(op, Less, LessEqual)) {
      return {};
    } else if (same(b, index) && a->op == Literal && a->type == I32) {
      first = std::max(first, integer(a) + (op == Less));
    } else {
      auto end = trim(trim, b);
      auto x = end ? affine(a, index) : std::nullopt;
      if (!x || x->first != 1) return {};
      tail = std::max(tail, *end + x->second - (op == LessEqual));
    }
  }
  return {{first, tail}};
}

std::pair<Node, std::vector<Node>> unchecked(Node loop, size_t first) {
  Set<Node> tests;
  auto visit = [&](auto& visit, Node n) -> Node {
    auto change = [&](Node x) { return visit(visit, x); };
    if (is(n, If, Select) && n->args[0]->op == Valid)
      // A device scalar cannot select a shader on the host.
      if (auto needed = n->args[0]->args.skip(first); !needed.empty() && !contain(needed, Load, Word, DeviceLength)) {
        for (Node test : needed) tests.add(test);
        if (n->op == Select) return change(n->args[1]);
        auto body = each(n->body, change);
        return body.size() == 1 ? body[0] : make(Block, {}, {}, body);
      }
    return replace(n, {.args = each(n->args, change), .body = each(n->body, change)});
  };
  Node result = visit(visit, loop);
  return {result, {tests.begin(), tests.end()}};
}

void checkParallel(const Program& program, Node loop, Access& access, string_view name) {
  Node index = loop->args[0], count = loop->args[1];
  if (count->op == Indirect) return;  // A capacity is not evidence that two lanes will actually run.
  auto arrays = program.fixed(name);
  auto called = [&](string_view array) { return program.names.get(array, array); };
  auto fixed = [&](Node expr) -> std::optional<int64_t> {
    if (expr->op == Literal && expr->type == I32) return integer(expr);
    auto array = expr->op == Length ? arrays.find(expr->args[0]->name) : nullptr;
    return array ? array->second.number : std::nullopt;
  };

  const auto size = fixed(count);
  if (size.value_or(0) && loop->name.empty() && loop->args.size() == 2) {
    std::set<string_view> names;
    for (Node a : directArrays(loop, loop->body)) names.insert(a->name);
    for (auto a : names)
      if (auto array = arrays.find(a); array && *size > array->second.number.value())
        fail("E0202", join("range(", *size, ") exceeds ", called(a), " length ", *array->second.number), loop->site);
  }

  // If the upper bound equals count - k, return k.
  auto trim = [&](auto& trim, Node expr) -> std::optional<int64_t> {
    if (same(expr, count)) return 0;
    if (auto n = fixed(expr); size && n) return *size - *n;
    if (expr->op == Sub)
      if (auto k = fixed(expr->args[1]))
        if (auto end = trim(trim, expr->args[0])) return *end + *k;
    return {};
  };

  Set<Node> stored;
  for (Node n : walk(loop))
    if (n->op == Store) stored.add(n->args[0]);
  access.writesEach = {};
  for (Node a : stored)
    if (auto order = overwrites(loop, a)) access.writesEach[a->name] = *order;
  for (auto& [node, path] : accesses(loop->body)) {
    if (node->op != Store) continue;
    auto a = node->args[0]->name;
    auto expr = affine(node->args[1], index);
    if (!loop->name.empty() || size == 1 || !expr || expr->first) continue;
    auto span = lanes(path, index, trim);
    if (!span) continue;
    const int64_t minimum = span->first + span->second + 2;
    auto message = text(name, ": parallel access conflict on ", called(a), "[", expr->second, "]");
    auto site = node->site ? node->site : loop->site;
    if (!size) access.conflicts[{a, a}] = {minimum, message, site};
    else if (*size >= minimum) fail("E0203", message, site);
  }
}

Node faultBuffer(Program& program) {
  // Vulkan also passes its indirect dispatch limit to the shader.
  if (!program.fault) program.fault = program.temporary("vgFault", Size{16});
  return program.fault;
}

std::pair<Node, Node> publishCount(Program& program, Node count) {
  Node packet = program.temporary("vgWork", Size{4}), n = make(BuiltinVar, I32, {}, "vgN");
  return {packet, single({make(Let, {n, count}), make(Publish, {packet, n})})};
}

std::pair<Node, int64_t> counter(Node loop) {
  Node i = loop->args[0]->args[0], step = loop->args[2];
  const bool steps = i->type == I32 && step->op == Assign && same(step->args[0], i);
  auto change = steps ? affine(step->args[1], i) : std::nullopt;
  const bool changed = std::ranges::any_of(walk(loop->body), [&](Node n) {
    return n->op == Publish || (n->op == Assign && same(n->args[0], i));
  });
  return {i, change && change->first == 1 && !changed ? change->second : 0};
}

std::optional<CountedRange> countedRange(Node loop) {
  Node start = loop->args[0]->args[1], test = loop->args[1];
  auto [i, change] = counter(loop);
  if (change != 1 || start->op != Literal || integer(start) < 0 || test->op != Less || !same(test->args[0], i))
    return {};
  return CountedRange{test->args[0], test->args[1], integer(start)};
}

// The bounds in the test of a counted loop that cannot change while it runs. Each of them alone ends the loop. The
// result is empty if the loop is not counted or has no such bound.
static std::vector<Node> bounds(Node loop) {
  auto [i, change] = loop->op == For ? counter(loop) : std::pair<Node, int64_t>();
  if (!change) return {};
  std::vector<Node> result, assigned;
  for (Node n : walk(loop))
    if (n->op == Assign) assigned.push_back(assignedVariable(n));
  auto find = [&, i = i, up = change > 0](auto& find, Node test) -> void {
    if (test->op == Select && same(test->args[2], boolean(false)))
      return find(find, test->args[0]), find(find, test->args[1]);  // One side of && is enough.
    if (!is(test, Less, LessEqual, Greater, GreaterEqual)) return;
    const bool first = is(test, Less, LessEqual) == up;
    Node at = test->args[!first], bound = test->args[first];
    if (same(at, i) && std::ranges::none_of(walk(bound), [&](Node n) {
          return is(n, Load, Call, Word, Valid) || has(assigned, n);
        }))
      result.push_back(bound);
  };
  find(find, loop->args[1]);
  return result;
}

Node stopLoops(Node root, Node fault, const Set<Node>& params) {
  if (!fault) return root;
  Node intact = make(Intact, BOOL, {fault});
  auto linear = linearForms(root);
  std::unordered_map<const Op*, bool> known;
  auto sound = [&](auto& sound, Node x) -> bool {
    x = linear.resolve(x);
    if (auto found = known.find(x.at); found != known.end()) return found->second;
    const bool result = params.has(x) || is(x, Literal, Length, DeviceLength, Axis, Global) ||
                        (!x->args.empty() && !is(x, Call, Valid) &&
                         std::ranges::all_of(x->args, [&](Node a) { return sound(sound, a); }));
    return known[x.at] = result;
  };
  auto visit = [&](auto& visit, Node node) -> Node {
    Node loop = rebuilt(node, [&](Node n) { return visit(visit, n); });
    if (!is(node, For, While)) return loop;
    auto ends = bounds(node);
    if (ends.empty()) {
      std::vector<Node> args(loop->args.begin(), loop->args.end());
      Node& test = args[node->op == For];
      test = make(Select, BOOL, {test, intact, boolean(false)});
      return replace(loop, {.args = args});
    }
    Node i = node->args[0]->args[0], start = node->args[0]->args[1];
    if (sound(sound, start) && std::ranges::any_of(ends, [&](Node end) { return sound(sound, end); })) return loop;
    if (!contains(start, Call, Valid)) return make(If, {intact}, {}, {loop});
    // The start may contain a check that fails, so it is evaluated before the test.
    Node again = replace(loop, {.args = Nodes{make(Let, {i, i})} + loop->args.skip(1)});
    return make(Block, {}, {}, {loop->args[0], make(If, {intact}, {}, {again})});
  };
  return visit(visit, root);
}

Node anyLayer(Node size) {
  if (size->op == Axis) return replace(size, {.args = size->args.first(1)});
  return size->args.empty() ? size : replace(size, {.args = each(size->args, anyLayer)});
}

Linear linearForms(Node root, std::function<std::optional<int64_t>(Node)> constant, const Set<Node>& steady) {
  Linear result{constant, steady};
  std::vector<Node> counters;
  auto nodes = walk(root);
  for (Node n : nodes) {
    if (n->op == Assign) ++result.writes[assignedVariable(n)];
    if (n->op == For)
      if (auto range = countedRange(n)) counters.push_back(range->index);
  }
  // Only its own step writes such an index, so it is steady inside the body.
  for (Node i : counters) --result.writes[i];
  for (Node n : nodes)
    if (n->op == Let) {
      Node var = n->args[0], value = n->args[1];
      auto known = result.lets.find(var);
      result.lets[var] = (!known || same(*known, value)) && !has(counters, var) ? value : Node{};
    }
  return result;
}

Node Linear::resolve(Node x) const {
  while (true) {
    while (x->op == Sequence) x = x->args[0];  // Its variables are in `lets`.
    auto value = lets.find(x);
    auto count = value && *value ? writes.find(x) : nullptr;
    if (!value || !*value || (count && *count > 0)) return x;
    x = *value;
  }
}

std::optional<Form> Linear::term(Node x) const {
  for (Node n : walk(x)) {
    auto count = writes.find(n);
    if (is(n, Call, Word) || (n->op == Load && !steady.has(n->args[0])) || (count && *count > 0)) return {};
  }
  return Form{{x, 1}};
}

std::optional<Form> Linear::operator()(Node expr) const {
  if (expr->type != I32) return {};
  Node x = resolve(expr);
  auto known = forms.find(x.at);
  if (known == forms.end()) known = forms.emplace(x.at, split(x)).first;
  return known->second ? known->second : term(expr);
}

std::optional<Form> Linear::split(Node x) const {
  auto size = constant && is(x, Length, Axis) ? constant(x) : std::nullopt;
  if (!size.value_or(0) && x->op == Literal) size = integer(x);
  if (size.value_or(0)) return Form{{Node{}, *size}};
  if (x->op == Literal) return Form{};
  if (x->op == Neg) return combine<Node>(Form{}, (*this)(x->args[0]), -1);
  if (is(x, Add, Sub, Mul)) {
    auto a = (*this)(x->args[0]), b = (*this)(x->args[1]);
    std::optional<Form> form;
    if (x->op != Mul) {
      form = combine(a, b, x->op == Add ? 1 : -1);
    } else if (a && b) {
      auto number = [](const Form& f) { return f.empty() || (f.size() == 1 && !f[0].first); };
      if (number(*b)) form = combine<Node>(Form{}, a, coefficient(*b, Node{}));
      else if (number(*a)) form = combine<Node>(Form{}, b, coefficient(*a, Node{}));
    }
    if (form) return form;
  }
  return term(x);
}

namespace {
using Maybe = std::optional<Form>;

const Form ONE{{Node{}, 1}};

bool constant(const Form& form) {
  return std::ranges::all_of(form, [](auto& x) { return !x.first; });
}

bool sameVariableTerms(const Form& a, const Form& b) {
  auto inside = [&](const Form& a, const Form& b) {
    return std::ranges::all_of(a, [&](auto& x) { return !x.first || coefficient(b, x.first) == x.second; });
  };
  return inside(a, b) && inside(b, a);
}

// For each sum of nonconstant terms x, keep the strongest x + c >= 0 and the constants d for which x + d != 0.
// A smaller c gives a stronger bound. An exclusion can arrive before or after the bound it tightens.
struct Limit {
  Form form;
  bool bounded = false;
  std::set<int64_t> excluded = {};
};
using Facts = std::vector<Limit>;

void learn(Facts& facts, const Maybe& form, bool exclude = false) {
  if (!form || constant(*form)) return;
  auto found = std::ranges::find_if(facts, [&](auto& f) { return sameVariableTerms(f.form, *form); });
  if (found == facts.end()) {
    if (facts.size() >= 64) return;  // residuals tries pairs of bounds. A missed proof keeps the check.
    found = facts.insert(found, Limit{*form});
  }
  auto c = coefficient(*form, Node{});
  if (exclude) found->excluded.insert(c);
  else if (!found->bounded || c < coefficient(found->form, Node{})) found->form = *form, found->bounded = true;
  while (found->bounded && found->excluded.contains(coefficient(found->form, Node{}))) {
    auto stricter = combine<Node>(found->form, ONE, -1);
    if (!stricter) break;
    found->form = std::move(*stricter);
  }
}

// Collects the goal and what remains of it after subtracting multiples of at most two facts, each known to be >= 0.
// If any of these forms is >= 0, so is the goal. A proof that needs more facts is not found. The check then stays in
// the shader, or the host tests one of the forms before the launch.
void residuals(std::vector<Form>& found, const Form& goal, const std::vector<const Form*>& facts, int depth = 2) {
  found.push_back(goal);
  if (!depth) return;
  for (size_t i = 0; i < facts.size(); ++i) {
    std::set<int64_t> scales;
    for (auto& [term, k] : *facts[i])
      if (auto own = coefficient(goal, term); own && own % k == 0 && own / k > 0) scales.insert(own / k);
    if (scales.empty()) continue;
    auto others = facts;
    others.erase(others.begin() + i);
    for (auto scale : scales)
      if (auto rest = combine<Node>(goal, *facts[i], -scale)) residuals(found, *rest, others, depth - 1);
  }
}

// The host forms two sums of products. Bound even their intermediate results for every signed int operand.
bool fitsComparison(const Form& form) {
  int64_t room = INT64_MAX;
  for (auto& [t, k] : form) {
    int64_t bound;
    if (k == INT64_MIN || __builtin_mul_overflow(std::abs(k), t ? int64_t(INT32_MAX) + 1 : 1, &bound) || bound > room)
      return false;
    room -= bound;
  }
  return true;
}

// Let the host test form >= 0 in 64 bits, without subtraction.
Node comparison(const Form& form) {
  auto number = [](int64_t k) { return literal(I64, show(k)); };
  auto total = [&](int sign) {
    std::vector<Node> terms;
    for (auto& [t, k] : form)
      if (t && k * sign > 0) terms.push_back(k == sign ? t : make(Mul, I64, {number(k * sign), t}));
    auto rest = std::max<int64_t>(0, sign * coefficient(form, Node{}));
    if (rest || terms.size() != 1) terms.insert(terms.begin(), number(rest));
    Node sum = terms[0];
    for (Node t : Nodes(terms).skip(1)) sum = make(Add, I64, {sum, t});
    return sum;
  };
  return make(GreaterEqual, BOOL, {total(1), total(-1)});
}

struct AccessCheck {
  Program& program;
  const bool reference;
  int fresh = 0;
  // Of one function:
  string_view name = {};
  Function fn = {};
  Set<> live = {}, unknown = {};
  Table<Array> arrays = {};
  Table<Node, Node> saved = {};  // Names are not shared between functions, because a helper may be inlined.
  bool leaves = false;  // What follows such a statement in the same body may never run.
  // Of one launch:
  Linear linear = {};
  Node loop = {}, index = {}, count = {}, direct = {};
  std::optional<int64_t> size = {};

  std::optional<int64_t> fixed(Node a) const {
    auto array = arrays.find(a->name);
    return array ? array->second.number : std::nullopt;
  }
  std::optional<int64_t> extent(Node length) const {
    auto n = fixed(length->args[0]);
    if (!n.value_or(0) || length->name.empty()) return n;
    return program.shapes.at(length->args[0]->name).at(integer(length));
  }

  // Returns true if a direct access to this array needs no check in the shader. Either the host compares the count with
  // the length before the launch, or the count is this length. If only the device knows the count, every capacity of
  // the array that gives the count must fit into this array.
  bool compared(Node a) const {
    if (live.has(a->name)) return same(count, make(Length, I32, {a}));
    if (count->op != Length || !unknown.has(count->args[0]->name)) return true;
    Node source = count->args[0];
    auto sizes = program.capacities.find({has(fn.params, source) ? std::optional(name) : std::nullopt, source->name});
    const auto room = fixed(a).value_or(0);
    auto fits = [&](std::optional<int64_t> n) { return n && *n <= room; };
    if (sizes) return !sizes->empty() && std::ranges::all_of(*sizes, fits);
    return fits(program.arrays.at(source->name).second.number);
  }

  // 0 <= i < n as two forms that must not be negative.
  std::pair<Maybe, Maybe> inside(Node i, Node n, const Facts& facts) const {
    // A comparison may constrain the wrapped value as a whole, for example both bounds of clamp(k+1, 0, n-1).
    // Use that same value for both goals instead of splitting it back into mathematical terms.
    auto compared = [&](const Limit& f) { return coefficient(f.form, i) != 0; };
    auto low = std::ranges::any_of(facts, compared) ? linear.term(i) : linear(i);
    return {low, combine<Node>(combine(linear(n), low, -1), ONE, -1)};
  }

  // A linear form is exact modulo 2^32. Proving that a subscript lies in [0, length) proves it did not wrap.
  // For a premise (a comparison or loop bound), establish that separately or keep the wrapped value as one term.
  Maybe ordered(Node x) const {
    auto form = linear(x);
    if (!form) return {};
    int64_t low = 0, high = 0;
    for (auto& [term, k] : *form) {
      int64_t a = INT32_MIN, b = INT32_MAX;
      if (!term) a = b = 1;
      else if (is(term, Length, Axis)) a = 0;
      else if (index && has(axes(index), term)) a = 0, b = size.value_or(INT32_MAX) - 1;
      if (k < 0) std::swap(a, b);
      if (__builtin_mul_overflow(a, k, &a) || __builtin_mul_overflow(b, k, &b) ||
          __builtin_add_overflow(low, a, &low) || __builtin_add_overflow(high, b, &high))
        return linear.term(x);
    }
    return low >= INT32_MIN && high <= INT32_MAX ? form : linear.term(x);
  }

  Facts assume(Facts facts, Node i, Node n, int64_t start = 0) const {
    auto low = linear(i);
    learn(facts, combine<Node>(low, Form{{Node{}, start}}, -1));
    learn(facts, combine<Node>(combine(ordered(n), low, -1), ONE, -1));
    return facts;
  }

  Facts implied(Facts facts, Node test, bool holds) const {
    std::set<std::pair<const Op*, bool>> known;  // Later conditions can use one many times.
    auto add = [&](auto& add, Node test, bool holds) -> void {
      test = linear.resolve(test);
      if (!known.insert({test.at, holds}).second) return;
      if (test->op == Not) return add(add, test->args[0], !holds);
      // Both sides of a true && hold. Neither side of a false || does.
      if (test->op == Select && same(test->args[holds ? 2 : 1], boolean(!holds)))
        return add(add, test->args[0], holds), add(add, test->args[holds ? 1 : 2], holds);
      auto other = negated(test->op);
      if (!other) return;
      Code op = holds ? test->op : *other;
      auto a = ordered(test->args[0]), b = ordered(test->args[1]);
      if (among(op, Greater, GreaterEqual)) std::swap(a, b);
      auto gap = combine(b, a, -1);
      if (among(op, Less, Greater)) gap = combine<Node>(gap, ONE, -1);
      learn(facts, gap, op == NotEqual);
      if (among(op, Equal, NotEqual)) learn(facts, combine<Node>(Form{}, gap, -1), op == NotEqual);
    };
    add(add, test, holds);
    return facts;
  }

  static bool limit(Node x) { return x->op == Builtin && among(x->name, "min", "max"); }

  // Replace a value without a linear form by a new term, so that a min or max around it still limits the result.
  Node named(Node x) {
    Node value = linear.resolve(x);
    if (linear(x)) return x;
    if (limit(value)) return replace(value, {.args = each(value->args, [&](Node a) { return named(a); })});
    return make(Unknown, I32, {}, show(fresh++));
  }

  // Visit each operand of min, max and select that x can be equal to, with the facts that hold in that case. Returns
  // false at the first visit that fails, or if one subscript needs too many. Their number can double at every level.
  using Visit = std::function<bool(Node, const Facts&)>;
  static constexpr size_t mostVisits = 1024;
  size_t visits = 0;
  bool choices(Node x, const Facts& facts, const Visit& use) {
    auto visit = [&](Node a, const Facts& known) { return ++visits <= mostVisits && use(a, known); };
    Node value = linear.resolve(x);
    if (limit(value))
      return choices(named(value->args[0]), facts, [&](Node a, const Facts& known) {
        return choices(named(value->args[1]), known, [&](Node b, const Facts& known) {
          Node test = make(value->name == "min" ? LessEqual : GreaterEqual, BOOL, {a, b});
          return visit(a, implied(known, test, true)) && visit(b, implied(known, test, false));
        });
      });
    if (value->op == Select)
      return choices(value->args[1], implied(facts, value->args[0], true), visit) &&
             choices(value->args[2], implied(facts, value->args[0], false), visit);
    return visit(x, facts);
  }

  // Returns true if the host can evaluate this term before the launch.
  bool hosted(Node t) const {
    return !t || has(fn.params, t) || (is(t, Length, Axis) && !live.has(t->args[0]->name));
  }

  // A parameter's one possible capacity is its length only if no launch can change that length. It says nothing
  // about individual axes. Use the fact for this comparison, without turning a runtime fault into a static error.
  bool established(const Form& form) const {
    int64_t rest = 0;
    for (auto& [term, k] : form) {
      if (!term) {
        rest += k;
        continue;
      }
      if (term->op != Length || !term->args[0]->type->array() || !has(fn.params, term->args[0])) return false;
      auto sizes = program.capacities.find({name, term->args[0]->name});
      if (!sizes || sizes->size() != 1) return false;
      auto size = *sizes->begin();
      if (!size || *size < 0 || *size > INT32_MAX) return false;
      rest += k * *size;
    }
    return rest >= 0;
  }

  // Returns the host comparisons that together prove this access valid. An empty list means that it is already proved.
  // Returns std::nullopt if the access needs its own check.
  std::optional<std::vector<Node>> required(Node subscript, Node size, const Facts& facts) {
    Set<Node> needed;
    auto prove = [&](const Maybe& goal, const Facts& known) {
      if (!goal) return false;
      std::vector<const Form*> all;
      for (auto& f : known)
        if (f.bounded) all.push_back(&f.form);
      std::vector<Form> sizes;  // An image is never empty.
      for (auto& [t, _] : *goal)
        if (t && t->op == Axis && t->args[0]->type->image()) sizes.push_back({{t, 1}, {Node{}, -1}});
      for (auto& f : sizes) all.push_back(&f);
      std::vector<Form> left;
      residuals(left, *goal, all);
      if (std::ranges::any_of(left, [](auto& f) { return constant(f) && coefficient(f, Node{}) >= 0; })) return true;
      if (!index) return false;
      std::erase_if(left, [&](auto& f) {
        return constant(f) || !fitsComparison(f) || !std::ranges::all_of(f, [&](auto& x) { return hosted(x.first); });
      });
      if (left.empty()) return false;
      if (std::ranges::any_of(left, [&](auto& f) { return established(f); })) return true;
      const Form* best = &left[0];
      // Prefer comparing lengths directly over a stronger condition such as S + 2 >= 2 * D.
      auto simple = [](auto& x) { return !x.first || (x.first->op == Length && std::abs(x.second) == 1); };
      for (auto& f : left)
        if (std::ranges::all_of(f, simple)) {
          best = &f;
          break;
        }
      for (auto& f : left)
        if (sameVariableTerms(f, *best) && coefficient(f, Node{}) > coefficient(*best, Node{})) best = &f;
      needed.add(comparison(*best));
      return true;
    };
    auto at = axes(subscript), sides = axes(size);
    visits = 0;
    for (size_t k = 0; k < std::min(at.size(), sides.size()); ++k)
      if (!choices(at[k], facts, [&](Node value, const Facts& known) {
            auto [low, high] = inside(value, sides[k], known);
            return prove(low, known) && prove(high, known);
          }))
        return {};
    return {{needed.begin(), needed.end()}};
  }

  // Both the check and the access evaluate the subscript. If it contains a check or statements, store it in a variable
  // first. Otherwise the code would double at every level of nested subscripts.
  Node once(Node subscript, std::vector<Node>& before) {
    auto save = [&](Node i) {
      if (!contains(i, Valid, Sequence)) return i;
      if (!saved.has(i)) saved[i] = program.temporary("vgAt", {}, I32);  // Equal subscripts stay equal.
      before.push_back(make(Let, {saved[i], i}));
      return saved[i];
    };
    return subscript->op == Index ? replace(subscript, {.args = each(subscript->args, save)}) : save(subscript);
  }

  Node visit(Node node, const Facts& facts, bool guarded = false) {
    if (node->args.empty() && node->body.empty()) {
      leaves |= is(node, Return, Discard, Break, Continue);
      return node;
    }
    if (node->op == Select) {
      Node test = node->args[0];
      return replace(node, {.args = {{visit(test, facts, guarded),
                                      visit(node->args[1], implied(facts, test, true), true),
                                      visit(node->args[2], implied(facts, test, false), true)}}});
    }
    const bool nested = guarded || is(node, For, While);
    auto args = each(node->args, [&](Node a) { return visit(a, facts, nested); });
    leaves |= node->op == Return;
    Facts yes = facts, no = facts;
    if (node->op == If) {
      yes = implied(facts, node->args[0], true), no = implied(facts, node->args[0], false);
    } else if (node->op == For) {
      if (auto range = countedRange(node)) yes = assume(facts, range->index, range->bound, range->start);
    }
    auto body = each(node->body, [&](Node s) { return visit(s, s->op == Else ? no : yes, nested || node->op == If); });
    node = replace(node, {.args = args, .body = body});
    if (is(node, Layer, Axis) && args.size() > 1) return layer(node, facts);
    return is(node, Load, Store, Merge) ? element(node, facts, guarded) : node;
  }

  Node layer(Node node, const Facts& facts) {
    Node a = node->args[0], i = node->args[1];
    Node side = anyLayer(node), layers = make(Axis, I32, {a}, "0");
    // All layers have the same sides, so a size query drops a proved layer index. An index with a check, a call or a
    // load is kept, because these must still be checked. A Layer always keeps its index.
    if (auto tests = required(i, layers, facts); tests && tests->empty() && !reference &&
        (node->op == Layer || !contains(i, Load, Call, Valid)))
      return node->op == Layer ? node : side;
    auto valid = [&] { return make(Valid, BOOL, {i, layers}, {}, {}, node->site); };
    if (node->op == Axis) return make(Select, I32, {valid(), side, number(0)});
    // Choose another layer instead of branching, so that derivatives stay defined.
    std::vector<Node> before;
    i = once(i, before);
    Node chosen = make(Select, I32, {valid(), i, number(0)});
    return replace(node, {.args = {{a, before.empty() ? chosen : make(Sequence, I32, {chosen}, {}, before)}}});
  }

  Node element(Node node, const Facts& facts, bool guarded) {
    Node a = node->args[0], subscript = node->args[1];
    const bool own = !loop || inLoop(node, loop);
    if (own && !guarded && direct && same(subscript, direct) && compared(a)) return node;
    auto n = fixed(a);
    const auto lanes = size.value_or(0);
    auto form = affine(subscript, index);
    // A runtime range may be empty, even when a constant subscript is invalid.
    if (own && form && (lanes || !form->first) && !guarded && !leaves && (lanes || !index)) {
      auto [low, high] = std::minmax({form->second, form->second + form->first * ((lanes ? lanes : 1) - 1)});
      if (low < 0 || (n.value_or(0) && high >= *n)) {
        fail("E0201", join(name, ": index out of bounds for ", program.names.get(a->name, a->name), " (indices ", low,
                           "..", high, ", length ", n ? show(*n) : "None", ")"), node->site);
      }
    }
    Node length = subscript->op == Index ? shape(a) : make(Length, I32, {a});
    auto conditions = required(subscript, length, facts);
    if (conditions && conditions->empty() && !reference) return node;
    std::vector<Node> before;
    subscript = once(subscript, before);
    node = replace(node, {.args = Nodes{a, subscript} + node->args.skip(2)});
    auto tests = Nodes{subscript, length} + (conditions ? Nodes(*conditions) : Nodes());
    Node valid = make(Valid, BOOL, tests, {}, {}, node->site);
    if (node->op != Load) {
      Node checked = make(If, {valid}, {}, {node});
      return before.empty() ? checked : make(Block, {}, {}, before + Nodes{checked});
    }
    Node checked = make(Select, node->type, {valid, node, filled(node->type, program.records)});
    return before.empty() ? checked : make(Sequence, node->type, {checked}, {}, before);
  }

  void check(string_view function) {
    name = function, fn = program.functions.at(name), saved = {}, leaves = false;
    live = program.changing(name), unknown = program.live(name), arrays = program.fixed(name);
    auto forms = [&](Node root) { return linearForms(root, [this](Node length) { return extent(length); }); };
    if (!fn.entry()) linear = forms(make(Block, {}, {}, fn.body));
    std::vector<Node> steps;
    for (Node step : fn.body) {
      loop = index = count = direct = {}, size = {};
      leaves &= !fn.entry();
      if (fn.entry()) linear = forms(step);
      Facts facts;
      if (step->op == Parallel) {
        // The host computes the count. Its layers are checked in a launch of their own.
        Table<Node, Node> layers;
        for (Node n : axes(step->args[1]))
          if (n->op == Axis && n->args.size() > 1) layers[make(Index, n->args)] = n;
        for (auto& [_, n] : layers)
          if (Node side = visit(n, facts); side->op == Select)
            steps.push_back(single({make(Let, {make(BuiltinVar, I32, {}, "vgSide"), side})}));
        step = replace(step, {.args = Nodes{step->args[0], anyLayer(step->args[1])} + step->args.skip(2)});
        loop = step, index = step->args[0], count = step->args[1];
        auto lanes = axes(index), counts = axes(count);
        for (size_t k = 0; k < std::min(lanes.size(), counts.size()); ++k) facts = assume(facts, lanes[k], counts[k]);
        if (is(count, Literal, Length)) direct = index;
        if (count->op == Length) size = fixed(count->args[0]);
        if (count->op == Literal) size = integer(count);
      }
      steps.push_back(visit(step, facts));
    }
    program.functions.at(name).body = steps;
  }
};
}

void checkAccess(Program& program, bool reference) {
  AccessCheck check{program, reference};
  for (auto& [name, fn] : program.functions)
    if (fn.stage == "gpu") check.check(name);
}

void checkDraws(const Program& program) {
  for (auto& [_, fn] : program.functions) {
    if (!fn.entry()) continue;
    for (Node loop : fn.body) {
      if (loop->op != Coverage)
        for (Node n : walk(loop))
          if (n->op == Instance) fail("E0101", "instance requires a vertex expression", n->site ? n->site : loop->site);
      Set<> targets;
      auto images = attachments(loop);
      for (size_t i = 0; i < images.size(); ++i)
        if (loop->args[3 + i]->op != In) targets.add(images[i]->name);
      for (auto& [resource, site] : inspect(loop, program.functions).pixels)
        if (targets.has(resource))
          fail("E0101", join("The draw reads its own target ", resource, ". Pass the image a second time, "
                             "to a parameter without &"), site ? site : loop->site);
    }
  }
  if (auto fn = program.functions.find(""))
    if (std::ranges::all_of(fn->body, [](Node s) { return colors(s).empty(); }))
      fail("E0101", "Expected a target(color, depth) for output", program.declarations.at(""));
}

void checkDerivatives(const Program& program) {
  Set<> found;
  auto reaches = [&](Node n) {
    if (n->op == Call) return found.has(n->name);
    auto entry = n->op == Builtin ? instruction(n) : nullptr;
    return entry && among(entry->spirv, "DPdx", "DPdy");
  };
  for (size_t before = 1; before != found.size();) {
    before = found.size();
    for (auto& [name, fn] : program.functions)
      if (!fn.entry() && std::ranges::any_of(walk(fn.body), reaches)) found.add(name);
  }
  for (auto& [_, fn] : program.functions) {
    if (!fn.entry() && fn.stage != "cpu") continue;
    for (Node s : fn.body)
      for (Node n : walk(s->op == Coverage ? s->args[2] : s))
        if (reaches(n))
          fail("E0101", join(program.names.get(n->name, n->name), " requires a fragment of a draw"),
               n->site ? n->site : s->site);
  }
}
}
