#include "turns.hpp"

#include "access.hpp"
#include "shapes.hpp"

namespace vg {
namespace {
// An index as slope * variable + rest. All arithmetic wraps, so this also holds if a part overflows.
struct Split {
  Node slope, rest;
};

struct Turner {
  Program& program;
  const Batch& batch;
  Node loop = batch.loops[0], lanes = loop->args[1], across = loop->args[0]->args.back();
  Set<> live = program.live(batch.function);
  std::optional<Turn> found = {};
  Table<string_view> refused = {};
  std::vector<Node> loops = {};  // Around the current node.
  bool always = !contains(loop, Break, Continue, Return);  // Every lane gets to the current node.
  Linear linear = linearForms(loop);
  Node zero = number(0), one = number(1);

  // Splitting follows local definitions. Count repeated uses without expanding them: the host guards and the
  // printed plan would also repeat every use, even if we shared the nodes in the compiler.
  static constexpr size_t limit = 256;
  std::unordered_map<const Op*, size_t> sizes = {};
  size_t expandedSize(Node x, size_t depth = 0) {
    if (depth == limit) return limit + 1;
    x = linear.resolve(x);
    if (auto it = sizes.find(x.at); it != sizes.end()) return it->second;
    size_t size = 1;
    for (Node a : x->args) {
      size += expandedSize(a, depth + 1);
      if (size > limit) break;
    }
    return sizes[x.at] = size;
  }

  Node sum(Node a, Node b, Code op = Add) const {
    if (same(b, zero)) return a;
    return op == Add && same(a, zero) ? b : make(op, I32, {a, b});
  }
  Node product(Node a, Node b) const {
    if (same(a, zero) || same(b, one)) return a;
    return same(b, zero) || same(a, one) ? b : make(Mul, I32, {a, b});
  }

  bool depends(Node x, Node variable) const {
    return std::ranges::any_of(walk(x), [&](Node n) {
      Node value = linear.resolve(n);
      return same(n, variable) || (value.at != n.at && depends(value, variable));
    });
  }

  // Empty if the index is not linear in the variable.
  std::optional<Split> split(Node x, Node variable) const {
    if (same(x, variable)) return Split{one, zero};
    x = linear.resolve(x);
    if (same(x, variable)) return Split{one, zero};
    if (is(x, Add, Sub, Mul)) {
      auto a = split(x->args[0], variable), b = split(x->args[1], variable);
      if (!a || !b) return {};
      if (x->op != Mul) return Split{sum(a->slope, b->slope, x->op), sum(a->rest, b->rest, x->op)};
      if (!same(b->slope, zero)) std::swap(a, b);
      if (!same(b->slope, zero)) return {};
      return Split{product(a->slope, b->rest), product(a->rest, b->rest)};
    }
    if (depends(x, variable)) return {};
    return Split{zero, x};
  }

  // The host can compute these before the launch, and they do not change during it.
  bool known(Node x) const {
    if (is(x, Add, Sub, Mul)) return known(x->args[0]) && known(x->args[1]);
    if (is(x, Length, Axis)) return x->args[0]->op == Var && !live.has(x->args[0]->name);
    auto& params = program.functions.at(batch.function).params;
    return is(x, Literal, Global) || (x->op == Var && has(params, x) && !linear.writes.get(x));
  }

  // The read of the copy, or an empty node if this load stays.
  Node turned(Node load) {
    Node array = load->args[0], index = load->args[1];
    if (array->op != Var || array->type->image() || expandedSize(index) > limit) return {};
    auto row = split(index, across);
    if (!row || same(row->slope, zero) || same(row->slope, one)) return {};  // Uniform or adjacent.
    auto refuse = [&](string_view reason) { return refused[batch.origin(array->name)] = reason, Node(); };
    for (Node inner : loops) {
      auto range = countedRange(inner);
      if (!range || range->start || expandedSize(range->bound) > limit) continue;
      auto column = split(row->rest, range->index);
      if (!column || !same(column->slope, one)) continue;
      auto end = split(range->bound, across);
      Turn turn{array, {}, column->rest, row->slope, lanes->args.back(), end ? end->rest : Node()};
      if (!end || !same(end->slope, zero) || !known(turn.base) || !known(turn.step) || !known(turn.columns))
        return refuse("the host does not know the rectangle before the launch");
      if (array->type->element != F32) return refuse("the elements are not float");
      if (batch.accesses[0].uses.get(array->name) != "read") return refuse("the loop also writes the array");
      if (live.has(array->name)) return refuse("only the device knows the length of the array");
      if (!always || loops.size() > 1) return refuse("an iteration can skip some of the reads");
      // Replacing the address drops its evaluation. Even a term multiplied by zero can call a failing helper.
      if (mayFail(program, {index}) || contains(index, Sequence, Call))
        return refuse("evaluating the subscript can have effects");
      if (found && !same(found->parts(), turn.parts())) return refuse("the loop already reads a copy of another rectangle");
      if (!found) {
        turn.copy = program.temporary(text("vgTurned_", array->name), {}, arrayOf(F32));
        found = turn;
      }
      Node at = make(Add, I32, {make(Mul, I32, {range->index, turn.rows}), across});
      return make(Load, F32, {found->copy, at}, {}, {}, load->site);
    }
    return refuse("no counter from 0 moves along the rows");
  }

  Node visit(Node n) {
    auto change = [&](Node x) { return visit(x); };
    if (n->op == Load)
      if (Node copy = turned(n)) return copy;
    const bool before = always, branch = is(n, If, Select, While) && n->args[0]->op != Valid;
    if (branch && n->op == Select) always = false;
    auto args = each(n->args, change);
    // The conditions of the variant cover the check of a flat index. Several axes have a check each, which stays.
    if (n->op == Select && n->args[0]->op == Valid && n->args[0]->args[1]->op != Index && n->args[1]->op == Load &&
        !same(args[1]->args[0], n->args[1]->args[0]))
      return args[1];
    if (branch) always = false;
    if (n->op == For) loops.push_back(n);
    auto body = each(n->body, change);
    if (n->op == For) loops.pop_back();
    always = before;
    return replace(n, {.args = args, .body = body});
  }
};
}

void turn(Program& program, std::vector<Batch>& batches, size_t batch, size_t from) {
  auto variant = batches[from];
  Node loop = variant.loops[0], count = loop->args[1];
  if (loop->op != Parallel || !loop->name.empty() || loop->args.size() > 2 || count->op != Range) return;
  Turner turner{program, variant};
  loop = turner.visit(loop);
  batches[batch].refused = turner.refused;
  if (!turner.found) return;
  auto turn = *turner.found;
  auto wide = [](Code op, Node a, Node b) { return make(op, I64, {a, b}); };
  auto least = [](Node a, int64_t k) { return make(GreaterEqual, BOOL, {a, literal(I64, show(k))}); };
  Node rows = wide(Sub, turn.rows, literal(I64, "1"));
  Node end = wide(Add, wide(Add, wide(Mul, rows, turn.step), turn.base), turn.columns);
  turn.tests = {least(turn.base, 0), least(turn.step, 0), least(turn.rows, 1), least(turn.columns, 1),
                make(GreaterEqual, BOOL, {make(Length, I32, {turn.array}), end})};
  turn.variant = int(batches.size());
  variant.loops = {loop}, variant.fast = {}, variant.tests = variant.tests + turn.tests;
  variant.arrays.push_back({turn.copy->name, turn.copy->type, "read"});
  batches[batch].turn = turn;
  batches.push_back(variant);
}
}
