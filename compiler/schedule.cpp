#include "schedule.hpp"

#include "access.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
namespace {
struct Interval {
  Node low, high;  // Inclusive. Both fit in i32 when the preceding tests hold.
};

bool one(Node x) { return x && x->op == Literal && integer(x) == 1; }

void skip(Batch& batch, string_view reason) {
  if (batch.scheduleReason.empty()) batch.scheduleReason = reason;
}

struct Proof {
  Batch& batch;
  Nodes params, indices, counts;
  Schedule& plan;
  Node zero = number(0), unit = number(1);
  Node counter = {}, limit = {};
  Set<Node> locals = {};
  bool borders = false;
  int contiguous = -1;

  bool reject(string_view reason) {
    skip(batch, reason);
    return false;
  }

  bool scalar(Node x) const {
    if (x->type != I32) return false;
    if (is(x, Axis, Length))
      return x->args.size() == 1 && x->args[0]->op == Var && x->args[0]->type->name == "Array";
    return is(x, Literal, Global) || (x->op == Var && has(params, x));
  }

  // Only inline immutable aliases of launch scalars. A reduction bound
  // must also be available before the callback and outside all four lanes.
  Node aliases(Node loop) {
    auto integerLocal = [](Node s) { return s->op == Let && s->args[0]->type == I32; };
    if (std::ranges::none_of(loop->body, integerLocal)) return loop;
    Set<Node> defined, changed;
    for (Node n : walk(loop->body))
      if (n->op == Assign || (n->op == Let && !defined.add(n->args[0]))) changed.add(n->args[0]);
    Table<Node, Node> bindings;
    std::vector<Node> body;
    for (Node s : loop->body) {
      if (!integerLocal(s)) {
        body.push_back(bindings.empty() ? s : substitute(s, bindings));
        continue;
      }
      Node key = s->args[0], value = s->args[1];
      if (key->op != Var || changed.has(key) || has(params, key) || has(indices, key)) {
        reject("mutable or shadowed integer local");
        return {};
      }
      value = bindings.get(value, value);
      if (!scalar(value)) {
        reject("integer local requires a direct scalar alias");
        return {};
      }
      bindings[key] = value;
    }
    return replace(loop, {.body = body});
  }

  void require(Code op, Node x, Node y) {
    if (op == GreaterEqual && same(x, y)) return;
    Node test = make(op, BOOL, {x, y});
    if (!has(plan.tests, test)) plan.tests.push_back(test);
  }

  // Even on a failed path, evaluate each wider operation on two i32 operands.
  // The narrow result feeds later comparisons without any overflow promises.
  Node checked(Code op, Node x, Node y) {
    Node wide = make(op, I64, {x, y});
    require(GreaterEqual, wide, number(INT32_MIN));
    require(LessEqual, wide, number(INT32_MAX));
    return make(op, I32, {x, y});
  }

  Interval bounds(Node x) {
    if (scalar(x)) return {x, x};
    for (int k : {0, 1})
      if (same(x, indices[k])) return {zero, make(Sub, I32, {counts[k], unit})};
    if (counter && same(x, counter)) return {zero, make(Sub, I32, {limit, unit})};
    if (!is(x, Add, Sub, Mul) || x->type != I32) return {};
    auto a = bounds(x->args[0]), b = bounds(x->args[1]);
    if (!a.low || !b.low) return {};
    if (x->op == Mul) {
      require(GreaterEqual, a.low, zero);
      require(GreaterEqual, b.low, zero);
    }
    if (x->op == Sub) std::swap(b.low, b.high);
    return {checked(x->op, a.low, b.low), checked(x->op, a.high, b.high)};
  }

  // A single occurrence through sums and, optionally, one invariant factor.
  // Never use a wrapped product of strides as evidence of injectivity.
  Node step(Node x, Node axis) const {
    if (same(x, axis)) return unit;
    if (!occurs(axis, {x})) return zero;
    if (!is(x, Add, Sub, Mul)) return {};
    auto a = x->args[0], b = x->args[1];
    if (occurs(axis, {b})) {
      if (x->op == Sub || occurs(axis, {a})) return {};
      std::swap(a, b);
    }
    Node d = step(a, axis);
    if (x->op != Mul) return d;
    return one(d) && scalar(b) ? b : Node();
  }

  // True only for tests that are tautologies one cell inside every edge.
  Node neighbor(Node test) {
    for (int k : {0, 1}) {
      Node i = indices[k], next = make(Add, I32, {i, unit});
      if (same(test, make(Greater, BOOL, {i, zero}))) return make(Sub, I32, {i, unit});
      if (same(test, make(Less, BOOL, {next, counts[k]}))) return next;
    }
    return {};
  }

  Node origin(Node array) const {
    return batch.versions.has(array->name) ? var(array->type, batch.origin(array->name)) : array;
  }

  // A check may be removed only for the same index and the same bounds.
  // versionLoop redirects the store, but its Valid still names the input.
  bool covers(Node test, Node access) const {
    Node source = origin(access->args[0]), index = access->args[1];
    if (test->op == Valid) {
      Node size = index->op == Index ? shape(source) : make(Length, I32, {source});
      return same(test->args[0], index) && same(test->args[1], size);
    }
    if (test->op != Claim || test->args[0]->op != Reserve) return false;
    auto reserve = test->args[0]->args;
    return batch.owners.get(reserve[0]->name) == source->name && same(reserve[1], index) &&
           same(test->args[1], index);
  }

  bool address(Node n, Node guarded) {
    Node array = n->args[0], index = n->args[1];
    if (array->type->name != "Array" || !is(array, Var, Global)) return false;
    Node source = origin(array);
    auto at = axes(index), sides = axes(shape(source));
    // Flat indexing of a higher-rank array uses its total length.
    if (index->op != Index) sides = {make(Length, I32, {source})};
    if (at.size() != sides.size()) return false;
    ScheduledAccess use{array, index, n->op == Store, {}};
    bool unitAxis[2] = {};
    for (size_t j = 0; j < at.size(); ++j) {
      Node x = at[j];
      if (guarded && same(x, guarded)) {
        // i > 0 protects i-1. For i+1 the branch itself excludes the last cell.
        x = x->args[0];
      }
      auto range = bounds(x);
      if (!range.low) return reject("unproved index bounds");
      require(GreaterEqual, range.low, zero);
      require(Less, range.high, sides[j]);
    }
    // A valid multidimensional coordinate fits the array's i32 extent at
    // every row-major prefix, since all its dimensions are positive.
    for (int k : {0, 1}) {
      Node d = zero;
      for (size_t j = 0; j < at.size(); ++j) {
        if (!occurs(indices[k], {at[j]})) continue;
        if (!same(d, zero)) {
          d = {};
          break;
        }
        d = step(at[j], indices[k]);
        if (j + 1 < at.size())
          d = j + 2 == at.size() && one(d) ? sides.back() : Node();
      }
      use.stride[k] = d;
      unitAxis[k] = one(d);
    }
    plan.accesses.push_back(use);
    if (!use.write) return true;
    for (int k : {1, 0}) {
      if (!unitAxis[k]) continue;
      if (at.size() == 1) {
        Node pitch = use.stride[1 - k];
        if (!pitch) continue;
        require(GreaterEqual, pitch, counts[k]);
      } else {
        // Different coordinates must recover both launch indices.
        if (!has(at, indices[0]) || !has(at, indices[1])) continue;
      }
      contiguous = k;
      return true;
    }
    return reject("unproved independent stores");
  }

  // Accept a single final store and no other effects beyond lane-local
  // computation. Each omitted check guards an access proved here.
  bool expression(Node x, Node guarded = {}) {
    if (x->op == Load) return address(x, guarded);
    if (x->op == Select) {
      auto args = x->args;
      if (args[0]->op == Valid)
        return args[1]->op == Load && covers(args[0], args[1]) && address(args[1], guarded);
      Node adjacent = neighbor(args[0]);
      if (!adjacent || guarded) return reject("unsupported branch");
      if (!expression(args[1], adjacent) || !expression(args[2])) return false;
      borders = true;
      return true;
    }
    if (is(x, Axis, Length)) return scalar(x);
    if (is(x, Var, Global, Literal)) return true;
    if (x->op == Cast && x->type != F32) return reject("unsupported cast");
    const bool pure = x->op == Builtin && among(x->name, "min", "max", "abs", "sqrt", "floor");
    if (!is(x, Add, Sub, Mul, Neg, Cast) && !(x->op == Div && x->type == F32) && !pure)
      return reject("unsupported expression");
    for (Node a : x->args)
      if (!expression(a, guarded)) return false;
    return true;
  }

  bool body(Nodes statements) {
    if (statements.empty()) return reject("missing store");
    for (Node s : statements.drop(1)) {
      if (s->op == For) {
        if (s->args[0]->op != Let) return reject("unsupported reduction");
        auto range = countedRange(s);
        if (counter || !range || range->start || !scalar(range->bound)) return reject("unsupported reduction");
        counter = range->index;
        limit = range->bound;
        require(Greater, limit, zero);
        for (Node update : s->body)
          if (!local(update)) return false;
      } else if (!local(s)) return false;
    }
    Node store = statements.back();
    while (store->op == If && store->body.size() == 1 && is(store->args[0], Valid, Claim))
      store = store->body[0];
    if (store->op != Store || store->args.size() != 3) return reject("requires a single final store");
    if (!expression(store->args[2]) || !address(store, {})) return reject("unsupported access or expression");
    for (Node wrapper = statements.back(); wrapper.at != store.at; wrapper = wrapper->body[0])
      if (!covers(wrapper->args[0], store)) return reject("unmatched store guard");
    for (auto& read : plan.accesses)
      if (!read.write && read.array->name == store->args[0]->name && !same(read.index, store->args[1]))
        return reject("possible cross-lane dependency");
    // Prefer unit stores. For point updates, keep the original order on
    // equal locality. Broadcast and unit reads both have useful locality.
    int score[2] = {};
    for (auto& use : plan.accesses)
      for (int k : {0, 1})
        if (one(use.stride[k]) || same(use.stride[k], zero)) ++score[k];
    plan.swap = contiguous == 0 && (counter || score[0] > score[1]);
    return !counter || !borders || reject("reduction with borders");
  }

  bool analyze(Node loop) {
    for (Node size : counts) {
      if (!scalar(size)) return reject("unsupported launch extent");
      require(Greater, size, zero);
    }
    loop = aliases(loop);
    return loop && body(loop->body);
  }

  bool local(Node s) {
    if (!is(s, Let, Assign)) return reject("unsupported loop statement");
    Node var = s->args[0];
    if (var->op != Var || var->type != F32 || !expression(s->args[1])) return reject("unsupported local");
    return (s->op == Let ? locals.add(var) : locals.has(var)) || reject("non-local or duplicate assignment");
  }
};

// Flatten only changes addresses, never adds branches. The proof accepts
// exactly the Valid/Claim wrappers and the one-cell neighbor conditions.
// Reuse the checked tree up to the ancestors of each removed condition.
Node simplify(Node x, bool interior) {
  if (x->op == Select && (interior || x->args[0]->op == Valid)) return simplify(x->args[1], interior);
  if (x->op == If && is(x->args[0], Valid, Claim)) return simplify(x->body[0], interior);
  bool changed = false;
  auto visit = [&](Node child) {
    Node result = simplify(child, interior);
    changed |= child.at != result.at;
    return result;
  };
  auto args = each(x->args, visit), body = each(x->body, visit);
  return changed ? replace(x, {.args = args, .body = body}) : x;
}

bool rectangle(Node loop) {
  if (loop->args.size() != 2 || !loop->name.empty()) return false;
  Node index = loop->args[0], count = loop->args[1];
  return index->op == Index && index->args.size() == 2 && count->op == Range && count->args.size() == 2;
}
}

void schedule(Batch& batch, Node loop, Node flat, Nodes params) {
  if (!rectangle(loop)) return skip(batch, "requires a plain rectangular 2D range");
  if (!batch.sparseKeys.empty()) return skip(batch, "sparse ownership");
  Node index = loop->args[0], count = loop->args[1];
  auto result = std::make_shared<Schedule>();
  Proof proof{batch, params, index->args, count->args, *result};
  if (!proof.analyze(loop)) return;
  flat = proof.aliases(flat);
  if (!flat) return;
  result->loop = simplify(flat, false);
  if (proof.borders) result->interior = simplify(result->loop, true);
  for (Node s : result->loop->body)
    if (s->op == For) result->reduction = s;
  batch.schedule = result;
}

void orderShader(Batch& batch, Node coordinates, Nodes params) {
  Node& loop = batch.loops[0];
  if (!rectangle(coordinates)) return skip(batch, "requires a plain rectangular 2D range");
  if (!batch.owners.empty()) return skip(batch, "ownership checks");
  for (Node n : walk(loop)) {
    if (n->op == For) return skip(batch, "nested loop");
    if (is(n, Valid, Claim, Intact)) return skip(batch, "runtime checks remain");
  }
  // Use the coordinate tree for scoring only. No tests from the native
  // proof are assumed here, and no shader checks or stores are removed.
  Schedule candidate;
  Proof proof{batch, params, coordinates->args[0]->args, coordinates->args[1]->args, candidate};
  if (!proof.analyze(unchecked(coordinates).first)) return;
  if (!candidate.swap) return skip(batch, "no locality gain");
  const auto& output = candidate.accesses.back();
  if (output.index->op != Index || output.index->args.size() != 2)
    return skip(batch, "requires a 2D store");

  // Keep the launch shape, bindings, and all logical coordinates. Only the
  // quotient and remainder used to recover them change. A direct access
  // flattened to vgIndex still needs the source iteration number.
  Node index = loop->args[0], count = loop->args[1], first = index->args[0], second = index->args[1];
  Node width = count->args[0], quotient = make(Div, I32, {lane(), width});
  Node remainder = make(Sub, I32, {lane(), make(Mul, I32, {second, width})});
  Node mapped = replace(index, {.body = {{make(Let, {second, quotient}), make(Let, {first, remainder})}}});
  Table<Node, Node> logical;
  logical[lane()] = make(Add, I32, {make(Mul, I32, {first, count->args[1]}), second});
  auto body = each(loop->body, [&](Node s) { return substitute(s, logical); });
  loop = replace(loop, {.args = {{mapped, count}}, .body = body});
  batch.swapped = true;
}
}
