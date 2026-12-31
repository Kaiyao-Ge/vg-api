#include "values.hpp"

#include "access.hpp"
#include "borrows.hpp"
#include "instructions.hpp"
#include "layout.hpp"
#include "streams.hpp"

namespace vg {
namespace {
// Substitution can reorder operands and moves the formula's diagnostic site.
// CPU builtins include input operations and checked string indexing.
bool isFormula(Node node, string_view stage) {
  if (node->op == Builtin) return stage != "cpu" || instruction(node);
  return is(node, Literal, Var, Member, Select) || computes(node->op);
}

// Collects the nodes that are always evaluated, whichever arms the conditions choose.
void certain(Node node, std::vector<Node>& found) {
  found.push_back(node);
  for (Node a : node->op == Select ? Nodes(node->args.first(1)) : node->args) certain(a, found);
}

struct Formula {
  Node value;
  std::vector<Node> all, always;
  bool locals = false;  // A local definition was expanded here or in a callee.
};

struct Inliner {
  static constexpr size_t most = 256;  // Nodes of one formula. They can double with every function that calls another.
  // Build formulas from the original bodies. Earlier rewrites may already have removed calls to named calculations.
  const Table<Function> functions;
  const Records& state;
  const Table<SteadyCall, const Site*>& steadyCalls;
  Table<Formula> formulas = {};

  // A straight-line integer calculation may give names to intermediate results. Consume each definition exactly
  // once. Checking the use counts before substitution also bounds the size of the expanded expression.
  Node expression(const Function& fn, bool& locals) {
    if (fn.body.empty() || fn.body.back()->op != Return || fn.body.back()->args.empty()) return {};
    Node result = rewrite(fn.body.back()->args[0], fn.stage, &locals);
    if (fn.body.size() == 1) return result;
    locals = true;
    if (fn.stage != "gpu" || fn.result != I32 || !fn.writable.empty() || fn.body.size() > most) return {};
    Table<Node, Node> values;
    Table<int, Node> uses;
    size_t size = 0;
    auto append = [&](Node expr) {
      for (Node n : walk(expr)) {
        if (++size > most || n->type != I32 || !is(n, Literal, Var, Neg, Add, Sub, Mul)) return false;
        if (n->op == Var) ++uses[n];
      }
      return true;
    };
    for (Node s : Nodes(fn.body).drop(1)) {
      if (s->op != Let) return {};
      Node local = s->args[0], value = rewrite(s->args[1], fn.stage);
      if (values.has(local) || has(fn.params, local) || !append(value)) return {};
      values[local] = substitute(value, values);
    }
    if (!append(result)) return {};
    for (auto& [local, _] : values)
      if (uses.get(local) != 1) return {};
    return substitute(result, values);
  }

  // The body of a function, with the formulas that it calls already inlined. `value` is empty if the body is more than
  // arithmetic on the parameters.
  const Formula& formula(string_view name) {
    if (auto known = formulas.find(name)) return *known;
    auto& result = formulas[name];
    auto& fn = functions.at(name);
    bool locals = false;
    Node value = expression(fn, locals);
    if (!value) return result;
    auto all = walk(value);
    // The callee has its own copy of an array or of a record with arrays, so these are not inlined.
    auto plain = [&](Node n) { return isFormula(n, fn.stage) && !n->type->resource() && !state.has(n->type->name); };
    if (all.size() > most || !std::ranges::all_of(all, plain)) return result;
    result = {value, all, {}, locals};
    certain(value, result.always);
    return result;
  }

  Node rewrite(Node node, string_view stage, bool* locals = nullptr) {
    if (node->args.empty() && node->body.empty()) return node;
    node = rebuilt(node, [&](Node n) { return rewrite(n, stage, locals); });
    if (node->op != Call || !functions.has(node->name) || steadyCalls.has(node->site)) return node;
    auto& found = formula(node->name);
    if (!found.value ||
        (stage == "cpu" && !std::ranges::all_of(walk(node->args), [](Node n) {
          return is(n, Global, Length, Axis) || isFormula(n, "cpu");
        })))
      return node;
    auto& fn = functions.at(node->name);
    // Local definitions may put arguments in a different order. Keep calls, loads and other effectful operands at
    // the original call site.
    auto safe = [](Node n) {
      return is(n, Literal, Var, Neg, Add, Sub, Mul) || (is(n, Length, Axis) && n->args.size() == 1);
    };
    if (found.locals && !std::ranges::all_of(walk(node->args), safe)) return node;
    auto& params = fn.params;
    Table<Node, Node> values;
    for (size_t i = 0; i < params.size(); ++i) {
      // The parameter must occur exactly once, and not in an arm that a condition can skip.
      auto once = [&](Nodes nodes) {
        return std::ranges::count_if(nodes, [&](Node n) { return n->op == Var && same(n, params[i]); }) == 1;
      };
      if (!is(node->args[i], Literal, Var) && (!once(found.all) || !once(found.always))) return node;
      values[params[i]] = node->args[i];
    }
    auto fill = [&](auto& fill, Node n) -> Node {
      if (auto value = values.find(n)) return *value;
      auto args = each(n->args, [&](Node a) { return fill(fill, a); });
      return replace(n, {.args = args, .site = node->site});
    };
    Node result = fill(fill, found.value);
    if (found.locals) {
      // A constant or a function of a single lane could now cause a static error in an uncalled loop. A bare
      // alias of that lane would move a subscript error to dispatch. Leave these calls at their original sites.
      Node lane;
      for (Node n : walk(result))
        if (n->op == Var) {
          lane = n;
          break;
        }
      if (affine(result, lane)) return node;
      if (locals) *locals = true;
    }
    return result;
  }
};

// Puts small functions that read elements into the parallel loops that call them. Their checks can then use the range
// and the conditions of the loop.
struct Reader {
  static constexpr size_t most = 256;  // Nodes of one body.
  const Table<Function>& functions;
  Names& reserved;
  const Records& state;
  Table<std::vector<Node>> bodies = {};

  // The body with the calls in it already replaced. It is empty if the call must stay.
  const std::vector<Node>& body(string_view name) {
    if (auto known = bodies.find(name)) return *known;
    std::vector<Node> steps;
    auto& fn = functions.at(name);
    if (fn.stage == "gpu" && !fn.entry() && fn.writable.empty() && !fn.body.empty() && fn.body.back()->op == Return &&
        std::ranges::all_of(Nodes(fn.body).drop(1), [](Node s) { return s->op == Let; }))
      steps = each(fn.body, [&](Node s) { return rewrite(s); });
    auto all = walk(steps);
    if (all.size() > most || !contain(steps, Load) ||
        std::ranges::any_of(all, [&](Node n) { return state.has(n->type->name); }))
      steps.clear();
    return bodies[name] = steps;
  }

  Node rewrite(Node node) {
    node = rebuilt(node, [&](Node n) { return rewrite(n); });
    if (node->op != Call || !functions.has(node->name)) return node;
    auto steps = body(node->name);
    if (steps.empty() || std::ranges::any_of(node->args, [](Node a) { return a->type->resource() && a->op != Var; }))
      return node;
    Table<Node, Node> values;
    std::vector<Node> before;
    auto& params = functions.at(node->name).params;
    for (size_t i = 0; i < params.size(); ++i) {
      Node value = node->args[i];
      if (!is(value, Literal, Var)) {
        value = var(value->type, fresh(reserved, params[i]->name));
        before.push_back(make(Let, {value, node->args[i]}, {}, {}, node->site));
      }
      values[params[i]] = value;
    }
    for (Node n : walk(steps))
      if (n->op == Let) values[n->args[0]] = var(n->args[0]->type, fresh(reserved, n->args[0]->name));
    for (Node& s : steps) s = substitute(s, values);
    before += Nodes(steps).drop(1);
    Node result = steps.back()->args[0];
    return before.empty() ? result : make(Sequence, node->type, {result}, {}, before, node->site);
  }
};

struct Order {
  const Table<Function>& functions;
  Names& reserved;
  const Records& state;

  static bool calls(Node node) {
    return std::ranges::any_of(walk(node), [](Node n) { return n->op == Call || n->name == "nextFrame"; });
  }
  Node bind(Node arg, std::vector<Node>& before) {
    Node result = var(arg->type, fresh(reserved, "vgArg"));
    before.push_back(make(Let, {result, arg}));
    return result;
  }

  // Returns true if a call cannot change this operand. Most operations only name an array, but Construct, Reshape and
  // Build copy its handle.
  static bool row(Node n) {
    while (n->op == Member || isPart(n)) n = n->args[0];
    return n->op == ObjectItem;
  }
  bool settled(Node node, Node arg) const {
    if (row(arg)) return false;
    if (arg->type->resource()) return !isPart(arg) && !location(arg).empty() && !is(node, Construct, Reshape, Build);
    return is(arg, Literal, Var) && !state.has(arg->type->name);
  }

  // Keep the root slot. A later argument may replace its value before the borrow starts.
  Node place(Node node, Node arg, std::vector<Node>& before) {
    if (arg->op == Member && row(arg)) return replace(arg, {.args = {{place(node, arg->args[0], before)}}});
    if (!isPart(arg) && arg->op != ObjectItem) return arg;
    Node base = place(node, arg->args[0], before), index = arg->args[1];
    return replace(arg, {.args = {{base, settled(node, index) ? index : bind(index, before)}}});
  }

  bool callsInArguments(Node node) const {
    for (Node n : walk(node->args)) {
      if (is(n, Call, Sequence) || n->name == "nextFrame" ||
          (state.has(n->type->name) && !is(n, Var, Member, Construct, ObjectItem))) return true;
      // Row coordinates are evaluated once before expanding fields. Only move
      // arithmetic that cannot fail ahead of an earlier argument's bounds checks.
      if (n->op == ObjectItem)
        for (Node i : walk(n->args[1]))
          if (!is(i, Literal, Var, Add, Sub, Mul, Neg) &&
              !(is(i, Mod, Div) && i->args[1]->op == Literal && integer(i->args[1]) > 0)) return true;
    }
    return false;
  }

  Node order(Node node, bool target = false) {
    if (node->args.empty() && node->body.empty()) return node;
    auto fn = node->op == Call ? functions.find(node->name) : nullptr;
    auto written = [&](size_t i) {
      return (i == 0 && (is(node, Assign, Clear) || (target && isPart(node)) ||
                         (node->op == Store && row(node->args[0])))) ||
             (fn && (fn->writable.has(fn->params.at(i)->name) ||
                     (fn->external && fn->external->at(i).ends_with("write"))));
    };
    std::vector<Node> args, before;
    for (Node arg : node->args) args.push_back(order(arg, isPart(arg) && written(args.size())));
    node = replace(node, {.args = args, .body = each(node->body, [&](Node n) { return order(n); })});
    if (!target && node->op == Slice && args[0]->op == Slice && calls(args[1])) {
      // In a[i][f(&a)] the first selection is already a value when f starts.
      Node saved = bind(args[0], before);
      args[0] = make(Sequence, saved->type, {saved}, {}, before, args[0]->site);
      return replace(node, {.args = args});
    }
    if (node->args.empty() || isPart(node) || is(node, Let, For, Select, Return, ObjectItem) ||
        (node->op == Assign && !isPart(node->args[0])))
      return node;
    // Direct record arguments are decomposed by bindValues. With no intervening call or
    // conditional record, placed() can evaluate their leaves in source order without saving slices.
    if (node->op == Call && std::ranges::any_of(node->args, [&](Node n) {
          return state.has(n->type->name);
        }) && !callsInArguments(node))
      return node;
    // The result is a Sequence inside the expression, so it also works in a conditional arm or a loop condition.
    // `last` is the last operand with a call or a CPU record. Bind the operands before it, so no call can change them.
    size_t last = node->op == Load && args[0]->op == Slice ? 1 : 0;
    for (size_t i = 0; i < args.size(); ++i)
      if ((state.has(args[i]->type->name) && args[i]->op != Var) || calls(args[i])) last = std::max(last, i);
    // C++ may evaluate the operands that stay in one expression in any order.
    auto rest = node->args.skip(last + 1);
    if (calls(args[last]) && !std::ranges::all_of(rest, [&](Node a) { return settled(node, a); })) ++last;
    // A later call can replace the entire table. Capture its writable coordinates now,
    // but resolve the row only after evaluating every remaining argument.
    if (fn && std::ranges::any_of(args, calls))
      for (size_t i = 0; i < args.size(); ++i)
        if (written(i) && row(args[i])) last = args.size();
    // Native calls compare the original locations, including their input views. placed() sequences them without
    // turning an early input into an independent copy.
    if (fn && fn->external && std::ranges::any_of(args, isPart)) return node;
    for (size_t i = 0; i < args.size(); ++i) {
      if (i >= last) continue;
      args[i] = written(i) || settled(node, args[i]) ? place(node, args[i], before) : bind(args[i], before);
    }
    if (before.empty()) return node;
    return make(Sequence, node->type, {replace(node, {.args = args})}, {}, before);
  }
};
}

void inlineCalls(Table<Function>& functions, Names& reserved, const Records& state,
                 const Table<SteadyCall, const Site*>& steadyCalls) {
  Inliner inliner{functions, state, steadyCalls};
  for (auto& [_, fn] : functions) fn.body = each(fn.body, [&](Node s) { return inliner.rewrite(s, fn.stage); });
  Reader reader{functions, reserved, state};
  for (auto& [_, fn] : functions)
    if (fn.entry())
      for (Node& s : fn.body)
        if (s->op == Parallel) s = reader.rewrite(s);
}

void orderValues(Table<Function>& functions, Names& reserved, const Records& state) {
  Order order{functions, reserved, state};
  for (auto& [_, fn] : functions)
    if (fn.stage == "cpu") fn.body = each(fn.body, [&](Node s) { return order.order(s); });
}
}
