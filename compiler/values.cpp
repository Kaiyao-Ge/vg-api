#include "values.hpp"

#include "borrows.hpp"
#include "layout.hpp"
#include "streams.hpp"

namespace vg {
namespace {
bool isFormula(Node node) {
  return is(node, Literal, Var, Member, Select, Builtin) || computes(node->op);
}

// Collects the nodes that are always evaluated, whichever arms the conditions choose.
void certain(Node node, std::vector<Node>& found) {
  found.push_back(node);
  for (Node a : node->op == Select ? Nodes(node->args.first(1)) : node->args) certain(a, found);
}

struct Formula {
  Node value;
  std::vector<Node> all, always;
};

struct Inliner {
  static constexpr size_t most = 256;  // Nodes of one formula. They can double with every function that calls another.
  Table<Function>& functions;
  const Records& state;
  Table<Formula> formulas = {};

  // The body of a function, with the formulas that it calls already inlined. `value` is empty if the body is more than
  // arithmetic on the parameters.
  const Formula& formula(string_view name) {
    if (auto known = formulas.find(name)) return *known;
    auto& result = formulas[name];
    auto& fn = functions.at(name);
    if (fn.body.size() != 1 || fn.body[0]->op != Return || fn.body[0]->args.empty()) return result;
    Node value = rewrite(fn.body[0]->args[0], fn.stage);
    auto all = walk(value);
    // The callee has its own copy of an array or of a record with arrays, so these are not inlined.
    auto plain = [&](Node n) { return isFormula(n) && !n->type->resource() && !state.has(n->type->name); };
    if (all.size() > most || !std::ranges::all_of(all, plain)) return result;
    result = {value, all, {}};
    certain(value, result.always);
    return result;
  }

  Node rewrite(Node node, string_view stage) {
    if (node->args.empty() && node->body.empty()) return node;
    node = rebuilt(node, [&](Node n) { return rewrite(n, stage); });
    if (node->op != Call || !functions.has(node->name)) return node;
    auto& found = formula(node->name);
    // A call among the arguments of CPU code can change the other arguments.
    if (!found.value ||
        (stage == "cpu" && std::ranges::any_of(walk(node->args), [](Node n) { return is(n, Call, Sequence); })))
      return node;
    auto& params = functions.at(node->name).params;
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
    return fill(fill, found.value);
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
  // Returns true for a layer or mip level of an image, also if a Sequence computes its number first.
  static bool part(Node arg) { return arg->op == Sequence ? part(arg->args[0]) : isPart(arg); }

  Node bind(Node arg, std::vector<Node>& before) {
    Node result = var(arg->type, fresh(reserved, "vgArg"));
    before.push_back(make(Let, {result, arg}));
    return result;
  }

  // Returns true if a call cannot change this operand. Most operations only name an array, but Construct, Reshape and
  // Build copy its handle.
  bool settled(Node node, Node arg) const {
    if (arg->type->resource()) return !location(arg).empty() && !is(node, Construct, Reshape, Build);
    return is(arg, Literal, Var) && !state.has(arg->type->name);
  }

  // The name of an image stays in the expression. The numbers of its layer and mip level are bound in `before`.
  Node place(Node node, Node arg, std::vector<Node>& before) {
    if (!isPart(arg)) return arg;
    Node base = place(node, arg->args[0], before), index = arg->args[1];
    return replace(arg, {.args = {{base, settled(node, index) ? index : bind(index, before)}}});
  }

  Node order(Node node) {
    if (node->args.empty() && node->body.empty()) return node;
    node = rebuilt(node, [&](Node n) { return order(n); });
    if (node->args.empty() || is(node, Let, For, Select, Return) || (node->op == Assign && !part(node->args[0])))
      return node;
    std::vector<Node> args(node->args.begin(), node->args.end()), before;
    // The result is a Sequence inside the expression, so it also works in a conditional arm or a loop condition.
    // `last` is the last operand with a call or a CPU record. Bind the operands before it, so no call can change them.
    size_t last = 0;
    for (size_t i = 0; i < args.size(); ++i)
      if ((state.has(args[i]->type->name) && args[i]->op != Var) || calls(args[i])) last = i;
    // C++ may evaluate the operands that stay in one expression in any order.
    auto rest = node->args.skip(last + 1);
    if (calls(args[last]) && !std::ranges::all_of(rest, [&](Node a) { return settled(node, a); })) ++last;
    auto fn = node->op == Call ? functions.find(node->name) : nullptr;
    for (size_t i = 0; i < args.size(); ++i) {
      if (args[i]->op == Sequence && part(args[i])) {
        before += args[i]->body;
        args[i] = args[i]->args[0];  // The operation needs the layer or mip level itself as its operand.
      }
      if (i >= last) continue;
      const bool written = fn && (fn->writable.has(fn->params.at(i)->name) ||
                                  (fn->external && fn->external->at(i).ends_with("write")));
      args[i] = written || settled(node, args[i]) ? place(node, args[i], before) : bind(args[i], before);
    }
    if (before.empty()) return node;
    return make(Sequence, node->type, {replace(node, {.args = args})}, {}, before);
  }
};
}

void inlineCalls(Table<Function>& functions, Names& reserved, const Records& state) {
  Inliner inliner{functions, state};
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
