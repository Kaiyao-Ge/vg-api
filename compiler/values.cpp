#include "values.hpp"

#include "borrows.hpp"
#include "layout.hpp"
#include "streams.hpp"

namespace vg {
namespace {
bool isFormula(Node node) {
  return is(node, Literal, Var, Member, Select, Builtin) || computes(node->op);
}

// What is evaluated whichever arms the conditions choose.
void certain(Node node, std::vector<Node>& found) {
  found.push_back(node);
  for (Node a : node->op == Select ? Nodes(node->args.first(1)) : node->args) certain(a, found);
}

struct Formula {
  Node value;
  std::vector<Node> all, always;
};

struct Inliner {
  Table<Function>& functions;
  const Records& state;
  Table<Formula> formulas = {};

  // The body, itself without such calls. No value if it is more than arithmetic with the parameters.
  const Formula& formula(string_view name) {
    if (auto known = formulas.find(name)) return *known;
    auto& result = formulas[name];
    auto& fn = functions.at(name);
    if (fn.body.size() != 1 || fn.body[0]->op != Return || fn.body[0]->args.empty()) return result;
    Node value = rewrite(fn.body[0]->args[0], fn.stage);
    auto all = walk(value);
    // An array or a record with arrays is a copy in the callee.
    auto plain = [&](Node n) { return isFormula(n) && !n->type->resource() && !state.has(n->type->name); };
    if (!std::ranges::all_of(all, plain))
      return result;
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
      // How often the parameter occurs, and how often no arm of a condition can skip it.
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

struct Order {
  const Table<Function>& functions;
  Names& reserved;
  const Records& state;

  static bool calls(Node node) {
    return std::ranges::any_of(walk(node), [](Node n) { return n->op == Call || n->name == "nextFrame"; });
  }
  // Does this name a part of an image, perhaps after the calls for its numbers?
  static bool part(Node arg) { return arg->op == Sequence ? part(arg->args[0]) : isPart(arg); }

  Node bind(Node arg, std::vector<Node>& before) {
    Node result = var(arg->type, fresh(reserved, "vgArg"));
    before.push_back(make(Let, {result, arg}));
    return result;
  }

  // A call cannot change these. Most operations only name an array, but some copy its handle.
  bool settled(Node node, Node arg) const {
    if (arg->type->resource()) return !location(arg).empty() && !is(node, Construct, Reshape, Build);
    return is(arg, Literal, Var) && !state.has(arg->type->name);
  }

  // A name stays in the expression, but the numbers of a part are evaluated in their turn.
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
    // Keep the sequence inside its expression, including in a conditional arm or loop condition.
    // The last operand with a call or a CPU record. Those before it get names, so nothing can change them.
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
        args[i] = args[i]->args[0];  // The operation has to see which part it is.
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

void inlineCalls(Table<Function>& functions, const Records& state) {
  Inliner inliner{functions, state};
  for (auto& [_, fn] : functions) fn.body = each(fn.body, [&](Node s) { return inliner.rewrite(s, fn.stage); });
}

void orderValues(Table<Function>& functions, Names& reserved, const Records& state) {
  Order order{functions, reserved, state};
  for (auto& [_, fn] : functions)
    if (fn.stage == "cpu") fn.body = each(fn.body, [&](Node s) { return order.order(s); });
}
}
