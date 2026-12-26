#include "borrows.hpp"

#include <unordered_set>

#include "parser.hpp"

namespace vg {
void borrowError(string_view message, const Site* site) { fail("E0103", message, site); }

Uses* newUses() {
  return std::construct_at(std::pmr::polymorphic_allocator<Uses>(&now->memory).allocate(1), &now->memory);
}

namespace {
using Path = std::vector<string_view>;

// Where an array or CPU record comes from if it is passed without a copy.
std::vector<Path> origins(Node value) {
  if (value->op == Select) {
    auto result = origins(value->args[1]);
    for (auto& path : origins(value->args[2])) result.push_back(path);
    return result;
  }
  auto path = location(value);
  if (path.empty()) return {};
  return {path};
}

bool overlaps(const Path& a, const Path& b) {
  const auto count = std::min(a.size(), b.size());
  return count && std::equal(a.begin(), a.begin() + count, b.begin());
}

// Returns true if these two places in one image certainly overlap. Returns false if their layers or levels differ, or
// if one of these numbers is not a literal. The program then compares the numbers before the call.
bool together(Node a, Node b) {
  auto number = [](Node value, Code op) {
    Node result;
    for (; isPart(value); value = value->args[0])
      if (value->op == op) result = value->args[1];
    return result;
  };
  for (Code op : {Layer, Level}) {
    Node x = number(a, op), y = number(b, op);
    if (x && y && (x->op != Literal || y->op != Literal || x->name != y->name)) return false;
  }
  return true;
}

// The global arrays and calls that a body uses, directly or through its calls.
struct Reached {
  Set<> globals = {};
  std::vector<const Use*> calls = {};
  std::unordered_set<const Use*> known = {};

  void add(const Uses& uses) {
    for (auto& use : uses)
      if (!use.call) globals.add(use.global);
      else if (known.insert(&use).second) calls.push_back(&use), add(*use.uses);
  }
};

Reached reached(const Uses& uses) {
  Reached result;
  result.add(uses);
  return result;
}

// The arrays that this function writes, as names in it.
Set<> changes(string_view name, const Table<Function>& functions) {
  Set<> result;
  if (auto fn = functions.find(name))
    for (Node s : fn->body)
      for (auto& [key, mode] : inspect(s, functions).uses)
        if (mode.ends_with("write")) result.add(key.ends_with(".vertices") ? key.substr(0, key.size() - 9) : key);
  return result;
}
}

Path location(Node value) {
  if (is(value, Var, MeshRef)) return {value->name};
  if (isPart(value)) return location(value->args[0]);
  if (value->op != Member) return {};
  auto base = location(value->args[0]);
  if (!base.empty()) base.push_back(value->name);
  return base;
}

void checkRecursion(const Parser& parser) {
  for (auto& [name, uses] : parser.bodyUses)
    if (parser.signatures.at(name).stage == "gpu")
      for (auto call : reached(*uses).calls)
        if (call->uses == uses) fail("E0101", join("Recursive GPU helper ", name), call->call->site);
}

void checkBorrows(const Parser& parser) {
  auto& functions = parser.functions;
  auto writes = [&](string_view name, Nodes args) {
    std::vector<Node> result;
    auto modes = parser.externals.find(name);
    auto& params = parser.signatures.at(name).params;
    for (size_t i = 0; i < params.size(); ++i)
      if (parser.writable.at(name).has(params[i]->name) || (modes && modes->at(i).ends_with("write")))
        result.push_back(args[i]);
    return result;
  };

  Reached all;
  for (auto& [_, uses] : parser.bodyUses) all.add(*uses);
  for (auto use : all.calls) {
    const auto name = use->call->name;
    const auto args = use->call->args;
    const auto site = use->call->site;
    std::vector<Node> active;
    for (Node place : writes(name, args)) {
      auto key = location(place);
      if (key.empty()) borrowError(join(name, ": expected a writable array variable or field"), site);
      if (!parser.externals.has(name)) {
        auto meets = [&](Node other) { return overlaps(key, location(other)) && together(place, other); };
        if (std::ranges::any_of(active, meets))
          borrowError(join(name, ": overlapping writable borrows of ", listed(key, ".")), site);
        if (reached(*use->uses).globals.has(key[0]))
          borrowError(join(name, ": also accesses borrowed global ", key[0]), site);
      }
      active.push_back(place);
    }
    std::vector<Path> saved;
    auto& params = parser.signatures.at(name).params;
    for (size_t i = 0; i < params.size(); ++i) {
      for (Node node : saved.empty() ? std::vector<Node>() : walk(args[i])) {
        if (node->op != Call || !parser.signatures.has(node->name)) continue;
        std::vector<Path> modified;
        for (Node place : writes(node->name, node->args)) modified.push_back(location(place));
        auto globals = reached(*parser.bodyUses.at(node->name)).globals;
        for (auto global : changes(node->name, functions))
          if (globals.has(global)) modified.push_back({global});
        for (auto& x : saved)
          if (std::ranges::any_of(modified, [&](auto& y) { return overlaps(x, y); }))
            borrowError(join(name, ": later argument may modify an earlier array value, save the inner result first"),
                        site);
      }
      Node p = params[i];
      if ((p->type->resource() || parser.state.has(p->type->name)) && !parser.writable.at(name).has(p->name))
        for (auto& path : origins(args[i])) saved.push_back(path);
    }
  }
  for (auto& [name, reader, written, site] : parser.reads) {
    auto& params = functions.at(reader).params;
    for (auto& [key, mode] : inspect(make(Call, params, reader), functions).uses) {
      auto resized = written.find(key);
      if (resized && (mode != "size" || *resized) &&
          std::ranges::none_of(params, [&](Node p) { return p->name == key; }))
        borrowError(join(name, ": writes ", key, " before its last call of ", reader,
                         ", which reads it. Pass an array with the results of the stream"), site);
    }
  }
}

namespace {
struct Binding {
  Parser& parser;
  const Records& state = parser.state;
  Table<std::vector<Node>, Node> slots = {};
  std::vector<Node> outputs = {};  // Those of the function being rewritten.

  bool holds(Node x) const { return state.has(x->type->name); }

  std::vector<Node> fields(Type kind, string_view prefix) {
    std::vector<Node> result;
    for (auto& [name, type] : state.at(kind->name))
      result.push_back(parser.temporary(join(prefix, "_", name), {}, type));
    return result;
  }

  std::vector<Node> variables(Node x) {
    if (!holds(x)) return {x};
    if (!slots.has(x)) slots[x] = fields(x->type, x->name);
    return slots.at(x);
  }

  std::vector<Node> parts(Node x, std::vector<Node>& before) {
    if (!holds(x)) return {rewrite(x)};
    if (x->op == Var) return variables(x);
    if (x->op == Sequence) {
      before += block(x->body);
      return parts(x->args[0], before);
    }
    auto result = fields(x->type, "vgField");
    before += initialize(result, x);
    return result;
  }

  static std::vector<Node> pairs(Code op, Nodes to, Nodes values, const Site* site) {
    std::vector<Node> result;
    for (size_t i = 0; i < std::min(to.size(), values.size()); ++i)
      result.push_back(make(op, {to[i], values[i]}, {}, {}, site));
    return result;
  }

  std::vector<Node> initialize(Nodes to, Node from) {
    std::vector<Node> before;
    // Output slots belong to the caller. A return assigns values to them before leaving the callee, including on an
    // early return.
    if (is(from, Call, Select)) {
      for (Node var : to) before.push_back(make(Let, {var, make(Slot, var->type)}));
      if (from->op == Call) {
        before.push_back(rewrite(from, to));
        return before;
      }
      Node test = parser.temporary("vgTest", {}, BOOL);
      before.push_back(make(Let, {test, rewrite(from->args[0])}));
      Node other = make(Equal, BOOL, {test, literal(BOOL, "false")});
      before.push_back(make(If, {test}, {}, assign(to, from->args[1])));
      before.push_back(make(If, {other}, {}, assign(to, from->args[2])));
      return before;
    }
    auto values = from->op == Construct ? each(from->args, [&](Node a) { return rewrite(a); }) : parts(from, before);
    before += pairs(Let, to, values, from->site);
    return before;
  }

  std::vector<Node> assign(Nodes to, Node from) {
    // Materialize a constructor or call once, before replacing any field.
    std::vector<Node> before;
    auto values = parts(from, before);
    before += pairs(Assign, to, values, from->site);
    return before;
  }

  Node rewrite(Node x, Nodes output = {}) {
    std::vector<Node> before;
    Node value;
    if (x->op == Member && holds(x->args[0])) {
      Node base = x->args[0];
      value = parts(base, before).at(state.at(base->type->name).index(x->name));
    } else if (x->op == Call) {
      std::vector<Node> args;
      for (Node a : x->args) args += parts(a, before);
      args += output;
      value = replace(x, {.type = output.empty() ? x->type : VOID, .args = args});
    } else if (!x->args.empty() || !x->body.empty()) {
      auto args = each(x->args, [&](Node a) { return rewrite(a); });
      value = replace(x, {.args = args, .body = block(x->body)});
    } else {
      return x;
    }
    return before.empty() ? value : make(Sequence, value->type, {value}, {}, before);
  }

  std::vector<Node> block(Nodes body) {
    std::vector<Node> result;
    auto binds = [&](Node a) { return is(a, Let, Assign) && holds(a->args[0]); };
    for (Node s : body) {
      if (binds(s)) {
        auto to = variables(s->args[0]);
        result += s->op == Let ? initialize(to, s->args[1]) : assign(to, s->args[1]);
      } else if (s->op == Return && !outputs.empty()) {
        Node from = s->args[0];
        // These private slots cannot be observed by the source expression.
        if (from->op == Call) result.push_back(rewrite(from, outputs));
        else if (from->op == Construct)
          result += pairs(Assign, outputs, each(from->args, [&](Node a) { return rewrite(a); }), s->site);
        else result += assign(outputs, from);
        result.push_back(replace(s, {.args = Nodes()}));
      } else if (s->op == For && (binds(s->args[0]) || binds(s->args[2]))) {
        // A fieldwise binding needs multiple statements in the loop header.
        Node test = rewrite(s->args[1]), step = s->args[2];
        auto inside = stepFirst(s->body, step);
        inside.push_back(step);
        Node loop = make(While, {test}, {}, block(inside), s->site);
        auto all = block({s->args[0]});
        all.push_back(loop);
        result.push_back(make(If, {literal(BOOL, "true")}, {}, all));
      } else if (holds(s)) {
        result += initialize(fields(s->type, "vgUnused"), s);
      } else {
        result.push_back(rewrite(s));
      }
    }
    return result;
  }
};

// The arguments that this statement or call changes.
std::vector<Node> writtenBy(Node x, const Table<Function>& functions) {
  if (is(x, Store, Merge, Map, Scan, Filter, Assign, Clear)) return {x->args[0]};
  if (x->op == Vertices && updates(x)) return {x->args[1]};
  std::vector<Node> result;
  if (x->op == Coverage) {
    auto targets = attachments(x);
    for (size_t i = 0; i < targets.size(); ++i)
      if (x->args[3 + i]->op != In) result.push_back(targets[i]);
  } else if (auto fn = x->op == Call ? functions.find(x->name) : nullptr) {
    for (size_t i = 0; i < fn->params.size(); ++i)
      if (fn->writable.has(fn->params[i]->name) || (fn->external && fn->external->at(i).ends_with("write")))
        result.push_back(x->args[i]);
  }
  return result;
}
}

void bindValues(Parser& parser) {
  Binding binding{parser};
  Set<Node> stateParams;
  auto& state = parser.state;
  for (auto& [name, fn] : parser.functions) {
    if (state.empty() || fn.stage != "cpu" || fn.external) continue;
    const bool returns = state.has(fn.result->name);
    binding.outputs = returns ? binding.fields(fn.result, "vgResult") : std::vector<Node>();
    std::vector<Node> params;
    Set<> writable;
    for (Node p : fn.params)
      for (Node x : binding.variables(p)) {
        params.push_back(x);
        if (state.has(p->type->name)) stateParams.add(x);
        if (fn.writable.has(p->name)) writable.add(x->name);
      }
    for (Node x : binding.outputs) writable.add(x->name);
    auto body = binding.block(fn.body);
    fn = {fn.stage, params + binding.outputs, body, returns ? VOID : fn.result, {}, writable, fn.provided, fn.owner};
  }
  for (auto& [name, fn] : parser.functions) {
    Set<> readonly;
    for (Node p : fn.params)
      if ((p->type->resource() || stateParams.has(p)) && !fn.writable.has(p->name)) readonly.add(p->name);
    if (readonly.empty()) continue;
    for (Node s : fn.body)
      for (Node x : walk(s))
        for (Node a : writtenBy(x, parser.functions))
          if (auto key = location(a); !key.empty() && readonly.has(key[0]))
            borrowError(join(name, ": ", key.back(), " is read-only, mark the parameter and argument with &"),
                        x->site ? x->site : s->site);
  }
}
}
