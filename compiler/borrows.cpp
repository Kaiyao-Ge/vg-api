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

// Only common coordinates matter. The root contains every part, and a plane contains all its rows.
std::vector<Node> rowIndices(Node a) {
  std::vector<Node> indices;
  while (is(a, Member, ObjectItem) || isPart(a)) {
    if (a->op == ObjectItem) indices.push_back(a->args[1]);
    a = a->args[0];
  }
  std::ranges::reverse(indices);
  return indices;
}

bool together(Node a, Node b) {
  auto left = rowIndices(a), right = rowIndices(b);
  for (size_t i = 0; i < std::min(left.size(), right.size()); ++i)
    if (!is(left[i], Literal) || !is(right[i], Literal) || integer(left[i]) != integer(right[i])) return false;
  if (a->op == Slice && b->op == Slice) {
    while (a->type->rank < b->type->rank) a = a->args[0];
    while (b->type->rank < a->type->rank) b = b->args[0];
    for (; a->op == Slice && b->op == Slice; a = a->args[0], b = b->args[0]) {
      Node x = a->args[1], y = b->args[1];
      if (x->op != Literal || y->op != Literal || integer(x) != integer(y)) return false;
    }
    return true;
  }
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

  std::vector<Node> fields(Type kind, string_view prefix, string_view path = {}) {
    std::vector<Node> result;
    for (auto& [name, type] : state.at(kind->name)) {
      auto key = join(prefix, "_", name);
      auto source = path.empty() ? string_view{} : text(path, ".", name);
      if (state.has(type->name)) result += fields(type, key, source);
      else result.push_back(source.empty() ? parser.temporary(key, {}, type) : parser.local(key, {}, type, source));
    }
    return result;
  }

  std::vector<Node> variables(Node x) {
    if (!holds(x)) return {x};
    if (!slots.has(x)) {
      auto result = parser.steady.find(x->name);
      auto& parts = slots[x] = fields(x->type, x->name, result ? result->name : x->name);
      if (result) result->targets = parts;
    }
    return slots.at(x);
  }

  std::vector<Node> parts(Node x, std::vector<Node>& before) {
    if (x->op == ObjectItem) {
      Node table = rewrite(x->args[0]), i = rewrite(x->args[1]);
      auto bind = [&](Node n) {
        if (is(n, Var, ObjectField, Literal)) return n;
        Node slot = parser.temporary("vgRow", {}, n->type);
        before.push_back(make(Let, {slot, n}));
        return slot;
      };
      table = bind(table);
      i = bind(i);
      auto result = fields(x->type, "vgRow");
      for (size_t k = 0; k < result.size(); ++k)
        result[k] = make(ObjectField, result[k]->type, {table, i, number(k)}, {}, {}, x->site);
      return result;
    }
    if (x->op == Member && holds(x->args[0])) {
      Node base = x->args[0];
      auto all = parts(base, before);
      const auto offset = parser.layouts.at(base->type->name).offsets.at(x->name);
      return {all.begin() + offset, all.begin() + offset + parser.leaves(x->type)};
    }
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
    if (from->op == Construct) {
      for (Node arg : from->args) {
        auto field = to.first(parser.leaves(arg->type));
        if (holds(arg)) before += initialize(field, arg);
        else before.push_back(make(Let, {field.front(), rewrite(arg)}, {}, {}, from->site));
        to = to.skip(field.size());
      }
      return before;
    }
    auto values = parts(from, before);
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

  // Resolve writable paths only after all argument coordinates have been evaluated.
  Node path(Node x, std::vector<Node>& before) {
    if (!is(x, Member, ObjectItem) && !isPart(x)) return x;
    std::vector<Node> a(x->args.begin(), x->args.end());
    a[0] = path(a[0], before);
    if (x->op == ObjectItem && !is(a[1], Literal, Var)) {
      Node index = parser.temporary("vgIndex", {}, I32);
      before.push_back(make(Let, {index, rewrite(a[1])}));
      a[1] = index;
    }
    return replace(x, {.args = a});
  }

  Node rewrite(Node x, Nodes output = {}) {
    std::vector<Node> before;
    Node value;
    if (x->op == Member && holds(x->args[0])) {
      value = parts(x, before).front();
    } else if (x->op == Call) {
      std::vector<Node> args;
      // A constructor used only as an argument needs no owning intermediate record.
      auto pass = [&](auto& pass, Node a) -> void {
        if (a->op == Construct && holds(a)) {
          for (Node field : a->args) pass(pass, field);
        } else args += parts(a, before);
      };
      const auto* signature = parser.signatures.find(x->name);
      std::vector<Node> active;
      std::vector<Node> checks;
      for (size_t k = 0; k < x->args.size(); ++k) {
        Node a = x->args[k];
        if (signature && k < signature->params.size() && parser.writable.at(x->name).has(signature->params[k]->name)) {
          a = path(a, before);
          const auto at = rowIndices(a);
          if (!at.empty()) {
            for (Node prior : active) {
              if (!overlaps(location(a), location(prior)) || (isPart(a) && isPart(prior))) continue;
              const auto other = rowIndices(prior);
              Node same = literal(BOOL, "true");
              for (size_t i = 0; i < std::min(at.size(), other.size()); ++i)
                same = make(Select, BOOL, {same, make(Equal, BOOL, {at[i], other[i]}), literal(BOOL, "false")});
              checks.push_back(make(Distinct, {same}, "row", {}, x->site));
            }
            active.push_back(a);
          }
        }
        pass(pass, a);
      }
      args += output;
      value = replace(x, {.type = output.empty() ? x->type : VOID, .args = args, .body = checks});
    } else if (!x->args.empty() || !x->body.empty()) {
      std::vector<Node> args;
      for (Node a : x->args) {
        if (args.empty() && is(x, Assign, Store)) a = path(a, before);
        args.push_back(rewrite(a));
      }
      value = replace(x, {.args = args, .body = block(x->body)});
    } else {
      return x;
    }
    return before.empty() ? value : make(Sequence, value->type, {value}, {}, before);
  }

  std::vector<Node> block(Nodes body) {
    std::vector<Node> result;
    auto producer = [&](Node s) -> const Site* {
      if (!is(s, Let, Assign) || parser.steadyCalls.empty()) return nullptr;
      Node target = s->args[0], value = s->args[1];
      if (!is(target, Var, Global)) return nullptr;
      // Ordering may have saved earlier arguments in a sequence surrounding the original call.
      while (is(value, Sequence, Cast)) value = value->args[0];
      if (value->op != Call) return nullptr;
      auto call = parser.steadyCalls.find(value->site);
      return call && call->id == target->name ? value->site : nullptr;
    };
    auto binds = [&](Node a) { return is(a, Let, Assign) && (holds(a->args[0]) || producer(a)); };
    for (Node s : body) {
      if (auto site = producer(s)) {
        Node target = s->args[0], value = s->args[1];
        auto to = variables(target);
        // The result outlives this assignment. Only its evaluation and publication belong inside the block.
        if (s->op == Let)
          for (Node slot : to) result.push_back(make(Let, {slot, make(Slot, slot->type)}, {}, {}, s->site));
        std::vector<Node> statements;
        if (!holds(target)) statements.push_back(rewrite(replace(s, {.op = Assign})));
        else if (s->op == Let && value->op == Call) statements.push_back(rewrite(value, to));
        else statements = assign(to, value);
        result.push_back(make(Block, Nodes(), target->name, statements, site));
      } else if (is(s, Let, Assign) && holds(s->args[0])) {
        auto to = parts(path(s->args[0], result), result);
        auto statements = s->op == Let ? initialize(to, s->args[1]) : assign(to, s->args[1]);
        if (s->op == Assign && to.front()->op == ObjectField)
          result.push_back(make(Block, Nodes(), {}, statements));
        else result += statements;
      } else if (s->op == Return && !outputs.empty()) {
        Node from = s->args[0];
        // These private slots cannot be observed by the source expression.
        if (from->op == Call) result.push_back(rewrite(from, outputs));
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

}

std::vector<Node> writtenBy(Node x, const Table<Function>& functions) {
  if (is(x, Store, Merge, Map, Scan, Reduce, Assign, Clear) || (x->op == Filter && x->type == VOID))
    return {x->args[0]};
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

void bindValues(Parser& parser) {
  Binding binding{parser};
  Set<Node> stateParams;
  auto& state = parser.state;
  for (auto& [name, fn] : parser.functions) {
    if ((state.empty() && parser.steadyCalls.empty()) || fn.external ||
        (fn.stage != "cpu" && std::ranges::none_of(fn.params, [&](Node p) { return binding.holds(p); }))) continue;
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
    fn = {fn.stage, params + binding.outputs, body, returns ? VOID : fn.result, {}, writable, fn.provided, fn.owner,
          fn.output};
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
            borrowError(join(name, ": ", parser.names.get(key[0], key.back()),
                             " is read-only, mark the parameter and argument with &"),
                        x->site ? x->site : s->site);
  }
}
}
