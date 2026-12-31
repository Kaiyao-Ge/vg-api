#include "ir.hpp"

#include <charconv>
#include <functional>

#include "utf8.hpp"

namespace vg {
namespace {
constexpr string_view NAMES[] = {
#define OP(name, text) text,
#include "ops.def"
#undef OP
};
constexpr uint32_t DEEPEST = 10000;  // Maximum depth of a node. The passes recurse over operands and need stack space.

template<class T> std::span<const T> stored(std::span<const T> items) {
  auto to = std::pmr::polymorphic_allocator<T>(&now->memory).allocate(items.size());
  std::uninitialized_copy(items.begin(), items.end(), to);
  return {to, items.size()};
}

std::u32string expandTabs(std::u32string_view text) {
  std::u32string result;
  for (char32_t c : text) c == '\t' ? result.append(4 - result.size() % 4, ' ') : result.append(1, c);
  return result;
}

size_t mixed(size_t hash, size_t value) { return hash * 0x9E3779B97F4A7C15 + (value ^ value >> 29); }

Node node(Op op) {
  std::hash<string_view> text;
  op.hash = mixed(mixed(size_t(op.op), std::hash<Type>()(op.type)), text(op.name));
  op.depth = 0;
  for (Nodes list : {op.args, op.body}) {
    op.hash = mixed(op.hash, list.size());
    for (Node n : list) op.hash = mixed(op.hash, n->hash), op.depth = std::max(op.depth, n->depth + 1);
  }
  if (op.depth > DEEPEST) fail("E0101", "This expression is too long, save a part of it in a variable", op.site);
  return {std::construct_at(std::pmr::polymorphic_allocator<Op>(&now->memory).allocate(1), op)};
}
}

Compilation::Compilation() : outer(std::exchange(now, this)) {}
void Compilation::detach() {
  if (now == this) now = outer;
  outer = nullptr;
}
Compilation::~Compilation() { detach(); }

string_view keep(string_view text) {
  auto kept = stored(std::span<const char>(text));
  return {kept.data(), kept.size()};
}

Type type(string_view name, Type element, int rank) {
  for (Type t : now->types)
    if (t->name == name && t->element == element && t->rank == rank) return t;
  std::pmr::polymorphic_allocator<TypeData> memory(&now->memory);
  return now->types.emplace_back(std::construct_at(memory.allocate(1), keep(name), element, rank));
}
Type arrayOf(Type element, int rank) { return type("Array", element, rank); }
const Site* place(Site site) { return &now->sites.emplace_back(std::move(site)); }

std::string show(Type type) {
  if (!type->element || type->name == "Depth") return std::string(type->name);
  return join(type->objects() ? "Array" : type->name, "<", type->element, type->rank > 1 && !type->image() ? join(",", type->rank) : "", ">");
}

std::string Site::label() const {
  return join(file, ":", line, ":", column, function.empty() ? "" : join(" in ", function, "()"));
}

std::string Site::show(string_view reason) const {
  // Keep diagnostics short even for generated one-line programs.
  auto raw = decode(text), code = expandTabs(raw);
  size_t at = expandTabs(raw.substr(0, column - 1)).size(), start = at > 64 ? at - 64 : 0;
  auto result = join(label(), reason, "\n    ", encode(code.substr(std::min(start, code.size()), 128)), "\n    ",
                     std::string(at - start, ' '), "^", inside.empty() ? "" : join("\n  inside ", inside));
  for (size_t i = expanded.size(); i--;) result += join("\n  expanded from ", expanded[i]);
  return result;
}

std::string diagnostic(string_view code, string_view message, const Site* site) {
  auto result = join("VG ", code, "  ", site ? site->show(join("  ", message)) : show(message));
  std::ranges::replace(result, '\0', ' ');  // A NUL would end the message early.
  return result;
}
Error::Error(string_view id, string_view reason, const Site* site)
    : std::runtime_error(diagnostic(id, reason, site)), code(id), message(reason) {
  if (!site) return;
  path = site->path;
  function = site->function;
  lineText = site->text;
  inside = site->inside;
  for (auto label : site->expanded) expanded.emplace_back(label);
  line = site->line, column = site->column, endColumn = column + site->width;
}

void fail(string_view code, string_view message, const Site* site) { throw Error(code, message, site); }

string_view name(Code op) { return NAMES[size_t(op)]; }
std::optional<Code> code(string_view name) {
  auto found = std::ranges::find(NAMES, name);
  if (found == std::end(NAMES)) return {};
  return Code(found - NAMES);
}

Node make(Code op, Type type, Nodes args, string_view name, Nodes body, const Site* site) {
  return node({op, type, stored(args), keep(name), stored(body), site, 0, 0});
}
Node literal(Type type, string_view name) { return make(Literal, type, {}, name); }
std::vector<string_view> split(string_view text, char separator) {
  std::vector<string_view> result;
  for (size_t end; !text.empty(); text.remove_prefix(std::min(end, text.size() - 1) + 1))
    end = text.find(separator), result.push_back(text.substr(0, end));
  return result;
}

Node number(int64_t value) { return literal(I32, show(value)); }

int64_t integer(Node literal) {
  int64_t value = 0;
  std::from_chars(literal->name.data(), literal->name.data() + literal->name.size(), value);
  return value;
}
Node var(Type type, string_view name) { return make(Var, type, {}, name); }

Node replace(Node old, const Change& change) {
  Op op = *old.at;
  if (change.op) op.op = *change.op;
  if (change.type) op.type = *change.type;
  if (change.args) op.args = stored(*change.args);
  if (change.name) op.name = keep(*change.name);
  if (change.body) op.body = stored(*change.body);
  if (change.site) op.site = *change.site;
  return node(op);
}

bool same(Node a, Node b) {
  if (a.at == b.at) return true;
  return a && b && a->hash == b->hash && a->op == b->op && a->type == b->type && a->name == b->name &&
         same(a->args, b->args) && same(a->body, b->body);
}
bool same(Nodes a, Nodes b) {
  return std::ranges::equal(a, b, [](Node x, Node y) { return same(x, y); });
}

std::vector<Node> walk(Nodes roots) {
  std::vector<Node> result, stack(roots.rbegin(), roots.rend());
  while (!stack.empty()) {
    Node n = result.emplace_back(stack.back());
    stack.pop_back();
    for (Nodes list : {n->body, n->args}) stack.insert(stack.end(), list.rbegin(), list.rend());
  }
  return result;
}

bool has(Nodes list, Node node) {
  return std::ranges::any_of(list, [&](Node n) { return same(n, node); });
}
bool occurs(Node node, Nodes roots) { return has(walk(roots), node); }

std::vector<Node> operator+(Nodes a, Nodes b) {
  std::vector<Node> result(a.begin(), a.end());
  result.insert(result.end(), b.begin(), b.end());
  return result;
}

std::string dump(Node node, string_view indent, const Table<Function>& functions) {
  auto type = show(node->type);
  if (is(node, Var, Literal, Global, MeshRef, BuiltinVar)) {
    auto quote = node->op == Literal && node->type == STRING ? "'" : "";
    return join(quote, node->name, quote, ":", type);
  }
  auto result = join(indent, name(node->op), node->name.empty() ? "" : join(" ", node->name), "(");
  for (auto separator = ""; Node arg : node->args) result += separator + dump(arg), separator = ", ";
  result += ")";
  if (node->type != VOID) result += " -> " + type;
  if (is(node, Parallel, Reduce, Scan, Vertices, Coverage, Call)) {
    auto access = inspect(node, functions);
    if (access.ordered) result += " [ordered]";
    auto separator = " [";
    for (auto& [name, mode] : access.uses) result += join(separator, mode, " ", name), separator = ", ";
    if (!access.uses.empty()) result += "]";
  }
  for (Node statement : node->body) result += "\n" + dump(statement, join(indent, "  "), functions);
  return result;
}
std::string dump(Node node) { return dump(node, "", {}); }

string_view resourceName(Node value) {
  if (value->op == Share || isPart(value)) return resourceName(value->args[0]);
  return value->type->name == "Mesh" ? text(value->name, ".vertices") : value->name;
}

std::vector<string_view> location(Node value) {
  if (is(value, Var, MeshRef)) return {value->name};
  if (isPart(value) || is(value, ObjectItem, ObjectField)) return location(value->args[0]);
  if (value->op != Member) return {};
  auto base = location(value->args[0]);
  if (!base.empty()) base.push_back(value->name);
  return base;
}

Table<string_view> arguments(Nodes params, Nodes args, const Table<string_view>& scope) {
  Table<string_view> result;
  for (size_t i = 0; i < params.size(); ++i)
    if (params[i]->type->resource()) {
      auto name = resourceName(args[i]);
      result[resourceName(params[i])] = scope.get(name, name);
    }
  return result;
}

std::vector<Node> operands(Node node) {
  if (!is(node, Length, Axis, Capacity)) return {node->args.begin(), node->args.end()};
  std::vector<Node> result = node->args.skip(1) + Nodes();
  Node array = node->args[0];
  for (; array->op == Member || isPart(array); array = array->args[0]) result = array->args.skip(1) + result;
  return array->args.empty() && array->op != Call ? result : Nodes{array} + result;
}

Table<Function> helpers(const Program& program, Nodes roots) {
  Table<Function> result;
  auto visit = [&](auto& visit, Nodes nodes) -> void {
    for (Node n : walk(nodes))
      if (n->op == Call && !result.has(n->name)) {
        auto& fn = program.functions.at(n->name);
        visit(visit, fn.body);
        result[n->name] = fn;
      }
  };
  visit(visit, roots);
  return result;
}

Arms branches(Node node) {
  if (!node->body.empty() && node->body.back()->op == Else) return {node->body.drop(1), node->body.back()->body};
  return {node->body, {}};
}

std::vector<Node> endings(Nodes body) {
  if (body.empty()) return {Node{}};
  if (body.back()->op != If) return {body.back()};
  auto [yes, no] = branches(body.back());
  return endings(yes) + endings(no);
}

std::vector<Node> stepFirst(Nodes body, Node step) {
  std::vector<Node> result;
  for (Node s : body)
    result.push_back(s->op == Continue ? make(Block, {}, {}, {step, s})
                     : is(s, For, While) ? s : replace(s, {.body = stepFirst(s->body, step)}));
  return result;
}

Node assignedVariable(Node node) {
  Node target = node->args[0];
  while (target->op == Member || isPart(target)) target = target->args[0];
  return target;
}

bool updates(Node loop) {
  return std::ranges::any_of(walk(loop), [&](Node n) {
    return n->op == Assign && same(assignedVariable(n), loop->args[0]);
  });
}

void merge(Table<string_view>& uses, string_view name, string_view mode) {
  if (mode == "size") return uses.add(name, mode);
  auto known = uses.find(name);
  uses[name] = !known || *known == "size" || *known == mode ? mode : "read_write";
}

Access inspect(Node root, const Table<Function>& functions) {
  Access access;
  std::vector<std::pair<string_view, Table<string_view>>> visited;
  auto visit = [&](auto& visit, Node node, const Table<string_view>& bindings) -> void {
    auto bound = [&](string_view name) { return bindings.get(name, name); };
    auto mark = [&](string_view name, string_view mode) { merge(access.uses, bound(name), mode); };
    auto direct = [&](string_view name, string_view mode) { merge(access.uses, name, mode); };
    auto measured = [&](string_view name) { access.lengths.add(bound(name), {}); };
    std::vector<Node> args(node->args.begin(), node->args.end());
    const bool array = !args.empty() && args[0]->type->array();
    Code op = node->op;
    if (is(node, Load, Sample) && args[0]->type->image())
      access.pixels.add(bound(resourceName(args[0])), node->site);
    if (op == Load && args[0]->type == DEPTH) op = Sample;  // A depth image is always bound whole.
    if (among(op, Instance, Load, Store, Length)) measured(resourceName(args[0]));
    if (op == Axis) args = operands(node);  // A kernel receives an axis as an integer and does not access the array.
    if (among(op, Clear, Present)) {
      mark(resourceName(args[0]), op == Clear ? "write" : "read");
    } else if (op == Filter && node->type != VOID) {
      mark(args[0]->name, "read");
    } else if (among(op, Map, Filter, Reduce, Scan) && node->body.empty()) {
      mark(args[0]->name, "write");
      std::vector<Node> rest;
      for (Node source : Nodes(args).skip(1).drop(1))
        if (source->op == Filter) rest.push_back(source);
        else mark(source->name, "read"), measured(source->name);
      rest.push_back(args.back());
      args = rest;
    } else if (among(op, Instance, Word, Reshape)) {
      mark(resourceName(args[0]), "read");
    } else if (op == Build) {
      for (Node source : args) mark(resourceName(source), "read"), measured(resourceName(source));
    } else if (op == Length) {
      mark(resourceName(args[0]), "size");
    } else if (op == CheckedCount || (op == Valid && array)) {
      direct(args[0]->name, "read_write");
    } else if (among(op, Reserve, Owned, Merge) || (op == Claim && args.size() == 3)) {
      direct(args[0]->name, "read_write");
    } else if (op == Publish) {
      for (Node to : Nodes(args).drop(1)) direct(to->name, "write");
    } else if (among(op, DeviceLength, Intact)) {
      direct(args[0]->name, "read");
    } else if (op == Indirect) {
      direct(args[0]->name, "read");
      if (!same(args[0], args[1])) direct(args[1]->name, "write");
    } else if (among(op, Load, Store)) {
      mark(args[0]->name, op == Load ? "read" : node->name.empty() ? "write" : "read_write");
    } else if (op == Global) {
      direct(node->name, "read");
    } else if (op == Assign) {
      Node to = assignedVariable(node);
      if (to->op == Global || to->type->array()) mark(to->name, isPart(args[0]) ? "read_write" : "write");
      if (!isPart(args[0])) args.erase(args.begin());
    } else if (among(op, Vertices, Coverage)) {
      mark(resourceName(args[1]), op == Vertices && updates(node) ? "read_write" : "read");
      auto targets = attachments(node);
      for (size_t i = 0; i < targets.size(); ++i) mark(targets[i]->name, args[3 + i]->op == In ? "read" : "read_write");
    } else if (op == Sample) {
      auto image = bound(resourceName(args[0]));
      access.samples.add(image, node->site);
      if (node->name == "cube") access.cubes.add(image, node->site);
      direct(image, "read");
    } else if (op == Call && functions.has(node->name)) {
      for (Node arg : args) visit(visit, arg, bindings);
      auto& fn = functions.at(node->name);
      auto actual = arguments(fn.params, args, bindings);
      if (fn.external) {
        access.ordered = true;
        for (size_t i = 0; i < fn.params.size(); ++i)
          if (auto mode = (*fn.external)[i]; !mode.empty()) {
            auto name = actual.at(fn.params[i]->name);
            direct(name, mode);
            access.lengths.add(name, {});
          }
        return;
      }
      std::pair key{node->name, actual};
      auto known = [&](auto& other) { return other.first == key.first && other.second.rows == key.second.rows; };
      if (std::ranges::any_of(visited, known)) return;
      visited.push_back(key);
      for (Node statement : fn.body) visit(visit, statement, actual);
      return;
    }
    for (Node child : args) visit(visit, child, bindings);
    for (Node child : node->body) visit(visit, child, bindings);
  };
  visit(visit, root, {});
  return access;
}

std::vector<Node> attachments(Node loop) {
  std::vector<Node> result;
  if (loop->op == Coverage)
    for (Node t : loop->args.skip(3)) result.push_back(is(t, In, Smooth) ? t->args[0] : t);
  return result;
}

std::vector<Node> colors(Node loop) {
  auto result = attachments(loop);
  std::erase_if(result, [](Node t) { return t->type == DEPTH; });
  return result;
}

string_view Batch::origin(string_view name) const {
  auto found = versions.find(name);
  return found ? found->first : name;
}

std::vector<std::string> Batch::storagePlan() const {
  std::vector<std::string> result;
  for (auto& [to, from] : versions) {
    auto& [source, preserve] = from;
    auto action = !preserve ? join("dynamic overwrite if the range covers ", source, ", otherwise preserve by copy")
                  : *preserve ? "preserve by copy (full coverage not proven)" : "overwrite (full coverage)";
    result.push_back(join("version ", source, " -> ", to, " ", action, ", separate buffer for cross-lane reads"));
  }
  for (auto& [helper, name] : owners) {
    auto keys = sparseKeys.find(helper);
    auto why = keys ? join("at most 2 slots per ", *keys, " element") : "computed index may need lane ownership";
    result.push_back(join("check writers ", name, " with ", helper, " (", why, ")"));
  }
  for (auto& access : accesses)
    for (auto& [pair, _] : access.conflicts)
      result.push_back(join("check writers ", pair.first, " / ", pair.second, " (possible conflict at dispatch)"));
  if (turn) result.push_back(join("read ", turn->array->name, " from a copy with rows and columns exchanged in kernel=",
                                  turn->variant, " if the runtime expects a gain"));
  for (auto& [name, reason] : refused) result.push_back(join("read ", name, " across its rows (", reason, ")"));
  return result;
}

std::string Batch::row() const {
  auto result = join("batch ", loops.size(), " ", output.empty() ? "-" : output);
  for (auto& [name, mode] : resources) result += join(mode == "read" ? " r:" : " rw:", name);
  return result;
}

Set<Node> scalarOutputs(const Program& program) {
  Set<Node> result;
  for (auto& [_, fn] : program.functions)
    for (Node s : fn.body)
      if (s->op == Reduce || (s->op == Parallel && s->name == "scalar"))
        for (Node write : walk(s->body.back()))  // Bounds checking may have wrapped the final store in a guard.
          if (is(write, Store, Assign)) result.add(write->args[0]);
  return result;
}

string_view fresh(Names& reserved, string_view name) {
  std::string result(name);
  for (int suffix = 1; reserved.contains(result); ++suffix) result = join(name, "_", suffix);
  return *reserved.insert(keep(result)).first;
}

Node Program::temporary(string_view name, std::optional<Size> capacity, Type kind) {
  name = fresh(reserved, keep(name));
  if (capacity) arrays[name] = {kind, *capacity};
  return var(kind, name);
}

static bool owns(const Program& program, string_view function, string_view array) {
  return std::ranges::any_of(program.functions.at(function).params, [&](Node p) { return p->name == array; });
}

Size Program::room(string_view function, Node array) const {
  Owner owner{std::nullopt, array->name};
  if (std::ranges::any_of(functions.at(function).params, [&](Node p) { return same(p, array); }))
    owner.first = function;
  auto sizes = capacities.find(owner);
  if (!sizes) return arrays.at(array->name).second;
  if (sizes->size() == 1 && sizes->begin()->value_or(0)) return {*sizes->begin()};
  return {.node = make(Capacity, I32, {array})};
}

std::vector<Node> Program::steps(string_view function) const {
  return entering.get(function) + functions.at(function).body;
}

Set<> Program::live(string_view function) const {
  Set<> result;
  for (auto& [owner, array] : lengths)
    if (owner == function || (!owner && !owns(*this, function, array))) result.add(array);
  return result;
}

Set<> Program::changing(string_view function) const {
  auto result = live(function);
  for (auto& [key, _] : capacities)
    if (!key.first && !owns(*this, function, key.second)) result.add(key.second);
  for (auto& [name, array] : arrays)
    if (array.second.node) result.add(name);
  return result;
}

Table<Array> Program::fixed(string_view function) const {
  Table<Array> result;
  auto other = changing(function);
  for (auto& [name, array] : arrays)
    if (!other.has(name) && !owns(*this, function, name)) result[name] = array;
  return result;
}

Table<Node, Node> Program::packets(string_view function) const {
  Table<Node, Node> result;
  if (auto before = entering.find(function))
    for (Node s : *before)
      if (s->op == Let && is(s->args[1], Grow, Packet)) result[s->args[1]->args[0]] = s->args[0];
  return result;
}
}
