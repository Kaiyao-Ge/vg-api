#pragma once
// Writes the text of an LLVM module: globals, functions, blocks and the few instructions that aot.cpp needs.
#include <bit>
#include <map>
#include <unordered_map>

#include "ir.hpp"

namespace vg::llvm {
using Kind = string_view;  // A type is its text.
constexpr Kind I1 = "i1", WHOLE = "i32", WIDE = "i64", REAL = "float", NONE = "void", POINTER = "i8*";

inline Kind pointer(Kind kind) { return text(kind, "*"); }
inline Kind array(Kind element, size_t count) { return text("[", count, " x ", element, "]"); }
// What a pointer points to, the element of an array or one member of a struct.
inline Kind inner(Kind kind, int member = 0) {
  if (kind.ends_with('*')) return kind.substr(0, kind.size() - 1);
  if (kind[0] == '[') return kind.substr(kind.find(" x ") + 3, kind.size() - kind.find(" x ") - 4);
  size_t start = 1, at = 1;
  for (int depth = 0;; ++at) {
    if (depth == 0 && among(kind[at], ',', '}')) {
      if (!member--) return kind.substr(start, at - start);
      start = at + 2;
    }
    depth += among(kind[at], '[', '{') ? 1 : among(kind[at], ']', '}') ? -1 : 0;
  }
}
inline int count(Kind kind) { return std::atoi(kind.data() + 1); }

struct Val {
  Kind kind = {};
  string_view ref = {};
};
inline std::string show(const Val& value) { return join(value.kind, " ", value.ref); }
inline Val whole(int64_t value, Kind kind = WHOLE) { return {kind, text(value)}; }
inline Val truth(bool value) { return whole(value, I1); }
// The bits of a double, at least 16 characters.
inline Val real(double value) {
  char data[32];
  std::snprintf(data, sizeof data, "0x%llx", (unsigned long long)std::bit_cast<uint64_t>(double(float(value))));
  return {REAL, text(std::string(16 - std::min<size_t>(16, string_view(data).size()), ' '), data)};
}
inline Val null(Kind kind) {
  if (kind.ends_with('*')) return {kind, "null"};
  return {kind, among(kind[0], '[', '{') ? "zeroinitializer" : kind == REAL ? "0.0" : "0"};
}
inline Val bytes(string_view value) {
  std::string result = "c\"";
  for (unsigned char c : value) {
    char data[4];
    std::snprintf(data, sizeof data, c >= ' ' && c <= '~' && c != '"' && c != '\\' ? "%c" : "\\%02x", c);
    result += data;
  }
  return {array("i8", value.size() + 1), text(result, "\\00\"")};
}

struct Region {
  std::string name, text = {};
  bool done = false;  // It has a last instruction.
};

// A variable with its complete text, or a function. Without blocks it is only declared.
struct Symbol {
  string_view name;
  Kind kind;  // A pointer to the variable, or the result of the function.
  std::string text = {}, linkage = {};
  std::vector<Val> args = {};
  std::deque<Region> blocks = {};
  int values = 0;  // Every parameter, result, instruction and block without a name has a number.
  std::map<std::string, int> names = {};
  bool weights = false;  // True if a branch has weights for its two sides.

  Val address() const { return {kind, vg::text("@\"", name, "\"")}; }
  Val value(Kind kind) { return {kind, vg::text("%\".", ++values, "\"")}; }
  Region& block(std::string name = {}) {
    if (name.empty()) return blocks.emplace_back(join(".", ++values));
    auto free = name;
    while (!names.emplace(free, 0).second) free = join(name, ".", ++names[name]);
    return blocks.emplace_back(free);
  }

  std::string show() const {
    if (!text.empty()) return text;
    auto result = join(blocks.empty() ? "declare " : "define ", linkage, linkage.empty() ? "" : " ", kind,
                       " @\"", name, "\"(");
    for (auto separator = ""; auto& arg : args) result += separator + llvm::show(arg), separator = ", ";
    if (blocks.empty()) return result + ")\n";
    result += ") uwtable\n{\n";
    for (auto& block : blocks) result += block.name + ":\n" + block.text;
    return result + "}\n";
  }
};

struct Module {
  std::deque<Symbol> globals = {};
  std::unordered_map<string_view, Symbol*> known = {};

  Symbol& add(Symbol global) {
    auto& result = globals.emplace_back(std::move(global));
    return *(known[result.name] = &result);
  }
  Symbol& function(string_view name, Kind result, const std::vector<Kind>& params, string_view linkage = "") {
    auto& fn = add({.name = keep(name), .kind = result, .linkage = std::string(linkage)});
    for (Kind kind : params) fn.args.push_back(fn.value(kind));
    ++fn.values;
    return fn;
  }
  Val variable(string_view name, string_view kind, Val value) {
    auto line = join("@\"", name, "\" = ", kind, " ", llvm::show(value));
    return add({.name = keep(name), .kind = pointer(value.kind), .text = line}).address();
  }
  std::string show(string_view triple, string_view layout) const {
    auto result = join("; ModuleID = \"\"\ntarget triple = \"", triple, "\"\ntarget datalayout = \"", layout, "\"\n");
    for (auto& global : globals) result += "\n" + global.show();
    const bool weights = std::ranges::any_of(globals, &Symbol::weights);
    return result + (weights ? "\n!0 = !{ !\"branch_weights\", i32 1, i32 99 }" : "");
  }
};

// The address of a part of a global variable.
inline Val part(Val base, std::initializer_list<int> path) {
  Kind kind = inner(base.kind);
  auto result = join("getelementptr (", kind, ", ", show(base));
  for (int i : path) result += join(", i32 ", i);
  for (int i : std::span(path).subspan(1)) kind = inner(kind, i);
  return {pointer(kind), text(result, ")")};
}

// Appends to one block. All operands exist before an instruction takes its number.
struct Builder {
  Symbol* fn = nullptr;
  Region* block = nullptr;

  Val add(Kind kind, const std::string& line) {
    auto result = fn->value(kind);
    block->text += kind == NONE ? join("  ", line, "\n") : join("  ", result.ref, " = ", line, "\n");
    return result;
  }
  void last(const std::string& line) { add(NONE, line), block->done = true; }

  Val op(string_view name, Val a, Val b) { return add(a.kind, join(name, " ", show(a), ", ", b.ref)); }
  Val negative(Val a) { return a.kind == REAL ? add(REAL, join("fneg ", show(a))) : op("sub", whole(0, a.kind), a); }
  Val opposite(Val a) { return op("xor", a, whole(-1, a.kind)); }

  // The order is s for signed and u for unsigned integers, o for ordered and u for unordered floats.
  Val compare(char order, Code relation, Val a, Val b) {
    const bool real = a.kind == REAL, equality = among(relation, Equal, NotEqual);
    string_view name = relation == Equal ? "eq" : relation == NotEqual ? "ne" : relation == Less ? "lt"
                       : relation == LessEqual ? "le" : relation == Greater ? "gt" : "ge";
    auto prefix = real || !equality ? std::string(1, order) : "";
    return add(I1, join(real ? "fcmp " : "icmp ", prefix, name, " ", show(a), ", ", b.ref));
  }
  Val select(Val test, Val a, Val b) { return add(a.kind, join("select  ", show(test), ", ", show(a), ", ", show(b))); }
  Val cast(string_view name, Val a, Kind kind) {
    return a.kind == kind ? a : add(kind, join(name, " ", show(a), " to ", kind));
  }

  Val local(Kind kind) { return add(pointer(kind), join("alloca ", kind)); }
  Val load(Val from) { return add(inner(from.kind), join("load ", inner(from.kind), ", ", show(from))); }
  void store(Val value, Val to) { add(NONE, join("store ", show(value), ", ", show(to))); }
  Val step(Val base, const std::vector<Val>& path) {
    Kind kind = inner(base.kind);
    auto line = join("getelementptr ", kind, ", ", show(base));
    for (auto& i : path) line += ", " + show(i);
    for (size_t i = 1; i < path.size(); ++i) kind = inner(kind, std::stoi(std::string(path[i].ref)));
    return add(pointer(kind), line);
  }
  Val extract(Val from, int i) { return add(inner(from.kind, i), join("extractvalue ", show(from), ", ", i)); }
  Val insert(Val to, Val value, int i) {
    return add(to.kind, join("insertvalue ", show(to), ", ", show(value), ", ", i));
  }
  Val call(Val callee, const std::vector<Val>& args) {
    auto line = join("call ", show(callee), "(");
    for (auto separator = ""; auto& arg : args) line += separator + show(arg), separator = ", ";
    return add(callee.kind, line + ")");
  }

  Val call(const Symbol& callee, const std::vector<Val>& args) { return call(callee.address(), args); }

  static std::string label(const Region& block) { return join("label %\"", block.name, "\""); }
  void branch(const Region& to) { last("br " + label(to)); }
  void branch(Val test, const Region& yes, const Region& no, bool unlikely = false) {
    fn->weights |= unlikely;
    last(join("br ", show(test), ", ", label(yes), ", ", label(no), unlikely ? ", !prof !0" : ""));
  }
  void give(Val value) { last("ret " + show(value)); }

  Region& child(string_view suffix) {
    auto& name = block->name;
    return fn->block(join(name.size() > 50 ? name.substr(0, 25) + ".." : name, suffix));
  }
  void inside(Region& body, Region& end, auto fill) {
    block = &body;
    fill();
    if (!block->done) branch(end);
  }
  void when(Val test, auto yes, bool unlikely = false) {
    auto &body = child(".if"), &end = child(".endif");
    branch(test, body, end, unlikely);
    inside(body, end, yes);
    block = &end;
  }
  void either(Val test, auto yes, auto no) {
    auto &first = child(".if"), &second = child(".else"), &end = child(".endif");
    branch(test, first, second);
    inside(first, end, yes), inside(second, end, no);
    block = &end;
  }
  // The value of one of two arms.
  Val choose(Val test, auto yes, auto no) {
    Val a, b;
    std::string left, right;
    either(test, [&] { a = yes(), left = block->name; }, [&] { b = no(), right = block->name; });
    return add(a.kind, join("phi  ", a.kind, " [", a.ref, ", %\"", left, "\"], [", b.ref, ", %\"", right, "\"]"));
  }
};
}
