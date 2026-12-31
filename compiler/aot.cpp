#include "aot.hpp"

#include <array>
#include <functional>

#include "../runtime/program.hpp"
#include "llvm.hpp"
#include "access.hpp"
#include "collectives.hpp"
#include "host.hpp"
#include "instructions.hpp"
#include "llvmtext.hpp"
#include "native.hpp"
#include "schedule.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
using namespace llvm;
namespace {
constexpr string_view services[]{
#define VG(name) #name,
#define VG_NATIVE_ONLY(name) VG(name)
#include "../runtime/symbols.def"
};
const Val zero = {WHOLE, "0"}, one = {WHOLE, "1"}, nothing = {POINTER, "null"};
using Vals = std::vector<Val>;

// Values of the enumerations in frames.hpp.
constexpr string_view SURFACE[]{"Color", "Depth", "Half", "Float", "Unorm8", "Srgb8", "Depth32"},
    ACCESS[]{"size", "read", "write", "read_write"}, ROLE[]{"Data", "Control", "Diagnostic"},
    USE[]{"Host", "Gpu", "Shared", "Overwrite"};
Val code(const auto& names, string_view name) {
  auto it = std::ranges::find(names, name);
  if (it == std::ranges::end(names)) throw std::logic_error(join("Unknown ABI name ", name));
  return whole(it - std::ranges::begin(names));
}

bool reads(string_view mode) { return among(mode, "read", "read_write"); }

// The prefix keeps the compiler's own variables apart from the names of a program.
string_view slotName(Node node) { return node->op == BuiltinVar ? text("@", node->name) : node->name; }

// A subscript or an extent in the C ABI: its rank, then always three axes.
Vals packed(const Vals& axes) {
  Vals result{whole(axes.size())};
  result.insert(result.end(), axes.begin(), axes.end());
  result.resize(4, zero);
  return result;
}
Vals operator+(Vals a, const Vals& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// Vectors and matrices are arrays of floats. LLVM finds the SIMD instructions.
bool isVector(Kind kind) { return among(kind, "[2 x float]", "[3 x float]", "[4 x float]", "[4 x [4 x float]]"); }

// The names of the scalars that a kernel reads from outside.
std::vector<string_view> captures(const Program& program, const Function& fn, Node loop) {
  Set<> inside, scalars;
  for (auto& [_, helper] : helpers(program, loop->body))
    for (Node n : walk(helper.body))
      if (n->op == Global) inside.add(n->name);
  for (Node n : walk(loop->body))
    if (is(n, Var, Global)) inside.add(n->name);
  for (auto& [name, _] : program.values) scalars.add(name);
  for (Node p : fn.params)
    if (!p->type->array()) scalars.add(p->name);
  for (auto& [name, _] : program.axes) scalars.add(name);
  std::vector<string_view> result;
  for (auto name : scalars)
    if (inside.has(name)) result.push_back(name);
  return result;
}

struct Generator {
  const Program& p;
  const Launches& launches;
  llvm::Module& module;
  std::map<std::pair<bool, std::string>, Val>& strings;
  const Interface& api;
  Table<Kind> fields = {};
  Table<Kind, Type> types = {};

  // The current function.
  bool kernel = false, stable = false;  // Stable: no array length can change while the kernel runs.
  bool scheduled = false;
  Table<Val> slots = {}, lengths = {};
  Table<std::array<Val, 3>> slices = {};  // The elements, live length and capacity of each array of a kernel.
  Val ctx = {}, state = {}, data = {}, runtime = {}, imports = {}, mark = {}, lane = {};
  Table<Val> globals = {}, bound = {};
  Builder entry = {}, b = {};
  const Region *breaks = nullptr, *continues = nullptr;
  Vals marks = {};
  std::pair<Val, Region*> returning = {};

  void prepareTypes() {
    types.rows = {{I32, WHOLE}, {F32, REAL}, {BOOL, I1}, {VOID, NONE}, {STRING, POINTER}, {I64, WIDE}};
    for (Type kind : {VEC2, VEC3, VEC4}) types[kind] = array(REAL, width(kind));
    types[IVEC2] = types.at(VEC2);  // An ivec2 is only ever converted to a float vector, so it is stored as floats.
    types[MAT4] = array(types.at(VEC4), 4);
    for (auto& [name, fields] : p.records) {
      // Explicit padding after every field gives memory the shared layout.
      auto& layout = launches.types.at(vg::type(name));
      std::string members;
      for (size_t i = 0; i < fields.size(); ++i) {
        const Type kind = fields.rows[i].second;
        const int end = i + 1 < fields.size() ? layout.offsets[i + 1] : layout.size;
        const int gap = end - layout.offsets[i] - launches.types.at(kind).size;
        members += join(i ? ", " : "", types.at(kind), ", ", array("i8", gap));
      }
      types[vg::type(name)] = text("{", members, "}");
    }
  }

  Kind type(Type kind) {
    if (kind->name == "@index") return array(WHOLE, 3);
    return kind->resource() ? POINTER : types.at(kind);
  }

  // The position of a member. Vectors take their first letter.
  int field(Type kind, string_view name) {
    if (kind == MAT4) return name[0] - '0';
    return width(kind) ? components(name.substr(0, 1))[0] : 2 * int(p.records.at(kind->name).index(name));
  }

  Val string(string_view value) {
    auto& known = strings[{false, std::string(value)}];
    if (known.ref.empty())
      known = part(module.variable(join("str.", strings.size() - 1), "internal constant", bytes(value)), {0, 0});
    return known;
  }

  // A literal like the texts of runtime/aot.cpp, with its length in front of the characters.
  Val literalText(string_view value) {
    auto& known = strings[{true, std::string(value)}];
    if (known.ref.empty()) {
      const Val size = whole(value.size()), chars = bytes(value);
      const Val parts{text("{i32, ", chars.kind, "}"), text("{", show(size), ", ", show(chars), "}")};
      known = part(module.variable(join("text.", strings.size() - 1), "internal constant", parts), {0, 1, 0});
    }
    return known;
  }

  Val origin(Node node) { return node->site ? string(node->site->show()) : nothing; }

  void start(Symbol& fn, bool inKernel = false) {
    kernel = inKernel, slots = {}, slices = {}, globals = {}, bound = {}, ctx = fn.args[0];
    entry = {&fn, &fn.block("entry")}, b = {&fn, &fn.block("body")};
    // Matches Program::Context. Load once per function, never per element.
    const Val context = entry.cast("bitcast", ctx, "i8**");
    state = entry.load(context);
    data = entry.load(entry.step(context, {one}));
    runtime = entry.cast("bitcast", entry.load(entry.step(context, {whole(2)})), "i8**");
    imports = entry.cast("bitcast", entry.load(entry.step(context, {whole(3)})), "i8**");
  }
  void finish() {
    if (!b.block->done) b.last("ret void");
    entry.branch(b.fn->blocks[1]);
  }

  Val call(string_view name, Kind kind, const Vals& args) {
    if (name.starts_with("vg_")) {
      if (auto callee = bound.find(name)) return b.call(*callee, args);
      const bool external = name.starts_with("vg_ext_") || name.starts_with("vg_lib_");
      const Val table = external ? imports : runtime;
      const Val index = external ? code(api.imports, name) : code(services, name);
      const Val slot = entry.step(table, {index});
      const Val callee{kind, text("%\"", name, "\"")};
      entry.block->text += join("  ", callee.ref, " = load i8*, ", show(slot), "\n");
      bound[keep(name)] = callee;
      return b.call(callee, args);
    }
    auto known = module.known.find(name);
    if (known != module.known.end()) return b.call(*known->second, args);
    std::vector<Kind> kinds;
    for (auto& a : args) kinds.push_back(a.kind);
    return b.call(module.function(name, kind, kinds), args);
  }
  Val rt(string_view name, Kind kind, const Vals& args = {}) { return call(join("vg_", name), kind, Vals{state} + args); }

  Val local(string_view name, Val value, Type kind = nullptr) {
    if (kind == STRING) value = rt("text", POINTER, {value});
    const Val to = slots[name] = entry.local(value.kind);
    b.store(value, to);
    return to;
  }
  Val global(string_view name) {
    if (auto ptr = globals.find(name)) return *ptr;
    const auto field = fields.index(name);
    const Val ptr{pointer(fields.rows[field].second), text("%\"g.", name, "\"")};
    entry.block->text += join("  ", ptr.ref, " = getelementptr %Globals, ", show(data), ", i32 0, i32 ", field, "\n");
    return globals[name] = ptr;
  }
  Val slot(string_view name) {
    if (auto ptr = slots.find(name)) return *ptr;
    return global(name);
  }
  Val get(string_view name) { return b.load(slot(name)); }

  Val objectField(Node node) {
    const auto kind = node->type;
    const int bytes = kind->objects() ? -1 : kind->resource() ? 0 : int(launches.types.at(kind).size);
    const Val at = rtAt("object_field", POINTER, exprs(node->args) +
                         Vals{whole(bytes), whole(node->name == "write")}, node);
    return kind->resource() ? at : b.cast("bitcast", at, pointer(type(kind)));
  }

  Val address(Node node) {
    if (node->op == ObjectField) return objectField(node);
    if (node->op != Member) return slot(slotName(node));
    Node object = node->args[0];
    return b.step(address(object), {zero, whole(field(object->type, node->name))});
  }

  Vals exprs(Nodes nodes) {
    Vals result;
    for (Node n : nodes) result.push_back(expr(n));
    return result;
  }

  Vals index(Node node) {
    if (node->op == Range) return packed(exprs(node->args));
    const Val value = expr(node);
    if (node->type->name != "@index") return packed({value});
    Vals axes;
    for (int k = 0; k < node->type->rank; ++k) axes.push_back(b.extract(value, k));
    return packed(axes);
  }

  Val length(Node array) {
    if (array->type->objects()) return call("vg_objects_length", WHOLE, {expr(array)});
    if (!kernel) return rt("length", WHOLE, {expr(array)});
    if (auto known = lengths.find(array->name)) return *known;
    auto& [_, live, capacity] = slices.at(array->name);
    auto& at = stable ? entry : b;
    const Val size = at.choose(at.compare('u', Equal, live, nothing), [&] { return capacity; },
                               [&] { return at.load(at.cast("bitcast", live, "i32*")); });
    if (stable) lengths[array->name] = size;
    return size;
  }

  // The proof covers each intermediate subscript and the row-major
  // prefixes. Keeping their arithmetic wide lets LLVM see adjacent loads
  // without a no-wrap promise on ordinary VG integers.
  Val wideIndex(Node at) {
    if (!is(at, Add, Sub, Mul)) return b.cast("sext", expr(at), WIDE);
    const Val left = wideIndex(at->args[0]), right = wideIndex(at->args[1]);
    return b.op(at->op == Add ? "add" : at->op == Sub ? "sub" : "mul", left, right);
  }

  void invalidate(Node array) {
    if (slots.has(array->name)) return;  // A local may hide a global array.
    for (auto& [_, r] : p.reuse)
      if (r.inputs.has(array->name) || r.outputs.has(array->name)) b.store(zero, global(r.state->name));
  }

  Val access(Node node) {
    Node a = node->args[0], value = node->args.size() > 2 ? node->args[2] : Node();
    Type kind = a->type->element;
    if (kernel) {
      Vals path{scheduled ? wideIndex(node->args[1]) : expr(node->args[1])};
      if (!node->name.empty()) path.push_back(whole(field(kind, node->name)));
      const Val to = b.step(b.cast("bitcast", slices.at(a->name)[0], pointer(type(kind))), path);
      if (!value) return b.load(to);
      b.store(expr(value), to);
      return {};
    }
    const Vals at = index(node->args[1]);
    int offset = 0;
    for (auto name : split(node->name, '.')) {
      const int k = field(kind, name);
      if (width(kind)) offset += 4 * k, kind = F32;
      else if (kind == MAT4) offset += 16 * k, kind = VEC4;
      else offset += launches.types.at(kind).offsets[k / 2], kind = p.records.at(kind->name).at(name);
    }
    const Val cell = entry.local(type(kind));
    if (value) b.store(expr(value), cell);
    const Val array = expr(a), raw = b.cast("bitcast", cell, POINTER), site = origin(node);
    const Val size = whole(launches.types.at(kind).size);
    rt("access", NONE, Vals{array} + at + Vals{whole(offset), size, raw, whole(bool(value)), site});
    if (value) invalidate(a);  // Evaluating the right-hand side could have refreshed the result.
    return value ? Val() : b.load(cell);
  }

  Val valid(Node node) {
    if (is(node, Reserve, Owned)) {
      const Val at = expr(node->args[1]), base = b.cast("bitcast", slices.at(node->args[0]->name)[0], "i32*"),
                slot = b.step(base, {at}), me = b.op("add", lane, one), old = b.load(slot);
      if (node->op == Owned) return b.compare('s', Equal, old, me);
      b.when(b.compare('s', Equal, old, zero), [&] { b.store(me, slot); });
      return old;
    }
    Vals at, size;
    Val good = truth(true);
    if (node->op == Valid) {
      at = index(node->args[0]), size = index(node->args[1]);
      for (int k = 1; k <= node->args[0]->type->rank && k < 4; ++k)
        good = b.op("and", good, b.compare('u', Less, at[k], size[k]));
    } else {
      const Val old = expr(node->args[0]);
      at = index(node->args[1]);
      const Val me = b.op("add", lane, one), free = b.compare('s', Equal, old, zero);
      good = b.op("or", free, b.compare('s', Equal, old, me));
      size = {b.op("sub", old, one)};
    }
    b.when(b.opposite(good), [&] {
      rt(node->op == Valid ? "bounds" : "collision", NONE, at + size + Vals{whole(integer(node)), lane});
    }, true);
    return good;
  }

  Val cast(Val value, Kind kind) {
    if (value.kind == kind) return value;
    if (value.kind == I1) return b.cast(kind == REAL ? "uitofp" : "zext", value, kind);
    return b.cast(kind == REAL ? "sitofp" : "fptosi", value, kind);
  }

  Val expr(Node node) {
    const auto op = node->op;
    const auto name = node->name;
    const Nodes a = node->args;
    const Kind kind = type(node->type);
    auto number = [&] { return whole(int64_t(parsed(name))); };
    switch (op) {
      case Objects: return rtAt("objects", POINTER, {expr(a[0]), number()}, node);
      case ObjectField: return node->type->resource() ? objectField(node) : b.load(objectField(node));
      case Slot:
        if (node->type->objects()) return rt("objects", POINTER, {zero, zero, nothing});
        return node->type->array() ? rt("slot", POINTER) : null(kind);
      case Literal:
        if (kind == POINTER) return literalText(name);
        if (kind == REAL) return real(parsed(name));
        return kind == I1 ? truth(name == "true") : whole(integer(node), kind);
      case Var: case Global: case BuiltinVar: case Partials: case MeshRef: {
        const Val value = get(slotName(node));
        return node->type == STRING ? call("vg_chars", POINTER, {value}) : value;
      }
      case Member: return memberOf(node);
      case Allocate: {
        if (node->type->image()) return image(node);
        const int rank = node->type->rank;
        const Vals shape = exprs(a.first(rank));
        auto use = int(a.size()) > rank ? a[rank]->name.substr(a[rank]->name.find("::") + 2) : "Host";
        return allocate(node->type, shape, a[0]->op == Capacity ? nothing : origin(node), "Data", use);
      }
      case Counted: {
        const Val slot = rt("slot", POINTER);
        return rt("prefix", POINTER, {slot, expr(a[0])});
      }
      case Clear: return rt("clear", NONE, {expr(a[0]), color(a[1])});
      case Slice: return rtAt("slice", POINTER, exprs(a), node);
      case Layer: case Level: return rtAt(join("image_", vg::name(op)), POINTER, exprs(a), node);
      case Levels: return call("vg_image_levels", WHOLE, exprs(a.first(1)));
      case Apart: return rt("apart", NONE, exprs(a));
      case Distinct:
        if (name == "row") return rtAt("object_check", NONE, {cast(expr(a[0]), WHOLE)}, node);
        return rtAt("distinct", NONE, exprs(a), node);
      case Mipmaps: return rt("mipmaps", POINTER, {expr(a[0])});
      case Present: return rtAt("present", NONE, {expr(a[0])}, node);
      case Snapshot: {
        const Vals at = a.size() > 1 ? index(a[1]) : packed({});
        return rtAt("snapshot", POINTER, Vals{expr(a[0])} + at, node);
      }
      case Packet: return rt("domain", POINTER, {expr(a[0])});
      case Grow: return rt("grow", POINTER, {expr(a[0])});
      case Fits:
        if (node->name == "mixed") return rtAt("fit_output", NONE, {expr(a[0]), expr(a[1]->args[0])}, node);
        return rtAt("range", NONE, exprs(a) + Vals{whole(0)}, node);
      case Pack: return rt("pack", POINTER, {b.cast("bitcast", expr(a[0]), WHOLE)});
      case Word: return b.cast("bitcast", rt("word", WHOLE, {expr(a[0])}), kind);
      case Index: {
        Val value = null(kind);
        for (int k = 0; k < int(a.size()); ++k) value = b.insert(value, expr(a[k]), k);
        return value;
      }
      case Axis: return call("vg_axis", WHOLE, {expr(a[0]), number()});
      case Length: return length(a[0]);
      case Capacity: return call("vg_capacity", WHOLE, {expr(a[0])});
      case Load: case Store: return access(node);
      case Share: return rt(node->type->objects() ? "objects_copy" : "share", POINTER, {expr(a[0])});
      case Unshare: return call("vg_unshare", NONE, {expr(a[0])});
      case Reshape: {
        const Vals all = exprs(a);
        return rtAt("reshape", POINTER, Vals{all[0]} + packed({all.begin() + 1, all.end()}), node);
      }
      case Build: {
        Vals all = exprs(a);
        all.resize(2, nothing);
        return rtAt("mesh", POINTER, all, node);
      }
      case Valid: case Claim: case Reserve: case Owned: return valid(node);
      case Sequence:
        for (Node s : node->body) statement(s);
        return expr(a[0]);
      case Select: {
        const Val test = expr(a[0]);
        return b.choose(test, [&] { return expr(a[1]); }, [&] { return expr(a[2]); });
      }
      case Call: return invoke(node);
      default: break;
    }
    if (node->type == I64 || std::ranges::any_of(a, [](Node x) { return x->type == I64; })) return wide(node);
    if (!p.records.has(node->type->name) &&
        (isVector(kind) || std::ranges::any_of(a, [&](Node x) { return isVector(type(x->type)); })))
      return vector(node);
    return scalar(node, kind, exprs(a));
  }
  Val rtAt(string_view name, Kind kind, Vals args, Node node) {
    args.push_back(origin(node));
    return rt(name, kind, args);
  }

  Val memberOf(Node node) {
    if (!kernel) {
      // Transfer one field instead of the whole element.
      Node base = node;
      std::string path;
      while (base->op == Member && (!width(base->args[0]->type) || base->name.size() == 1))
        path = join(base->name, path.empty() ? "" : ".", path), base = base->args[0];
      if (!path.empty() && base->op == Load) return access(replace(base, {.name = path}));
    }
    const Type from = node->args[0]->type;
    const Val value = expr(node->args[0]);
    if (!width(from) || node->name.size() == 1) return b.extract(value, field(from, node->name));
    Vals lanes;
    for (int i : components(node->name)) lanes.push_back(b.extract(value, i));
    return joined(type(node->type), lanes);
  }

  // One operation without vectors, also for one component of them.
  Val scalar(Node node, Kind kind, const Vals& args) {
    const auto op = node->op;
    const auto name = node->name;
    if (op == Builtin) {
      if (auto entry = instruction(node)) return apply(*entry, kind, args);
      if (name == "nextFrame") return b.compare('s', NotEqual, rt("next", WHOLE), zero);
      if (name == "textLength") return b.load(b.step(b.cast("bitcast", args[0], "i32*"), {whole(-1)}));
      if (name == "textAt") return rtAt("text_at", WHOLE, args, node);
      return rt("clock", REAL, {whole(name == "deltaTime")});
    }
    if (op == Construct && p.records.has(node->type->name)) {
      Val value = null(kind);
      for (size_t j = 0; j < args.size(); ++j) value = b.insert(value, args[j], 2 * int(j));
      return value;
    }
    const bool real = !args.empty() && args[0].kind == REAL;
    switch (op) {
      case Cast: case Construct: return cast(args[0], kind);
      case Neg: return b.negative(args[0]);
      case Not: case BitNot: return b.opposite(args[0]);
      case Add:
        if (node->args[0]->type == STRING) return rt("concat", POINTER, args);
        return b.op(real ? "fadd" : "add", args[0], args[1]);
      case Sub: return b.op(real ? "fsub" : "sub", args[0], args[1]);
      case Mul: return b.op(real ? "fmul" : "mul", args[0], args[1]);
      case Div: return b.op(real ? "fdiv" : "sdiv", args[0], args[1]);
      case Mod: return b.op("srem", args[0], args[1]);
      case BitAnd: return b.op("and", args[0], args[1]);
      case BitOr: return b.op("or", args[0], args[1]);
      case BitXor: return b.op("xor", args[0], args[1]);
      case ShiftLeft: return b.op("shl", args[0], args[1]);
      case ShiftRight: return b.op("ashr", args[0], args[1]);
      case Equal: case NotEqual: case Less: case LessEqual: case Greater: case GreaterEqual:
        if (node->args[0]->type == STRING) return b.compare('s', op, call("strcmp", WHOLE, args), zero);
        return b.compare(!real ? 's' : op == NotEqual ? 'u' : 'o', op, args[0], args[1]);
      default: fail("E0102", join("Unsupported native operation ", vg::name(op)), node->site);
    }
  }

  // Call the CPU function of a built-in, from LLVM or the C library, or expand the built-in here if it has none.
  Val apply(const Instruction& entry, Kind kind, const Vals& x) {
    if (!entry.cpu.empty()) return call(entry.cpu, kind, x);
    auto better = [&](Code relation, Val a, Val c) { return b.select(b.compare('o', relation, c, a), c, a); };
    if (entry.name == "min") return better(Less, x[0], x[1]);
    if (entry.name == "max") return better(Greater, x[0], x[1]);
    if (entry.name == "abs") {
      const Val test = b.compare('s', Less, x[0], zero);
      return b.select(test, b.negative(x[0]), x[0]);
    }
    if (entry.name == "smoothstep") {
      const Val over = b.op("fsub", x[2], x[0]), range = b.op("fsub", x[1], x[0]);
      const Val t = better(Less, better(Greater, b.op("fdiv", over, range), real(0)), real(1));
      const Val square = b.op("fmul", t, t);
      return b.op("fmul", square, b.op("fsub", real(3), b.op("fmul", real(2), t)));
    }
    if (entry.name == "reflect") {
      const Val twice = b.op("fmul", real(2), dot(x[1], x[0]));
      return lanes(kind, [&](const Vals& row) { return b.op("fsub", row[0], b.op("fmul", twice, row[1])); }, x);
    }
    if (entry.name == "dot") return dot(x[0], x[1]);
    if (entry.name == "operator*") return turn(x[0], x[1]);
    if (entry.name == "transpose") return transpose(x[0]);
    if (entry.name == "inverse") return inverse(x[0]);
    throw std::runtime_error(join("No LLVM for ", entry.name));
  }

  Val allocate(Type kind, const Vals& shape, Val site = nothing, string_view role = "Data", string_view use = "Host") {
    auto& layout = launches.types.at(kind->element);
    const Val size = whole(layout.align(layout.size));
    return rt("alloc", POINTER, packed(shape) + Vals{size, site, code(ROLE, role), code(USE, use)});
  }

  // Images. A program holds handles, as for arrays.
  Val image(Node node) {
    const int rank = node->type->rank;
    const Vals shape = exprs(node->args.first(rank));
    const Val result = sized(node->type, node->name, shape, node->args[rank]->name, origin(node));
    for (Node value : node->args.skip(rank + 1)) rt("clear", NONE, {result, color(value)});
    return result;
  }
  Val sized(Type kind, string_view name, const Vals& shape, string_view form, Val site = nothing) {
    return rt("image", POINTER, Vals{string(name), code(SURFACE, form.substr(9))} + packed(shape) +
                                    Vals{whole(std::max(width(kind->element), 1)), site});
  }

  Val color(Node node) {
    const Val value = expr(node);
    Vals lanes = value.kind == REAL ? Vals{value} : parts(value);
    lanes.resize(4, real(0));
    return spill(joined(types.at(VEC4), lanes));
  }
  Val spill(Val value) {
    const Val cell = entry.local(value.kind);
    b.store(value, cell);
    return b.cast("bitcast", cell, POINTER);
  }

  Val joined(Kind kind, const Vals& parts) {
    Val value = null(kind);
    for (size_t k = 0; k < parts.size(); ++k) value = b.insert(value, parts[k], int(k));
    return value;
  }
  Vals parts(Val value) {
    Vals result;
    for (int k = 0; k < count(value.kind); ++k) result.push_back(b.extract(value, k));
    return result;
  }

  Val lanes(Kind kind, auto scalar, const Vals& args) {
    std::vector<Vals> columns;
    for (auto& x : args) columns.push_back(isVector(x.kind) ? parts(x) : Vals(count(kind), x));
    Vals result;
    for (int k = 0; k < count(kind); ++k) {
      Vals row;
      for (auto& column : columns) row.push_back(column[k]);
      result.push_back(scalar(row));
    }
    return joined(kind, result);
  }

  Val dot(Val x, Val y) {
    const Vals left = parts(x), right = parts(y);
    Vals products;
    for (size_t k = 0; k < left.size(); ++k) products.push_back(b.op("fmul", left[k], right[k]));
    Val total = products[0];
    for (size_t k = 1; k < products.size(); ++k) total = b.op("fadd", total, products[k]);
    return total;
  }

  Val transpose(Val matrix) {
    std::vector<Vals> columns;
    for (auto& column : parts(matrix)) columns.push_back(parts(column));
    Vals rows;
    for (int k = 0; k < 4; ++k)
      rows.push_back(joined(inner(matrix.kind), {columns[0][k], columns[1][k], columns[2][k], columns[3][k]}));
    return joined(matrix.kind, rows);
  }

  Val turn(Val matrix, Val v) {
    Vals result;
    for (auto& row : parts(transpose(matrix))) result.push_back(dot(row, v));
    return joined(v.kind, result);
  }

  Val vector(Node node) {
    const Kind kind = type(node->type);
    const Vals args = exprs(node->args);
    if (node->type == MAT4 && node->op == Construct) return joined(kind, args);
    if (node->op == Construct) {
      Vals values;
      for (auto& x : args) values = values + (isVector(x.kind) ? parts(x) : Vals{x});
      for (auto& x : values) x = cast(node->type == IVEC2 ? cast(x, WHOLE) : x, REAL);
      return joined(kind, values.size() > 1 ? values : Vals(count(kind), values[0]));
    }
    auto entry = node->op == Builtin ? instruction(node) : nullptr;
    if (entry && entry->whole) return apply(*entry, kind, args);
    // Every other operation works on each component as on scalars.
    return lanes(kind, [&](const Vals& row) { return scalar(node, REAL, row); }, args);
  }

  // The adjugate divided by the determinant. LLVM shares the repeated products.
  Val inverse(Val matrix) {
    std::vector<Vals> m;
    for (auto& column : parts(matrix)) m.push_back(parts(column));
    auto without = [](std::vector<int> all, int x) { return std::erase(all, x), all; };
    auto det = [&](auto& det, const std::vector<int>& rows, const std::vector<int>& columns) -> Val {
      Val total;
      for (size_t k = 0; k < columns.size(); ++k) {
        Val term = m[columns[k]][rows[0]];
        if (rows.size() > 1)
          term = b.op("fmul", term, det(det, {rows.begin() + 1, rows.end()}, without(columns, columns[k])));
        total = k ? b.op(k % 2 ? "fsub" : "fadd", total, term) : term;
      }
      return total;
    };
    const std::vector<int> all{0, 1, 2, 3};
    const Val scale = b.op("fdiv", real(1), det(det, all, all));
    Vals columns;
    for (int c : all) {
      Vals column;
      for (int r : all) {
        const Val value = det(det, without(all, c), without(all, r));
        column.push_back(b.op("fmul", scale, (r + c) % 2 ? b.negative(value) : value));
      }
      columns.push_back(joined(inner(matrix.kind), column));
    }
    return joined(matrix.kind, columns);
  }

  // 64-bit integers only occur in the tests before a launch.
  Val wide(Node node) {
    Vals args;
    for (Node a : node->args) {
      const Val value = expr(a);
      args.push_back(value.kind == WHOLE ? b.cast("sext", value, WIDE) : value);
    }
    if (node->op == Cast) return args[0];
    if (is(node, Add, Sub, Mul))
      return b.op(node->op == Add ? "add" : node->op == Sub ? "sub" : "mul", args[0], args[1]);
    return b.compare('s', node->op, args[0], args[1]);
  }

  Val external(string_view name, const Function& fn, const Vals& args) {
    Vals native{rt("begin", POINTER, {string(fn.provided.empty() ? name : fn.provided)})};
    for (size_t i = 0; i < fn.params.size(); ++i) {
      const Type kind = fn.params[i]->type;
      auto mode = (*fn.external)[i];
      if (mode.empty()) {
        native.push_back(args[i]);
        continue;
      }
      const Val real = whole(kind->element == F32), in = whole(mode != "write"), out = whole(mode != "read");
      native.push_back(rt("borrow", POINTER, {args[i], real, in, out}));
      if (kind->rank == 1) native.push_back(rt("length", WHOLE, {args[i]}));
      else for (int k = 0; k < kind->rank; ++k) native.push_back(call("vg_axis", WHOLE, {args[i], whole(k)}));
    }
    Val to;
    if (fn.result != VOID) {
      to = entry.local(type(fn.result));
      b.store(null(inner(to.kind)), to);
      native.push_back(to);
    }
    const bool text = fn.result == STRING;
    const Val status = call(symbol(name, fn), WHOLE, native);
    const Val result = rt("end", POINTER, {status, text ? b.load(to) : nothing, whole(text)});
    return fn.result == VOID ? Val() : text ? result : b.load(to);
  }

  Val invoke(Node node) {
    auto fn = p.functions.find(node->name);
    Vals args;
    for (size_t i = 0; i < node->args.size(); ++i) {
      Node a = node->args[i];
      args.push_back(fn && !a->type->resource() && fn->writable.has(fn->params[i]->name) ? address(a) : expr(a));
    }
    // Row exclusivity is checked only after every argument has passed its bounds checks.
    for (Node check : node->body) expr(check);
    if (node->name == "print") {
      Type kind = node->args[0]->type;
      if (kind == BOOL) kind = I32, args = {cast(args[0], WHOLE)};
      return rt(join("print_", kind->name), NONE, args);
    }
    if (kernel) {
      // GPU helpers are inlined so their captured globals share the kernel ABI.
      auto outer = std::pair(slots, returning);
      returning.first = entry.local(type(fn->result)), returning.second = &b.fn->block();
      for (size_t i = 0; i < args.size(); ++i) local(fn->params[i]->name, args[i]);
      statements(fn->body);
      auto [to, end] = returning;
      b.block = end;
      std::tie(slots, returning) = std::move(outer);
      return b.load(to);
    }
    if (node->site) rt("enter", NONE, {string(node->site->label())});
    const Val result = fn->external ? external(node->name, *fn, args) : b.call(function(node->name), Vals{ctx} + args);
    if (node->site) rt("leave", NONE);
    return result;
  }
  Symbol& function(string_view name) { return *module.known.at(text("fn.", name)); }

  bool creates(Nodes body) {
    return holds(body) || (!kernel && std::ranges::any_of(walk(body), [](Node n) { return n->type == STRING; }));
  }
  // Returns true if this code creates handles of arrays, images or meshes on the CPU.
  bool holds(Nodes body) {
    return !kernel && std::ranges::any_of(walk(body), [](Node n) {
      return is(n, Objects, Allocate, Counted, Share, Reshape, Slot, Pack, Snapshot, Packet, Build, Mipmaps, Slice, Layer, Level) ||
             (n->op == vg::Call && n->type->resource());
    });
  }

  // Nothing after a return, break or continue is reachable.
  void statements(Nodes body) {
    for (Node s : body) {
      statement(s);
      if (b.block->done) break;
    }
  }

  // Locals declared inside an iteration die before the next iteration.
  void scope(Nodes body) {
    auto saved = slots;
    const bool scoped = creates(body);
    if (scoped) marks.push_back(rt("mark", WHOLE));
    statements(body);
    if (scoped) {
      const Val mark = marks.back();
      marks.pop_back();
      if (!b.block->done) rt("release", NONE, {mark, nothing});
    }
    slots = std::move(saved);
  }

  // Handles made by the test are released before the branch, so that a later write does not copy shared storage.
  Val condition(Node test) {
    if (!creates({test})) return expr(test);
    const Val mark = rt("mark", WHOLE), result = expr(test);
    rt("release", NONE, {mark, nothing});
    return result;
  }

  void loop(auto test, auto body) {
    auto &check = b.fn->block(), &work = b.fn->block(), &done = b.fn->block();
    auto outer = std::tuple(breaks, continues, std::exchange(marks, {}));
    breaks = &done, continues = &check;
    b.branch(check);
    b.block = &check;
    const Val more = test();
    b.branch(more, work, done);
    b.block = &work;
    body();
    if (!b.block->done) b.branch(check);
    b.block = &done;
    std::tie(breaks, continues, marks) = std::move(outer);
  }

  void statement(Node s) {
    if (s->op == For && !kernel) {
      if (p.target == "native" && repeated(s)) return;
      if (auto span = continuous(s)) return window(s, *span);
    }
    if (!is(s, Let, Assign, Store, Call, Sequence, Present, Clear) || !holds({s})) return step(s);
    // Temporary handles are released after their statement, so that the next write does not copy shared storage.
    const Val mark = rt("mark", WHOLE);
    step(s);
    if (s->op != Let || s->args[0]->type != STRING)
      rt("release", NONE, {mark, s->op == Let && s->args[0]->type->resource() ? get(s->args[0]->name) : nothing});
  }

  // Visit a run of elements at once. The runtime checks and writes back whole windows. A fill reads nothing.
  void window(Node s, const Traversal& span) {
    const Vals limit = span.end->op == Length ? Vals{zero, zero} : Vals{one, expr(span.end)};
    auto nodes = walk(s->body[0]);
    auto found = std::ranges::find_if(nodes, [](Node n) { return n->op == Load; });
    Node access = found == nodes.end() ? s->body[0] : *found;
    const Vals range{expr(span.array), expr(span.start)};
    rtAt("each", NONE, range + limit + Vals{whole(access->op == Store ? 2 : span.write)}, access);
    const Val first = entry.local(WHOLE), size = entry.local(WHOLE), k = entry.local(WHOLE),
              item = entry.local(POINTER);
    auto outer = slots;
    slots[span.index->name] = entry.local(WHOLE);
    loop([&] {
      b.store(rt("window", POINTER, {first, size}), item);
      return b.compare('u', NotEqual, b.load(item), nothing);
    }, [&] {
      if (span.write) invalidate(span.array);
      b.store(zero, k);
      loop([&] {
        const Val at = b.load(k);
        return b.compare('s', Less, at, b.load(size));
      }, [&] {
        const Val at = b.load(k);
        b.store(b.op("add", b.load(first), at), slots.at(span.index->name));
        const Val data = b.cast("bitcast", b.load(item), pointer(type(span.array->type->element)));
        slots["@vgItem"] = b.step(data, {at});
        step(span.body);
        b.store(b.op("add", at, one), k);
      });
    });
    slots = std::move(outer);
  }

  void step(Node s) {
    const Nodes args = s->args;
    switch (s->op) {
      case Let: return void(local(slotName(args[0]), expr(args[1]), args[0]->type));
      case Assign: {
        if (args[0]->type == STRING) return void(call("vg_assign", NONE, {get(args[0]->name), expr(args[1])}));
        if (args[0]->op == ObjectField && args[0]->type->resource()) {
          Val value = expr(args[1]), target = expr(args[0]);
          if (args[0]->type->objects()) return void(call("vg_objects_assign", NONE, {target, value}));
          return void(rtAt("rebind", NONE, {target, value}, s));
        }
        if (args[0]->type->objects()) return void(call("vg_objects_assign", NONE, exprs(args)));
        if (args[0]->type->resource()) return void(rtAt("rebind", NONE, exprs(args), s));
        const Val value = expr(args[1]);
        return b.store(value, address(args[0]));
      }
      case vg::Block: return scope(s->body);
      case Sequence:
        for (Node inner : s->body) statement(inner);
        return step(args[0]);
      case If: {
        bool left = true;
        auto [yes, no] = branches(s);
        auto arm = [&](Nodes body) { return [&, body] { scope(body), left &= b.block->done; }; };
        b.either(condition(args[0]), arm(yes), arm(no));
        if (left) b.last("unreachable");
        return;
      }
      case Break: case Continue:
        if (!marks.empty()) rt("release", NONE, {marks[0], nothing});
        return b.branch(*(s->op == Break ? breaks : continues));
      case For: case While: {
        const bool counted = s->op == For;
        if (counted) statement(args[0]);
        return loop([&] { return condition(args[counted]); }, [&] {
          if (counted) scope(stepFirst(s->body, args[2]));
          else scope(s->body);
          if (counted && !b.block->done) scope({args[2]});
        });
      }
      case Return: {
        if (args.empty()) {
          rt("release", NONE, {mark, nothing});
          return b.last("ret void");
        }
        const Val value = expr(args[0]);
        if (kernel) {
          b.store(value, returning.first);
          return b.branch(*returning.second);
        }
        rt("release", NONE, {mark, value.kind == POINTER ? value : nothing});
        return b.give(value);
      }
      case Publish: {
        const Val n = expr(args.back());
        for (Node a : args.drop(1)) b.store(n, b.cast("bitcast", slices.at(a->name)[1], "i32*"));
        return;
      }
      case Merge: {
        const Val base = b.cast("bitcast", slices.at(args[0]->name)[0], "i32*"),
                  to = b.step(base, {expr(args[1])}), old = b.load(to);
        return b.store(b.op("add", old, expr(args[2])), to);
      }
      default: expr(s);
    }
  }

  void globalVariable(string_view name, Type kind) {
    fields[name] = type(kind);
  }
  Val capacity(string_view name) { return call("vg_capacity", WHOLE, {get(name)}); }

  void host() {
    const bool vulkan = p.target == "vulkan";
    const Uses use = vulkan ? arrayUses(p) : [](auto, auto) -> string_view { return "Host"; };
    Table<std::pair<Type, int64_t>> shared;  // A call allocates the others.
    for (auto& [name, array] : p.arrays)
      if (!array.second.node) shared[name] = {array.first, array.second.number.value_or(0)};
    for (auto& [name, array] : shared) globalVariable(name, array.first);
    for (auto& [name, value] : p.values) globalVariable(name, value->type);
    for (auto& [_, r] : p.reuse) globalVariable(r.state->name, I32);
    const auto meshes = usedMeshes(p);
    for (auto name : meshes) globalVariable(name, vg::type("Mesh"));
    std::string members;
    for (auto& [_, kind] : fields) members += join(members.empty() ? "" : ", ", kind);
    module.add({.name = "%Globals", .kind = {}, .text = join("%Globals = type {", members, "}")});
    std::vector<string_view> functions;
    for (auto& [name, fn] : p.functions) {
      if ((!fn.entry() && fn.stage != "cpu") || fn.external) continue;
      functions.push_back(name);
      std::vector<Kind> params{POINTER};
      for (Node q : fn.params)
        params.push_back(fn.writable.has(q->name) && !q->type->resource() ? pointer(type(q->type)) : type(q->type));
      module.function(text("fn.", name), type(fn.result), params, "internal");
    }
    for (auto name : functions) define(name, p.functions.at(name), use);

    start(module.function("vg_entry", NONE, {POINTER}, "internal"));
    for (auto& [_, r] : p.reuse) b.store(zero, global(r.state->name));
    if (vulkan) {
      rt("check_size", NONE, {whole(launches.size)});
      for (auto& [name, place] : launches.globals)
        rt("load", NONE, {whole(place.at), whole(place.size), b.cast("bitcast", global(name), POINTER)});
      for (auto name : meshes) b.store(rt("lookup", POINTER, {string(name)}), global(name));
    } else {
      for (auto& [name, value] : p.values) b.store(expr(value), global(name));
    }
    const auto controls = controlArrays(p);
    for (auto& [name, array] : shared) {
      auto& [kind, n] = array;
      Vals shape;
      if (auto sides = p.shapes.find(name))
        for (int64_t side : *sides) shape.push_back(whole(side));
      else shape = {whole(n)};
      Val handle;
      if (kind->image()) {
        handle = sized(kind, name, shape, p.formats.at(name));
      } else if (p.countOnly.has(name)) {
        const Val slot = rt("slot", POINTER);
        handle = rt("prefix", POINTER, {slot, whole(n)});
      } else {
        auto role = p.fault && name == p.fault->name ? "Diagnostic" : controls.has(name) ? "Control" : "Data";
        handle = allocate(kind, shape, nothing, role, use({}, name));
      }
      b.store(handle, global(name));
    }
    if (!p.sites.empty()) {
      std::string rows;
      for (auto site : p.sites) rows += join(rows.empty() ? "" : ", ", show(string(site)));
      const Val all{array(POINTER, p.sites.size()), text("[", rows, "]")};
      const Val table = module.variable("sites", "internal constant", all);
      rt("sites", NONE, {part(table, {0, 0}), whole(p.sites.size())});
    }
    if (p.fault) rt("fault", NONE, {get(p.fault->name)});
    for (Node s : p.startup) statement(s);
    if (p.exports.empty()) {
      const bool main = std::ranges::find(functions, "main") != functions.end();
      if (!main) rt("next", WHOLE);
      b.call(function(main ? "main" : ""), {ctx});
    }
    finish();
  }

  struct Binding {
    Val flag, mode;
    Table<Val> selected;
  };

  // The VG arguments have already been evaluated. Match their actual slots
  // to a state address and command handles, then run the common body once.
  Binding bindEntry(string_view name) {
    Binding result;
    auto region = p.regions.find(name);
    auto layout = region ? &p.reuse.at(region->binding) : nullptr;
    Table<Val> commands;
    for (auto& [key, r] : p.reuse) {
      if (r.function != name) continue;
      auto flag = global(r.state->name);
      if (r.actual.empty()) {
        result.flag = flag;
        break;
      }
      Val match = truth(true);
      for (auto& [slot, object] : r.actual) {
        if (object == r.transient) continue;
        auto same = b.compare('u', Equal, get(slot), b.load(global(object)));
        match = b.op("and", match, same);
      }
      result.selected[key] = match;
      if (result.flag.ref.empty()) {
        // An unmatched invocation always does the complete computation.
        result.flag = entry.local(WHOLE);
        b.store(zero, result.flag);
      }
      result.flag = b.select(match, flag, result.flag);
      for (size_t i = 0; i < r.packets.size(); ++i) {
        auto slot = layout->packets.at(i)->name;
        auto& command = commands[slot];
        if (command.ref.empty()) command = b.load(global(slot));
        command = b.select(match, b.load(global(r.packets[i]->name)), command);
      }
    }
    result.mode = b.load(result.flag);
    if (layout) local(layout->state->name, result.mode);
    for (auto& [slot, value] : commands) local(slot, value);
    return result;
  }

  void advanced(string_view writer, Val mode, Val selected = {}) {
    // A second write loses the first command. Each consumer advances independently.
    for (auto& [_, r] : p.reuse) {
      auto kind = r.writers.find(writer);
      if (!kind && r.publisher != writer) continue;
      Val flag = global(r.state->name), old = b.load(flag), next = zero;
      if (r.publisher == writer) {
        // Every descendant loses its pending command. A clean result
        // stays clean until its immediate parent actually runs.
        next = b.select(b.compare('s', Equal, old, whole(2)), zero, old);
      } else if (*kind && !r.packets.empty()) {
        Val ready = b.compare('s', Equal, old, one);
        if (!r.publisher.empty()) ready = b.op("and", ready, b.compare('s', Equal, mode, whole(2)));
        next = b.select(ready, whole(*kind), zero);
      }
      b.store(selected.ref.empty() ? next : b.select(selected, next, old), flag);
    }
  }

  Val needed(string_view name, const ResultInputs& key) {
    rt("result", NONE, {string(name)});
    for (auto input : key.inputs) rt("input", NONE, {get(input), one});
    for (auto shape : key.shapes) rt("input", NONE, {get(shape), zero});
    for (auto scalar : key.scalars) {
      Val value = get(scalar);
      if (value.kind == I1) value = b.cast("zext", value, WHOLE);
      rt("scalar", NONE, {spill(value), whole(4)});
    }
    for (auto output : key.outputs) rt("output", NONE, {get(output)});
    rt("domain_of", NONE, {get(key.domain)});
    auto window = launches.changes.find(name);
    return b.compare('s', NotEqual, rt("needed", WHOLE,
                      {whole(window ? window->before : -1), whole(window ? window->after : -1)}), zero);
  }

  void define(string_view name, const Function& fn, const Uses& use) {
    const bool vulkan = p.target == "vulkan", marked = !fn.entry() || vulkan || p.exports.has(name);
    auto& to = function(name);
    start(to);
    if (marked) mark = rt("mark", WHOLE);
    for (size_t i = 0; i < fn.params.size(); ++i) {
      Node q = fn.params[i];
      if (fn.writable.has(q->name) && !q->type->resource()) slots[q->name] = to.args[i + 1];
      else local(q->name, to.args[i + 1], q->type);
    }
    if (auto before = p.entering.find(name))
      for (Node s : *before) statement(s);
    if (fn.entry()) {
      const bool result = p.reuse.has(name);
      Binding binding;
      if (result) {
        binding = bindEntry(name);
        rt("selected", NONE, {string(name), binding.mode});
      }
      auto run = [&] {
        if (vulkan) launchAll(name);
        else for (size_t i = 0; i < p.plan.size(); ++i)
          if (p.plan[i].function == name) dispatch(int(i), p.plan[i], fn);
        if (binding.selected.empty()) advanced(name, binding.mode);
        else for (auto& [key, selected] : binding.selected) advanced(key, binding.mode, selected);
        if (result) b.store(one, binding.flag);
      };
      if (result) b.when(b.compare('s', NotEqual, binding.mode, one), run);
      else if (auto key = p.results.find(name))
        b.when(needed(name, *key), [&] { run(); rt("complete", NONE); });
      else run();
    } else {
      if (name == "main" && graphics(p) && !interactive(p)) rt("next", WHOLE);
      if (vulkan) statements(each(fn.body, [&](Node s) { return localUses(s, name, use); }));
      else statements(fn.body);
    }
    if (!b.block->done && marked) rt("release", NONE, {mark, nothing});
    finish();
  }

  void conflicts(const Access& access, Val n, Val site) {
    for (auto& [names, conflict] : access.conflicts) {
      const Val x = get(names.first), alias = b.compare('u', Equal, x, get(names.second));
      b.when(b.op("and", alias, b.compare('s', GreaterEqual, n, whole(conflict.minimum))), [&] {
        const Val message = string(join("VG E0203  ", conflict.message));
        rt("conflict", NONE, {message, conflict.site ? string(conflict.site->show()) : site});
      });
    }
  }

  // A conditional store may not execute, but a single host-known address
  // bounds every successful write. Never evaluate an index on the host.
  Node pointWrite(const Batch& batch, string_view key) {
    auto& fn = p.functions.at(batch.function);
    if (fn.body.size() != 1 || !batch.versions.empty()) return {};
    auto loop = fn.body.front();
    if (loop->op != Parallel || loop->args[1]->op != Literal || integer(loop->args[1]) != 1 ||
        contains(loop, Assign, Merge, Publish, Call)) return {};
    Node at;
    for (Node n : walk(loop->body))
      if (n->op == Store && n->args[0]->name == key) {
        if (at) return {};
        at = n->args[1];
      }
    return at && at->type == I32 && (is(at, Literal) || has(fn.params, at)) ? at : Node{};
  }

  // Give the launch its own outputs before any of them is written.
  void prepare(const Batch& batch, Val n, const Table<Val>& known, const Vals& shape = {}) {
    auto& access = batch.accesses[0];
    Node count = batch.loops[0]->args[1];
    std::vector<std::tuple<string_view, Type, string_view>> given;
    for (auto& a : batch.arrays)
      if (auto name = std::get<0>(a); !batch.versions.has(name) && !batch.owners.has(name)) given.push_back(a);
    for (auto& [key, kind, mode] : given) {
      if (!writes(mode)) continue;
      Val extent = whole(-1);
      // A packet may cover only part of the array. Keep old elements even if a snapshot requires detaching.
      if (!p.regions.has(batch.function) && mode == "write" && access.writesEach.has(key) &&
          is(count, Length, Literal, Range)) {
        extent = n;
        // Another parameter may read the old contents through the same handle.
        for (auto& [other, t, use] : given)
          if (t == kind && reads(use)) {
            const Val x = get(key), same = b.compare('u', Equal, x, get(other));
            extent = b.select(same, whole(-1), extent);
          }
      }
      auto at = kind->name == "Array" && kind->rank == 1 ? pointWrite(batch, key) : Node{};
      if (at) rt("edit_at", NONE, {get(key), expr(at)});
      else rt("edit", NONE, {get(key), extent});
    }
    for (auto& [key, version] : batch.versions) {
      auto& [previous, preserve] = version;
      Val keep = truth(preserve.value_or(true));
      if (!preserve) {
        std::vector<std::pair<Val, Val>> sides;
        if (count->op != Range) {
          auto length = known.find(key);
          sides.push_back({n, length ? *length : capacity(previous)});
        } else {
          auto order = access.writesEach.get(key);
          for (int k = 0; k < int(count->args.size()); ++k) {
            const int axis = order.empty() ? k : order[k];
            const Val side = shape.empty() ? expr(count->args[axis]) : shape[axis + 1];
            sides.push_back({side, call("vg_axis", WHOLE, {get(previous), whole(k)})});
          }
        }
        for (size_t k = 0; k < sides.size(); ++k) {
          const Val differs = b.compare('s', NotEqual, sides[k].first, sides[k].second);
          keep = k ? b.op("or", keep, differs) : differs;
        }
      }
      const Val from = get(previous);
      local(key, rt("successor", POINTER, {from, b.cast("zext", keep, WHOLE)}));
    }
    if (!batch.schedule) prepareOwners(batch);
    for (auto& [key, mode] : batch.resources)
      if (key.ends_with(".vertices") && writes(mode)) rt("edit", NONE, {get(resource(key)), whole(-1)});
  }
  void prepareOwners(const Batch& batch) {
    for (auto& [key, name] : batch.owners) {
      Val size = capacity(name);
      if (auto sparse = batch.sparseKeys.find(key)) {
        const Val keys = capacity(*sparse), few = b.compare('u', LessEqual, keys, b.op("lshr", size, one));
        size = b.select(few, b.op("add", keys, keys), size);
      }
      local(key, allocate(INTEGERS, {size}, nothing, "Data", "Gpu"));
    }
  }
  // The mesh that a resource belongs to, or the resource itself.
  static string_view resource(string_view key) {
    return key.ends_with(".vertices") ? key.substr(0, key.size() - string_view(".vertices").size()) : key;
  }

  void commit(const Batch& batch) {
    for (auto& [key, version] : batch.versions) {
      const Val to = get(version.first);
      rt("rebind", NONE, {to, get(key), nothing});
    }
  }

  // Vulkan: the runtime gets the number of a shader, its arrays, its images and its push constants.
  void launchAll(string_view name) {
    for (auto& [key, length] : launches.hidden.at(name)) local(key, expr(length));
    arguments(name);
    auto region = p.regions.find(name);
    auto r = region ? &p.reuse.at(region->binding) : nullptr;
    size_t next = 0;
    for (size_t i = 0; i < p.plan.size(); ++i)
      if (auto& batch = p.plan[i]; batch.function == name && batch.tests.empty())
        levels(batch, [&] {
          Val command;
          if (r && !r->packets.empty()) {
            Val indirect = b.compare('s', Equal, get(r->state->name), whole(2));
            command = b.select(indirect, expr(r->packets.at(next++)), nothing);
          }
          launch(int(i), batch, command);
        });
  }

  void arguments(string_view name) {
    for (auto& [key, place] : launches.entries.at(name))
      rt("store", NONE, {whole(place.at), whole(place.size), spill(get(key))});
  }

  // Returns a handle to the copy that the launch can read, or a null pointer.
  Val turned(const Batch& batch, Val n) {
    auto& turn = *batch.turn;
    Val safe = b.compare('s', Greater, n, zero);
    for (Node test : turn.tests) safe = b.op("and", safe, expr(test));
    return b.choose(safe, [&] {
      const Val rows = expr(turn.rows), base = expr(turn.base), step = expr(turn.step), from = expr(turn.array);
      const Val columns = expr(turn.columns);
      // Reserve the buffers needed even if the copy does not fit. No bindings cross the nested launch.
      for (auto& [key, type, mode] : (batch.fast ? p.plan[*batch.fast] : batch).arrays)
        if (!type->image()) rt("bind", NONE, {get(key), code(ACCESS, mode), zero});
      const Val copy = rt("turned", POINTER, {from, base, step, rows, columns, n});
      b.when(b.compare('s', NotEqual, rt("stale", WHOLE), zero), [&] {
        b.call(function(p.turner), {ctx, from, base, step, rows, copy});
        arguments(batch.function);  // Both functions store their arguments in the same place.
      });
      return copy;
    }, [&] { return nothing; });
  }

  // Climb until one block remains, or descend adding the carries of each level.
  void levels(const Batch& batch, const std::function<void()>& launch) {
    Node loop = batch.loops[0], count = loop->args[1];
    auto level = count->args.empty() ? nullptr : p.levels.find(count->args[0]->name);
    if (!level) return launch();
    auto nodes = walk(loop->body);
    Node store = *std::ranges::find_if(nodes, [](Node n) { return n->op == Store; });
    const bool climb = loop->op == Scan;
    Node upper = store->args[0], lower = climb ? store->args[2]->args[0] : upper;
    if (climb) rt("levels", NONE, {expr(*level)});
    else upper = store->args[2]->args[1]->args[0];
    this->loop([&] {
      return b.compare('s', NotEqual, climb ? rt("climb", WHOLE, {whole(GROUP_SIZE)}) : rt("descend", WHOLE), zero);
    }, [&] {
      const Val mark = rt("mark", WHOLE);
      local(upper->name, rt("level", POINTER, {zero}));
      local(lower->name, rt("level", POINTER, {one}));
      launch();
      if (!climb) rt("drop_level", NONE);
      rt("release", NONE, {mark, nothing});
    });
  }

  // Check one launch. The length may only be known on the device.
  std::pair<Val, Vals> countOf(const Batch& batch, Node loop, Val site, Vals& shape) {
    Node count = loop->args[1];
    auto [limits, most] = launchSize(p, batch, loop);
    auto fixed = [&](string_view name) { return call("vg_fixed", WHOLE, {get(name)}); };
    Val n = zero;
    Vals command{nothing, nothing};
    if (count->op == DeviceLength) {
      n = capacity(count->name);
    } else if (count->op == Indirect) {
      command = exprs(count->args);
      if (!count->name.empty()) rt("fit", NONE, {get(count->name), site});
    } else if (complete(loop)) {
      n = count->op == Length ? fixed(count->args[0]->name) : expr(count);
      for (Node length : loop->args.skip(2)) match(count, length, n, fixed(length->args[0]->name), site);
    } else {
      const Vals axes = index(count);
      if (count->op == Range) shape = axes;
      n = rt("extent", WHOLE, axes + Vals{site});
    }
    if (count->op != Range)
      for (auto& [name, whole] : limits) rt("range", NONE, {n, whole ? fixed(name) : capacity(name), zero, site});
    if (most) n = b.select(b.compare('s', Less, n, whole(*most)), n, whole(*most));
    return {n, command};
  }

  void match(Node count, Node other, Val n, Val size, Val site) {
    if (!other->args.empty() && other->args[0]->type->rank > 1)
      rt("same_shape", NONE, {expr(count->args[0]), expr(other->args[0]), site});
    else rt("range", NONE, {n, size, one, site});
  }

  void checkOutput(const Batch& batch, Node loop, Val command, Val n, Val site) {
    if (loop->op != Scan && loop->name != "map") return;
    auto key = batch.origin(loop->body.back()->args[0]->name);
    if (launches.parts.at(batch.function).has(key) && p.live(batch.function).has(key))
      rt("check_output", NONE, {get(key), command, n, site});
  }

  void launch(int number, const Batch& batch, Val packet) {
    Val n = zero;
    Vals command{nothing, nothing}, shape = packed({zero});
    Table<const Site*> cubes;
    for (size_t i = 0; i < batch.loops.size(); ++i) {
      Node loop = batch.loops[i];
      const Val site = origin(loop);
      if (is(loop, Parallel, Reduce, Scan)) std::tie(n, command) = countOf(batch, loop, site, shape);
      checkOutput(batch, loop, command[0], n, site);
      conflicts(batch.accesses[i], n, nothing);
      for (auto& [key, place] : batch.accesses[i].cubes) cubes[key] = place;
    }
    Node loop = batch.loops[0], count = loop->args[1];

    auto submit = [&] {
      prepare(batch, n, {});
      // Bind only the active prefix of the shared scratch array.
      if (loop->op == Reduce && loop->body.back()->args[0]->op == Partials) {
        Node scratch = loop->body.back()->args[0];
        const Val all = b.load(global(scratch->name));  // The local name still holds the prefix of the last launch.
        local(scratch->name, rt("partials", POINTER, {expr(scratch->args[0]), all, n, whole(GROUP_SIZE)}));
      }
      auto bind = [&](int shader, Val copy = {}) {
        const auto& selected = p.plan[shader];
        if (auto ticket = launches.tickets[shader])
          rt("store", NONE, {whole(*ticket), whole(4), spill(rt("ticket", WHOLE, shape))});
        for (auto& [key, _, mode] : selected.arrays) {
          const Val array = batch.turn && shader == batch.turn->variant && key == batch.turn->copy->name ? copy : get(key);
          if (auto at = launches.parts.at(selected.function).find(key)) {
            rt("store", NONE, {whole(*at), whole(4), spill(call("vg_base", WHOLE, {array}))});
            rt("store", NONE, {whole(*at + 4), whole(4), spill(call("vg_capacity", WHOLE, {array}))});
          }
          rt("bind", NONE, {array, code(ACCESS, mode), whole(selected.accesses[0].writesEach.has(key))});
          if (auto place = cubes.find(key)) rt("cube", NONE, {string((*place)->show())});
        }
        return whole(shader);
      };
      auto checked = [&] {
        const int reader = batch.fast.value_or(number);
        if (!batch.turn) return bind(reader);
        const Val held = rt("mark", WHOLE);
        const Val copy = turned(batch, n);
        const Val shader = b.choose(b.compare('u', NotEqual, copy, nothing),
                                    [&] { return bind(batch.turn->variant, copy); }, [&] { return bind(reader); });
        // The binding owns its view now. A later launch in this function may need to evict the cached copy.
        rt("release", NONE, {held, nothing});
        return shader;
      };
      Val safe = truth(true);
      if (batch.fast)
        for (Node test : p.plan[*batch.fast].tests) safe = b.op("and", safe, expr(test));
      const Val shader = batch.fast ? b.choose(safe, checked, [&] { return bind(number); }) : checked();
      for (Node target : drawnTargets(batch)) rt("edit", NONE, {expr(target), whole(-1)});
      for (auto& [key, _] : batch.resources) rt("bind_name", NONE, {string(key), get(resource(key))});
      if (!packet.ref.empty()) command = {packet, packet};
      Val work = n;
      if (auto window = launches.changes.find(batch.function)) {
        work = rt("work", WHOLE, {n});
        rt("store", NONE, {whole(window->at), whole(4), spill(rt("work", WHOLE, {zero}))});
        rt("store", NONE, {whole(window->at + 4), whole(4), spill(work)});
      }
      rt("launch", NONE, Vals{shader, work} + command + Vals{string(batch.function)} + shape);
      commit(batch);
    };
    if (loop->op == Reduce && count->args[0]->op == Partials)
      b.when(b.compare('s', Greater, capacity(count->args[0]->name), one), submit);
    else submit();
  }

  // The guard sees the same dimensions as the kernel, even when prepare
  // switches storage. Reuse only axes captured for this invocation.
  Table<Node, Node> captureAxes(Node loop) {
    Table<Node, Node> axes;
    for (auto& [name, length] : hiddenAxes(p, {loop})) {
      local(name, expr(length));
      if (length->op == Axis) axes[length] = make(Global, I32, {}, name);
    }
    return axes;
  }

  void dispatch(int number, const Batch& batch, const Function& fn) {
    Node loop = unfold(batch.loops.at(0)), count = loop->args[1];
    auto& access = batch.accesses.at(0);
    const Val site = origin(loop);
    // Equal lengths already cover every array that the index addresses.
    const bool direct = loop->op == Parallel && loop->name != "map";
    Node out = !direct && loop->op != Reduce ? loop->body.back()->args[0] : Node();
    std::vector<string_view> covered;
    if (direct && loop->args.size() == 2) covered = dispatchArrays(p, batch, loop);
    const auto axes = captureAxes(loop);
    const Vals shape = index(count);
    const Val n = rt("extent", WHOLE, shape + Vals{site});
    Table<Val> known;
    for (auto key : covered) {
      const Val length = known[key] = rt("length", WHOLE, {get(batch.origin(key))});
      rt("range", NONE, {n, length, zero, site});
    }
    for (Node size : loop->args.skip(2)) match(count, size, n, expr(size), site);
    checkOutput(batch, loop, nothing, n, site);
    if (out) rt("range", NONE, {n, capacity(batch.origin(out->name)), zero, site});
    conflicts(access, n, site);
    Vals outputs;
    for (auto& [key, _, mode] : batch.arrays)
      if (writes(mode) && !p.countOnly.has(key) && !batch.versions.has(key) && !batch.owners.has(key))
        outputs.push_back(get(key));
    for (size_t j = 0; j < outputs.size(); ++j)
      for (size_t i = 0; i < j; ++i)
        b.when(b.compare('u', Equal, outputs[j], outputs[i]), [&] {
          rt("conflict", NONE, {string("VG E0203  Array arguments have overlapping outputs"), site});
        });

    // A launch that fails its checks changes nothing.
    const bool temporaries = !batch.versions.empty() || !batch.owners.empty();
    const Val mark = temporaries ? rt("mark", WHOLE) : Val();
    prepare(batch, n, known, shape);
    auto checked = [&] { checkedBody(number, batch, fn, loop, n); };
    if (batch.schedule) {
      const Val safe = scheduleGuard(batch, axes, b.compare('s', Greater, n, zero));
      b.either(safe, [&] { rows(number, batch, fn, shape); }, checked);
    } else checked();
    if (out) rt("publish", NONE, {get(out->name), n});
    commit(batch);
    if (temporaries) rt("release", NONE, {mark, nothing});
  }

  Val scheduleGuard(const Batch& batch, const Table<Node, Node>& axes, Val safe) {
    for (Node test : batch.schedule->tests) safe = b.op("and", safe, expr(substitute(test, axes)));
    // A successor already has separate storage. In-place writes still
    // have to exclude a second parameter reading through the same handle.
    for (auto& [x, kind, mode] : batch.arrays) {
      if (!writes(mode) || batch.versions.has(x) || batch.owners.has(x)) continue;
      for (auto& [y, t, use] : batch.arrays)
        if (x != y && kind == t && reads(use))
          safe = b.op("and", safe, b.compare('u', NotEqual, get(x), get(y)));
    }
    return safe;
  }

  void checkedBody(int number, const Batch& batch, const Function& fn, Node loop, Val n) {
    if (batch.schedule) prepareOwners(batch);
    const auto scalars = captures(p, fn, loop);
    Vals actuals{ctx, n};
    if (launches.changes.has(batch.function)) {
      Val first = rt("work", WHOLE, {zero});
      actuals[1] = b.op("add", first, rt("work", WHOLE, {n}));
      actuals.push_back(first);
    }
    for (auto& [key, _, mode] : batch.arrays) {
      const Val handle = get(key);
      actuals.push_back(mode == "size" || p.countOnly.has(key) ? nothing : call("vg_address", POINTER, {handle, zero}));
      actuals.push_back(call("vg_address", POINTER, {handle, one}));
      actuals.push_back(call("vg_capacity", WHOLE, {handle}));
    }
    for (auto name : scalars) actuals.push_back(get(name));
    // The kernel has a state of its own, but shares the types and strings of the module.
    b.call(Generator(*this).body(number, loop, batch.arrays, scalars, actuals), actuals);
  }

  // Only a whole-array replacement with stable arguments can reuse the two
  // buffers. A shared snapshot, an alias or a failed proof keeps the CPU loop
  // and all its original dispatch boundaries.
  bool repeated(Node s) {
    if (s->body.size() != 1 || s->body[0]->op != Call || s->args[0]->op != Let) return false;
    Node invoke = s->body[0];
    auto fn = p.functions.find(invoke->name);
    if (!fn || !fn->entry() || fn->body.size() != 1 || !p.entering.get(invoke->name).empty()) return false;
    auto range = countedRange(s);
    if (!range || range->start || range->bound->type != I32 || !is(range->bound, Literal, Var) ||
        same(range->bound, range->index)) return false;
    for (Node arg : invoke->args)
      if (arg->op != Var || arg->type->name != "Array" || arg->type->rank != 2) return false;
    auto it = std::ranges::find(p.plan, invoke->name, &Batch::function);
    if (it == p.plan.end() || !it->schedule || !it->schedule->interior || it->versions.size() != 1 ||
        !it->owners.empty() || !it->accesses[0].conflicts.empty()) return false;
    const Batch& batch = *it;
    auto& [next, version] = batch.versions.rows.front();
    auto& [old, keep] = version;
    if (keep != false || !fn->writable.has(old) || !batch.accesses[0].writesEach.has(next) ||
        !std::ranges::any_of(batch.schedule->accesses, [&](auto& a) { return a.array->name == old; })) return false;
    for (auto& [key, kind, mode] : batch.arrays)
      if (key != next && (mode != "read" || !has(fn->params, var(kind, key)))) return false;
    if (contain(fn->body, Global)) return false;

    const Val steps = expr(range->bound);
    b.when(b.compare('s', Greater, steps, zero), [&] { region(s, batch, *fn, steps); });
    return true;
  }

  void region(Node s, const Batch& batch, const Function& fn, Val steps) {
    Node launch = batch.loops[0], invoke = s->body[0];
    auto& [next, version] = batch.versions.rows.front();
    auto old = version.first;
    const Vals args = exprs(invoke->args);
    auto outer = std::exchange(slots, {});
    for (size_t i = 0; i < args.size(); ++i) local(fn.params[i]->name, args[i]);
    const Val grid = get(old);
    Val safe = b.compare('s', Greater, steps, one);
    safe = b.op("and", safe, b.compare('s', Equal, call("vg_scratch", WHOLE, {grid}), one));
    const Val storage = call("vg_address", POINTER, {grid, zero});
    for (size_t i = 0; i < args.size(); ++i)
      if (fn.params[i]->name != old)
        safe = b.op("and", safe, b.compare('u', NotEqual, storage, call("vg_address", POINTER, {args[i], zero})));
    const auto axes = captureAxes(launch);
    b.either(scheduleGuard(batch, axes, safe), [&] {
      const Val mark = rt("mark", WHOLE);
      // Even step counts finish in the input buffer, without a commit.
      rt("edit", NONE, {grid, whole(-1)});
      local(next, rt("successor", POINTER, {grid, zero}));
      rows(int(&batch - p.plan.data()), batch, fn, index(launch->args[1]), steps);
      // After an even number of writes the result is already in the caller's buffer.
      b.when(b.cast("trunc", steps, I1), [&] { commit(batch); });
      // The batched path bypasses define(), including its writer notification.
      advanced(invoke->name, zero);
      rt("release", NONE, {mark, nothing});
    }, [&] {
      slots = std::move(outer);
      step(s);
    });
  }

  // The callback sees only plain values and element pointers. Its stack frame on
  // the caller stays alive until all slices have returned.
  void rows(int number, const Batch& batch, const Function& fn, const Vals& shape, Val steps = {}) {
    const Schedule& plan = *batch.schedule;
    const auto scalars = captures(p, fn, plan.loop);
    Set<> arrays, sizes;
    for (Node node : walk(plan.loop->body)) {
      if (is(node, Load, Store)) arrays.add(node->args[0]->name);
      if (node->op == Length) sizes.add(node->args[0]->name);
    }
    Vals fields{shape[1], shape[2]};
    for (auto key : arrays) fields.push_back(call("vg_address", POINTER, {get(key), zero}));
    for (auto key : sizes) fields.push_back(rt("length", WHOLE, {get(key)}));
    for (auto key : scalars) fields.push_back(get(key));
    std::string members;
    for (Val field : fields) members += join(members.empty() ? "" : ", ", field.kind);
    const Kind frame = text("{", members, "}");
    const Val context = entry.local(frame);
    for (size_t i = 0; i < fields.size(); ++i) b.store(fields[i], b.step(context, {zero, whole(i)}));

    const bool repeat = !steps.ref.empty();
    auto name = text(repeat ? "steps" : "rows", number, plan.swap ? ".swap" : "",
                     plan.reduction ? ".four" : plan.interior ? ".interior" : "");
    if (!module.known.contains(name)) {
      std::vector<Kind> params{POINTER, WHOLE, WHOLE};
      if (repeat) params.push_back(WHOLE);
      auto& worker = module.function(name, NONE, params, "internal");
      Generator{p, launches, module, strings, api, {}, types}.rowBody(worker, batch, frame, arrays, sizes, scalars);
    }
    const Val cost = plan.reduction ? expr(plan.reduction->args[1]->args[1]) : one;
    const Kind callback = repeat ? "void (i8*, i32, i32, i32)*" : "void (i8*, i32, i32)*";
    const Val worker{callback, module.known.at(name)->address().ref};
    rt(repeat ? "steps" : "rows", NONE, {shape[1 + plan.swap], shape[2 - plan.swap], repeat ? steps : cost,
                                        b.cast("bitcast", context, POINTER), worker});
  }

  void rowBody(Symbol& worker, const Batch& batch, Kind frame, const Set<>& arrays, const Set<>& sizes,
               const std::vector<string_view>& scalars) {
    kernel = stable = scheduled = true;
    entry = {&worker, &worker.block("entry")}, b = {&worker, &worker.block("body")};
    const Val ptr = b.cast("bitcast", worker.args[0], pointer(frame));
    int field = 0;
    auto take = [&] { return b.load(b.step(ptr, {zero, whole(field++)})); };
    const Val first = take(), second = take();
    for (auto key : arrays) slices[key][0] = take();
    for (auto key : sizes) lengths[key] = take();
    for (auto key : scalars) local(key, take());
    if (worker.args.size() == 4) {
      auto& [next, version] = batch.versions.rows.front();
      const Val odd = b.cast("trunc", worker.args[3], I1);
      const Val x = slices.at(version.first)[0], y = slices.at(next)[0];
      slices[version.first][0] = b.select(odd, y, x);
      slices[next][0] = b.select(odd, x, y);
    }
    slice(*batch.schedule, worker.args[1], worker.args[2], first, second);
    finish();
  }

  void interval(Val begin, Val end, int step, auto emit) {
    const Val cursor = entry.local(WHOLE);
    b.store(begin, cursor);
    loop([&] { return b.compare('s', Less, b.load(cursor), end); }, [&] {
      const Val at = b.load(cursor);
      emit(at);
      b.store(b.op("add", at, whole(step)), cursor);
    });
  }

  void slice(const Schedule& plan, Val begin, Val end, Val first, Val second) {
    const Val height = plan.swap ? second : first, width = plan.swap ? first : second;
    const Nodes axes = plan.loop->args[0]->args;
    interval(begin, end, 1, [&](Val row) {
      local(slotName(axes[plan.swap]), row);
      auto bind = [&](Val col) {
        local(slotName(axes[!plan.swap]), col);
        Val i = plan.swap ? col : row, j = plan.swap ? row : col;
        local(slotName(vg::lane()), b.op("add", b.op("mul", i, second), j));
      };
      auto point = [&](Val col) { bind(col), scope(plan.loop->body); };
      if (plan.reduction) {
        const Val full = b.op("and", width, whole(-4));
        interval(zero, full, 4, [&](Val col) { four(plan, col, bind); });
        interval(full, width, 1, point);
      } else if (plan.interior) {
        const Val last = b.op("sub", width, one);
        Val inside = b.op("and", b.compare('s', Greater, row, zero),
                          b.compare('s', Less, row, b.op("sub", height, one)));
        b.either(b.op("and", inside, b.compare('s', Greater, width, whole(2))), [&] {
          point(zero);
          interval(one, last, 1, [&](Val col) { bind(col), scope(plan.interior->body); });
          point(last);
        }, [&] { interval(zero, width, 1, point); });
      } else interval(zero, width, 1, point);
    });
  }

  // Four sets of locals and one induction variable. Each original update runs
  // once per iteration, including when the final store adds an old gradient.
  void four(const Schedule& plan, Val col, auto bind) {
    Node reduction = plan.reduction;
    const Nodes body = plan.loop->body;
    const auto at = std::ranges::find(body, reduction.at, &Node::at) - body.begin();
    const auto outer = slots;
    statement(reduction->args[0]);
    const auto shared = slots;
    std::array<Table<Val>, 4> lanes;
    for (int i = 0; i < 4; ++i) {
      slots = shared;
      bind(b.op("add", col, whole(i)));
      statements(body.first(at));
      lanes[i] = std::move(slots);
    }
    slots = shared;
    loop([&] { return condition(reduction->args[1]); }, [&] {
      for (auto& lane : lanes) {
        slots = lane;
        scope(reduction->body);
      }
      statement(reduction->args[2]);
    });
    for (auto& lane : lanes) {
      slots = std::move(lane);
      statements(body.skip(at + 1));
    }
    slots = outer;
  }

  Symbol& body(int number, Node loop, const auto& arrays, const std::vector<string_view>& scalars,
               const Vals& actuals) {
    std::vector<Kind> kinds;
    for (auto& v : actuals) kinds.push_back(v.kind);
    auto& fn = module.function(join("kernel", number), NONE, kinds, "internal");
    start(fn, true);
    // Only publish can change a live extent within a dispatch.
    stable = std::ranges::none_of(walk(loop), [](Node n) { return n->op == Publish; });
    lengths = {};
    const Val* arg = &fn.args[1];
    const Val n = *arg++;
    const Val firstLane = launches.changes.has(p.plan[number].function) ? *arg++ : zero;
    for (auto& [name, _, mode] : arrays) slices[name] = {arg[0], arg[1], arg[2]}, arg += 3;
    for (auto name : scalars) local(name, *arg++);

    const Val cursor = local(slotName(loop->args[0]), firstLane);
    const bool reduce = is(loop, Reduce, Scan);
    Node last = loop->body.empty() ? Node() : loop->body.back(), term = reduce ? last->args[2] : Node();
    Val total, output;
    if (reduce) {
      const Kind kind = type(term->type);
      total = entry.local(kind);
      b.store(null(kind), total);
      output = b.cast("bitcast", slices.at(last->args[0]->name)[0], pointer(kind));
    }
    this->loop([&] { return b.compare('u', Less, b.load(cursor), n); }, [&] {
      lane = b.load(cursor);
      if (reduce) {
        for (Node s : loop->body.drop(1)) statement(s);
        Val value = expr(term);
        const Val previous = b.load(total);
        if (loop->name == "max") {
          const Val first = b.compare('s', Equal, lane, zero),
                    greater = b.compare(value.kind == REAL ? 'o' : 's', Greater, value, previous);
          value = b.select(b.op("or", first, greater), value, previous);
        } else {
          value = b.op(value.kind == REAL ? "fadd" : "add", value, previous);
        }
        b.store(value, total);
        if (loop->op == Scan) b.store(value, b.step(output, {lane}));
      } else {
        scope(loop->body);
      }
      b.store(b.op("add", lane, one), cursor);
    });
    if (loop->op == Reduce) b.store(b.load(total), output);
    finish();
    return fn;
  }
};
}

std::string listing(const Program& program, const Launches& layout) {
  llvm::Module module;
  std::map<std::pair<bool, std::string>, Val> strings;
  const Interface api(program);
  Generator code{program, layout, module, strings, api};
  code.prepareTypes();
  code.host();
  const bool arguments = std::ranges::any_of(program.functions, [](auto& fn) {
    return among(fn.second.provided, "argumentCount", "argument");
  });
  auto table = [&](string_view name, const auto& names, auto address) {
    if (names.empty()) return string_view("null");
    std::string list;
    for (auto& key : names) list += join(list.empty() ? "" : ", ", "ptr ", address(key));
    return module.variable(name, "internal constant", {array("ptr", names.size()), text("[", list, "]")}).ref;
  };
  const auto imports = table("imports", api.imports, [&](auto& key) { return code.string(key).ref; });
  const auto exports = table("exports", api.exports, [&](auto key) { return code.function(key).address().ref; });
  // Descriptor in runtime/program.hpp. LLVM computes the global area size for the chosen target.
  const Val descriptor{"{i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i64, ptr, ptr, ptr, ptr}",
    text("{i32 ", VG_ABI, ", i32 ", sizeof(Descriptor), ", i32 ", int(program.target == "vulkan"),
         ", i32 ", int(arguments), ", i32 ", !graphics(program) ? 0 : interactive(program) ? 1 : 2,
         ", i32 8, i32 ", std::size(services), ", i32 ", api.imports.size(), ", i32 ", api.exports.size(),
         ", i32 ", int(!api.exports.empty()), ", i64 ptrtoint (ptr getelementptr (%Globals, ptr null, i32 1) to i64)",
         ", ptr ", code.string(signatures(program)).ref, ", ptr ", imports, ", ptr ", exports, ", ptr @vg_entry}")};
  module.variable("vg_program", "constant", descriptor);
  return join("; opt=2 reloc=pic codemodel=small\n", module.show(hostTriple(), hostLayout()));
}
}
