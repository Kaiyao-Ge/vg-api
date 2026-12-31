#include "spirv.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <set>

#include "access.hpp"
#include "collectives.hpp"
#include "instructions.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "vgtypes.hpp"

namespace vg {
namespace {
using Words = std::vector<uint32_t>;

constexpr std::pair<string_view, uint32_t> CODES[]{
    {"Name", 5}, {"String", 7}, {"Line", 8}, {"ExtInstImport", 11}, {"ExtInst", 12}, {"MemoryModel", 14},
    {"EntryPoint", 15}, {"ExecutionMode", 16}, {"Capability", 17}, {"TypeVoid", 19}, {"TypeBool", 20}, {"TypeInt", 21},
    {"TypeFloat", 22}, {"TypeVector", 23}, {"TypeMatrix", 24}, {"TypeImage", 25}, {"TypeSampler", 26},
    {"TypeSampledImage", 27}, {"TypeArray", 28}, {"TypeRuntimeArray", 29}, {"TypeStruct", 30}, {"TypePointer", 32},
    {"TypeFunction", 33}, {"ConstantTrue", 41}, {"ConstantFalse", 42}, {"Constant", 43}, {"ConstantComposite", 44},
    {"Function", 54}, {"FunctionParameter", 55}, {"FunctionEnd", 56}, {"FunctionCall", 57}, {"Variable", 59},
    {"Load", 61}, {"Store", 62}, {"AccessChain", 65}, {"ArrayLength", 68}, {"Decorate", 71}, {"MemberDecorate", 72},
    {"VectorShuffle", 79}, {"CompositeConstruct", 80}, {"CompositeExtract", 81}, {"Transpose", 84},
    {"SampledImage", 86}, {"ImageSampleImplicitLod", 87}, {"ImageSampleExplicitLod", 88}, {"ImageFetch", 95},
    {"ImageRead", 98}, {"ImageWrite", 99}, {"ConvertFToS", 110}, {"ConvertSToF", 111}, {"Bitcast", 124},
    {"SNegate", 126}, {"FNegate", 127}, {"IAdd", 128}, {"FAdd", 129}, {"ISub", 130}, {"FSub", 131}, {"IMul", 132},
    {"FMul", 133}, {"SDiv", 135}, {"FDiv", 136}, {"SMod", 139}, {"FMod", 141}, {"MatrixTimesVector", 145},
    {"Dot", 148}, {"LogicalOr", 166}, {"LogicalAnd", 167}, {"LogicalNot", 168}, {"Select", 169}, {"IEqual", 170},
    {"INotEqual", 171}, {"SGreaterThan", 173}, {"SGreaterThanEqual", 175}, {"ULessThan", 176}, {"SLessThan", 177},
    {"ULessThanEqual", 178}, {"SLessThanEqual", 179}, {"FOrdEqual", 180}, {"FUnordNotEqual", 183},
    {"FOrdLessThan", 184}, {"FOrdGreaterThan", 186}, {"FOrdLessThanEqual", 188}, {"FOrdGreaterThanEqual", 190},
    {"ShiftRightArithmetic", 195}, {"ShiftLeftLogical", 196}, {"BitwiseOr", 197}, {"BitwiseXor", 198},
    {"BitwiseAnd", 199}, {"Not", 200}, {"DPdx", 207}, {"DPdy", 208}, {"ControlBarrier", 224}, {"AtomicLoad", 227},
    {"AtomicCompareExchange", 230}, {"AtomicIAdd", 234}, {"Phi", 245}, {"LoopMerge", 246}, {"SelectionMerge", 247},
    {"Label", 248}, {"Branch", 249}, {"BranchConditional", 250}, {"Kill", 252}, {"Return", 253}, {"ReturnValue", 254},
    {"Unreachable", 255}, {"CopyLogical", 400}};

// A SPIR-V opcode, looked up by its name. A name that is a literal is checked at compile time.
struct Spv {
  uint32_t code;

  constexpr explicit Spv(string_view name)
      : code(std::ranges::find(CODES, name, &std::pair<string_view, uint32_t>::first)->second) {}
  consteval Spv(const char* name) : Spv(string_view(name)) {}
  bool terminator() const { return code >= 249 && code <= 255; }
  bool constant() const { return code >= 41 && code <= 44; }
};

struct Pair {
  Code op;
  Spv whole, real;
};
constexpr Pair BINARY[]{
    {Add, "IAdd", "FAdd"}, {Sub, "ISub", "FSub"}, {Mul, "IMul", "FMul"}, {Div, "SDiv", "FDiv"}, {Mod, "SMod", "FMod"},
    {Equal, "IEqual", "FOrdEqual"}, {NotEqual, "INotEqual", "FUnordNotEqual"},
    {Less, "SLessThan", "FOrdLessThan"}, {LessEqual, "SLessThanEqual", "FOrdLessThanEqual"},
    {Greater, "SGreaterThan", "FOrdGreaterThan"}, {GreaterEqual, "SGreaterThanEqual", "FOrdGreaterThanEqual"},
    {BitAnd, "BitwiseAnd", "BitwiseAnd"}, {BitOr, "BitwiseOr", "BitwiseOr"}, {BitXor, "BitwiseXor", "BitwiseXor"},
    {ShiftLeft, "ShiftLeftLogical", "ShiftLeftLogical"}, {ShiftRight, "ShiftRightArithmetic", "ShiftRightArithmetic"}};
const Pair* arithmetic(Code op) {
  auto found = std::ranges::find(BINARY, op, &Pair::op);
  return found == std::end(BINARY) ? nullptr : found;
}

constexpr uint32_t LOD = 2;  // The image operand of an explicit level.
constexpr string_view SAMPLERS[]{"sample", "tile", "nearest"};  // Bindings of set 1 in runtime/pipelines.hpp.
constexpr std::pair<string_view, uint32_t> INPUTS[]{
    {"gl_NumWorkGroups", 24}, {"gl_WorkGroupID", 26}, {"gl_LocalInvocationID", 27}, {"gl_GlobalInvocationID", 28}};
enum Decoration : uint32_t {
  BLOCK = 2, COLUMNS = 5, STRIDE = 6, COLUMN_STRIDE = 7, BUILTIN = 11, FLAT = 14, READONLY = 24, WRITEONLY = 25,
  LOCATION = 30, BINDING = 33, SET = 34, OFFSET = 35
};
constexpr uint32_t DECORATE = Spv("Decorate").code, MEMBER = Spv("MemberDecorate").code;
enum Model : uint32_t { VERTEX = 0, FRAGMENT = 4, COMPUTE = 5 };
constexpr TypeData unsignedType{"@uint"}, ivec3Type{"@ivec3"}, cubeType{"@cube"};  // No record can have such a name.
constexpr Type UINT = &unsignedType, IVEC3 = &ivec3Type, CUBE = &cubeType;
constexpr string_view ITERATION = "vgIteration", INTACT = "vgIntact";

int lanesOf(Type kind) { return kind == IVEC2 ? 2 : kind == IVEC3 ? 3 : width(kind); }

Words words(string_view text) {
  Words result(text.size() / 4 + 1);
  std::memcpy(result.data(), text.data(), text.size());
  return result;
}
void append(Words& to, const Words& from) { to.insert(to.end(), from.begin(), from.end()); }

Node builtin(string_view name, Type kind = I32) { return make(BuiltinVar, kind, {}, name); }
Node iteration() { return builtin(ITERATION); }
// True until a check fails, also in an earlier launch. A shader has this variable only if it contains a loop that may
// not terminate.
Node untroubled() { return builtin(INTACT, BOOL); }
Node binary(Code op, Node a, Node b) {
  return make(op, among(op, Less, LessEqual, Greater, GreaterEqual, Equal, NotEqual) ? BOOL : a->type, {a, b});
}
Node element(Node array, Node index) { return make(Load, array->type->element, {array, index}); }
Node real(int value) { return literal(F32, text(value, ".0")); }
Node let(Node target, Node value) { return make(Let, {target, value}); }
Node assign(Node target, Node value) { return make(Assign, {target, value}); }
Node store(Node array, Node index, Node value) { return make(Store, {array, index, value}); }
Node when(Node test, Nodes body) { return make(If, {test}, {}, body); }
Node output(size_t i, Type kind) { return builtin(i ? text("vgOutput", i) : "vgOutput", kind); }
Node pixelAxis(string_view axis) {
  return make(Cast, I32, {member(builtin("gl_FragCoord", VEC4), axis, {}, {})});
}

// A stable name for the storage that a node stands for.
string_view placeName(Node node) {
  return node->op == Input ? "vgVertex" : node->op == BuiltinVar ? node->name : text("v_", node->name);
}
// The cube view of an image with layers. It has a binding of its own.
Node faces(Node image) { return var(CUBE, text(image->name, ".cube")); }

// Folds a constant float or vector expression here, because drivers may round it differently. Returns std::nullopt if
// the expression is not constant or has no valid result.
std::optional<Value> folded(Node node, const Records& records) {
  if (varying(node, records)) return {};
  try {
    return constant(node, records);
  } catch (const NoValue&) {
    return {};
  }
}

// Returns the reciprocal of a constant divisor, so that a multiplication can replace the division. Returns std::nullopt
// if the divisor is not constant, or if a component is subnormal, because a device may flush it to zero.
std::optional<Value> reciprocal(Node divisor, const Records& records) {
  auto value = folded(make(Div, divisor->type, {real(1), divisor}), records);
  auto large = [](const Value& x) { return std::abs(x.number) >= 0x1p-126; };
  if (!value || !(value->parts.empty() ? large(*value) : std::ranges::all_of(value->parts, large))) return {};
  return value;
}

// Returns true if this side of a conditional can be evaluated without a branch, because it cannot fault and reads no
// array or image.
bool simple(Node node) {
  return std::ranges::all_of(walk(node), [](Node n) {
    return (arithmetic(n->op) || is(n, Not, BitNot, Literal, Var, Global, BuiltinVar, Member, Neg, Select, Cast,
                                    Construct, Intact)) &&
           !(n->type == I32 && is(n, Div, Mod, Cast, Construct));
  });
}

// A variable, its storage class and the subscripts inside it.
struct Spot {
  uint32_t variable;
  Storage storage;
  Words path = {};
  bool padded = false;  // The array element has an explicit tail in storage.
};
using Arm = std::function<uint32_t()>;
using Fragment = std::function<void()>;

// One shader. Types and constants exist once, in the order of first use.
struct Module {
  const Records& records;
  const Layouts& abi;
  std::pair<Node, Node> origin;  // The iteration and the row that a fault report stores.
  Model model;
  uint32_t bound = 1;
  std::map<Words, uint32_t> known = {};
  std::map<string_view, uint32_t> files = {};
  Words strings = {}, names = {}, globals = {}, functions = {}, interface = {};
  size_t namesAt = 0;
  Set<Words> marks = {};
  Table<uint32_t> calls = {}, samplers = {};
  Table<Spot> shared = {}, places = {};
  uint32_t breaks = 0, continues = 0;  // The labels of the enclosing loop.
  Set<> stored = {};
  std::set<uint32_t> capabilities{1}, matrices = {};  // `matrices`: types whose columns need a stride in memory.
  Words code = {}, locals = {};
  uint32_t block = 0, reporter = 0;
  const Site* site = nullptr;
  std::optional<std::tuple<string_view, int, int>> line = {};
  uint32_t extended = fresh();
  int group[2]{GROUP_SIZE, 1};

  uint32_t fresh() { return bound++; }

  static void put(Words& to, Spv op, const Words& operands) {
    to.push_back(uint32_t(operands.size() + 1) << 16 | op.code);
    append(to, operands);
  }

  uint32_t declare(Spv op, const Words& operands, const Words& tag = {}) {
    Words key{op.code, uint32_t(operands.size())};
    append(key, operands), append(key, tag);
    auto [found, added] = known.emplace(key, bound);
    if (added) {
      Words all = operands;
      all.insert(all.begin() + op.constant(), fresh());  // The type of a constant precedes the result.
      put(globals, op, all);
    }
    return found->second;
  }

  void mark(const Words& operands) { marks.add(operands); }

  void run(Spv op, const Words& operands) {
    if (site && line != std::tuple(site->file, site->line, site->column)) {
      line = {site->file, site->line, site->column};
      auto [file, added] = files.emplace(site->file, bound);
      if (added) {
        Words all{fresh()};
        append(all, words(site->file));
        put(strings, "String", all);
      }
      put(code, "Line", {file->second, uint32_t(site->line), uint32_t(site->column)});
    }
    put(code, op, operands);
    if (op.terminator()) block = 0;
  }

  uint32_t op(Spv op, uint32_t kind, const Words& operands) {
    const uint32_t name = fresh();
    return result(op, kind, name, operands);
  }
  uint32_t op(Spv op, Type kind, const Words& operands) {
    const uint32_t name = fresh();
    return result(op, type(kind), name, operands);
  }
  uint32_t result(Spv op, uint32_t kind, uint32_t name, const Words& operands) {
    Words all{kind, name};
    append(all, operands);
    run(op, all);
    return name;
  }

  void label(uint32_t name) {
    put(code, "Label", {name});
    block = name, line = {};
  }

  // The type of a record in a buffer has offset decorations. The type of a record value has none.
  uint32_t type(Type kind, bool stored = false) {
    if (kind == I32) return declare("TypeInt", {32, 1});
    if (kind == UINT) return declare("TypeInt", {32, 0});
    if (kind == F32) return declare("TypeFloat", {32});
    if (kind == BOOL) return declare("TypeBool", {});
    if (kind == VOID) return declare("TypeVoid", {});
    if (int size = lanesOf(kind)) return declare("TypeVector", {type(width(kind) ? F32 : I32), uint32_t(size)});
    if (kind == MAT4) return *matrices.insert(declare("TypeMatrix", {type(VEC4), 4})).first;
    if (kind == CUBE) return declare("TypeImage", {type(F32), 3, 0, 0, 0, 1, 0});
    if (kind->image()) return image(kind->rank);
    Words fields;
    for (auto& [_, t] : records.at(kind->name)) fields.push_back(type(t, stored));
    return structure(fields, stored ? abi.at(kind).offsets : std::vector<int>());
  }

  uint32_t structure(const Words& fields, const std::vector<int>& offsets, string_view name = "") {
    // Every block has a type of its own. NVIDIA loses writes to buffers that share one.
    Words tag(offsets.begin(), offsets.end());
    append(tag, words(name));
    const uint32_t kind = declare("TypeStruct", fields, tag);
    if (!name.empty()) mark({DECORATE, kind, BLOCK});
    for (uint32_t i = 0; i < offsets.size(); ++i) {
      mark({MEMBER, kind, i, OFFSET, uint32_t(offsets[i])});
      if (matrices.contains(fields[i])) mark({MEMBER, kind, i, COLUMNS}), mark({MEMBER, kind, i, COLUMN_STRIDE, 16});
    }
    return kind;
  }

  // The type of the attributes that a vertex shader passes to the fragment shader. Integers are not interpolated: a
  // fragment gets the value of the first vertex.
  uint32_t varyings(Type kind) {
    auto fields = records.find(kind->name);
    if (!fields || std::ranges::none_of(*fields, [](auto& f) { return f.second == I32; })) return type(kind);
    Words kinds;
    for (auto& [_, t] : *fields) kinds.push_back(type(t));
    const uint32_t name = declare("TypeStruct", kinds, {FLAT});
    mark({DECORATE, name, BLOCK});  // Mesa reads the marks of members only in a block.
    for (uint32_t i = 0; auto& [_, t] : *fields) {
      if (t == I32) mark({MEMBER, name, i, FLAT});
      ++i;
    }
    return name;
  }

  // The type of a 2D image, with layers if the rank is 3. `use` is 1 for sampling and 2 for storage.
  uint32_t image(int rank, uint32_t use = 1) { return declare("TypeImage", {type(F32), 1, 0, rank > 2, 0, use, 0}); }

  uint32_t constantOf(Type kind, const Value& value) {
    if (value.parts.empty())
      return declare("Constant", {type(kind), kind == F32 ? std::bit_cast<uint32_t>(float(value.number))
                                                          : uint32_t(int64_t(value.number))});
    Words parts{type(kind)};
    for (auto& x : value.parts) parts.push_back(constantOf(F32, x));
    return declare("ConstantComposite", parts);
  }
  uint32_t constantOf(Type kind, int64_t value) { return constantOf(kind, Value{double(value)}); }

  // A module variable of an already declared type.
  uint32_t variable(uint32_t kind, uint32_t storage, string_view label, const std::vector<Words>& decorations) {
    const uint32_t name = fresh(), pointer = declare("TypePointer", {storage, kind});
    put(globals, "Variable", {pointer, name, storage});
    called(name, label);
    for (auto& decoration : decorations) {
      Words all{DECORATE, name};
      append(all, decoration);
      mark(all);
    }
    interface.push_back(name);
    return name;
  }
  void called(uint32_t name, string_view label) {
    Words all{name};
    append(all, words(label));
    put(names, "Name", all);
  }

  // A module variable that every function finds by name.
  void share(string_view label, uint32_t kind, Storage storage, const std::vector<Words>& decorations = {}) {
    shared[label] = {variable(kind, storage, label, decorations), storage};
  }

  void buffer(string_view label, Type kind, int binding, string_view mode) {
    auto& layout = abi.at(kind);
    // A packed vec3 followed by a float can lower the native alignment of a translated record.
    // Make its trailing padding explicit so that field access and whole-record copies use the same stride.
    uint32_t padded = 0;
    if (auto fields = records.find(kind->name);
        fields && layout.offsets.back() + abi.at(fields->rows.back().second).size < layout.size &&
        std::ranges::any_of(*fields, [](auto& field) { return field.second == VEC3; })) {
      Words types;
      for (auto& [_, field] : *fields) types.push_back(type(field, true));
      auto offsets = layout.offsets;
      types.push_back(type(I32));
      offsets.push_back(layout.size - 4);
      padded = structure(types, offsets);
    }
    const uint32_t array = declare("TypeRuntimeArray", {padded ? padded : type(kind, true)});
    if (kind == MAT4) matrices.insert(array);
    mark({DECORATE, array, STRIDE, uint32_t(layout.align(layout.size))});
    std::vector<Words> decorations{{SET, 0}, {BINDING, uint32_t(binding)}};
    if (mode != "read_write") decorations.push_back({mode == "write" ? WRITEONLY : READONLY});
    const uint32_t name = variable(structure({array}, {0}, label), BUFFER, label, decorations);
    shared[label] = {name, BUFFER, {constantOf(I32, 0)}, padded != 0};
  }

  // A storage image is declared without a format. This needs capability 56 for writes and 55 for reads.
  void picture(string_view label, int binding, Type type = DEPTH, string_view mode = "read") {
    uint32_t kind = this->type(type);
    std::vector<Words> decorations{{SET, 0}, {BINDING, uint32_t(binding)}};
    if (mode != "read") {
      kind = image(2, 2);
      stored.add(label);
      capabilities.insert(56);
      if (mode == "write") decorations.push_back({WRITEONLY});
      else capabilities.insert(55);
    }
    share(label, kind, UNIFORM, decorations);
  }

  // The values of a launch, as push constants or as a buffer: globals, parameters, hidden axes and the ticket.
  void push(Storage storage, const std::vector<Field>& fields) {
    Words kinds;
    std::vector<int> offsets;
    for (auto& field : fields) kinds.push_back(type(field.type, true)), offsets.push_back(field.offset);
    std::vector<Words> decorations;
    if (storage == BUFFER) decorations = {{SET, 1}, {BINDING, std::size(SAMPLERS)}, {READONLY}};
    const uint32_t name = variable(structure(kinds, offsets, "Args"), storage, "Args", decorations);
    for (size_t i = 0; i < fields.size(); ++i) shared[fields[i].name] = {name, storage, {constantOf(I32, i)}};
  }

  uint32_t array(Type kind, int size) { return declare("TypeArray", {type(kind), constantOf(UINT, size)}); }

  uint32_t input(string_view name, uint32_t axis) {
    const uint32_t kind = declare("TypeVector", {type(UINT), 3});
    if (!shared.has(name))
      share(name, kind, INPUT, {{BUILTIN, std::ranges::find(INPUTS, name, [](auto& i) { return i.first; })->second}});
    const uint32_t all = op("Load", kind, {shared.at(name).variable});
    return op("Bitcast", I32, {op("CompositeExtract", UINT, {all, axis})});
  }

  uint32_t local(string_view label, uint32_t kind) {
    const uint32_t name = fresh(), pointer = declare("TypePointer", {FUNCTION, kind});
    put(locals, "Variable", {pointer, name, FUNCTION});
    called(name, label);
    places[label] = {name, FUNCTION};
    return name;
  }

  void let(Node target, uint32_t value) {
    const uint32_t name = local(placeName(target), type(target->type));
    run("Store", {name, value});
  }

  // Build one function while its caller is suspended.
  uint32_t function(string_view label, Type result, Nodes params, const Fragment& body) {
    auto outer = std::tuple(std::move(places), std::move(code), std::move(locals), block, site, line);
    places = shared, code = {}, locals = {}, site = nullptr;
    Words kinds, head;
    for (Node p : params) kinds.push_back(type(p->type));
    const uint32_t kind = type(result), name = fresh();
    Words signature{kind};
    append(signature, kinds);
    put(head, "Function", {kind, name, 0, declare("TypeFunction", signature)});
    called(name, label);
    const uint32_t first = bound;
    for (uint32_t k : kinds) put(head, "FunctionParameter", {k, fresh()});
    this->label(fresh());
    for (uint32_t i = 0; i < params.size(); ++i) let(params[i], first + i);
    body();
    if (block) run("Return", {});
    append(functions, head);
    functions.insert(functions.end(), code.begin(), code.begin() + 2);  // The label comes before the variables.
    append(functions, locals);
    functions.insert(functions.end(), code.begin() + 2, code.end());
    put(functions, "FunctionEnd", {});
    std::tie(places, code, locals, block, site, line) = std::move(outer);
    return name;
  }

  // Storage

  // Returns the storage that an expression names, or std::nullopt for any other expression.
  std::optional<Spot> locate(Node node) {
    if (node->op == Instance) node = element(node->args[0], builtin("gl_InstanceIndex"));
    if (node->op == Load && !node->args[0]->type->image()) {
      auto key = placeName(node->args[0]);
      Spot spot = places.at(key);
      uint32_t index = value(node->args[1]);
      if (auto base = places.find(text(key, ".base"))) index = op("IAdd", I32, {read(I32, *base), index});
      spot.path.push_back(index);
      return spot;
    }
    if (node->op == Member && (!width(node->args[0]->type) || node->name.size() == 1)) {
      auto spot = locate(node->args[0]);
      if (spot) spot->path.push_back(constantOf(I32, field(node)));
      return spot;
    }
    if (!is(node, Var, Global, BuiltinVar, Input)) return {};
    auto found = places.find(placeName(node));
    return found ? std::optional(*found) : std::nullopt;
  }

  int field(Node node) {
    Type kind = node->args[0]->type;
    if (kind == MAT4) return node->name[0] - '0';
    return width(kind) ? components(node->name)[0] : int(records.at(kind->name).index(node->name));
  }

  uint32_t pointer(uint32_t kind, const Spot& spot) {
    if (spot.path.empty()) return spot.variable;
    Words all{spot.variable};
    append(all, spot.path);
    return op("AccessChain", declare("TypePointer", {spot.storage, kind}), all);
  }

  Spot memberOf(Spot spot, uint32_t field) {
    spot.path.push_back(constantOf(I32, field));
    return spot;
  }

  uint32_t read(Type kind, const Spot& spot) {
    if (spot.padded && spot.path.size() == 2) {
      Words parts;
      for (auto& [_, field] : records.at(kind->name))
        parts.push_back(read(field, memberOf(spot, uint32_t(parts.size()))));
      return op("CompositeConstruct", kind, parts);
    }
    const bool stored = among(spot.storage, BUFFER, PUSH);
    const uint32_t form = type(kind, stored), from = pointer(form, spot), value = op("Load", form, {from});
    return stored && records.has(kind->name) ? op("CopyLogical", kind, {value}) : value;
  }

  // Locate the target once, then evaluate the value. A swizzle writes only the components that it names.
  void write(Node target, Node node) {
    std::vector<int> lanes;
    if (target->op == Member && width(target->args[0]->type))
      lanes = components(target->name), target = target->args[0];
    Type kind = target->type;
    const Spot spot = locate(target).value();
    uint32_t value = this->value(node);
    for (uint32_t i = 0; i < lanes.size(); ++i) {
      const uint32_t part = lanes.size() > 1 ? op("CompositeExtract", F32, {value, i}) : value;
      Spot slot = spot;
      slot.path.push_back(constantOf(I32, lanes[i]));
      run("Store", {pointer(type(F32), slot), part});
    }
    if (!lanes.empty()) return;
    if (spot.padded && spot.path.size() == 2) {
      for (uint32_t i = 0; auto& [_, field] : records.at(kind->name)) {
        const auto part = op("CompositeExtract", field, {value, i});
        run("Store", {pointer(type(field), memberOf(spot, i++)), part});
      }
      return;
    }
    const uint32_t form = spot.storage == OUTPUT ? varyings(kind) : type(kind, spot.storage == BUFFER);
    if (form != type(kind) && records.has(kind->name)) value = op("CopyLogical", form, {value});
    run("Store", {pointer(form, spot), value});
  }

  // Read a pixel, or write `texel` if it is given. In the shader a pixel always has four components.
  uint32_t pixel(Node array, Node index, Node texel = {}) {
    auto name = placeName(array);
    const bool stored = this->stored.has(name);
    const uint32_t kind = stored ? image(2, 2) : type(array->type),
                   source = op("Load", kind, {places.at(name).variable});
    Words at;
    auto subscripts = axes(index);
    for (size_t i = subscripts.size(); i--;) at.push_back(value(subscripts[i]));
    const uint32_t place = op("CompositeConstruct", array->type->rank > 2 ? IVEC3 : IVEC2, at);
    if (texel) {
      Words value{this->value(texel)};
      if (int size = std::max(width(array->type->element), 1); size < 4) {
        value.resize(5 - size, constantOf(F32, 0));
        value = {op("CompositeConstruct", VEC4, value)};
      }
      run("ImageWrite", {source, place, value[0]});
      return 0;
    }
    return shorten(stored ? op("ImageRead", VEC4, {source, place})
                          : op("ImageFetch", VEC4, {source, place, LOD, constantOf(I32, 0)}), array->type->element);
  }

  uint32_t shorten(uint32_t value, Type kind) {
    if (kind == F32) return op("CompositeExtract", F32, {value, 0});
    return kind == VEC4 ? value : op("VectorShuffle", VEC2, {value, value, 0, 1});
  }

  // Expressions

  Words valuesOf(Nodes nodes) {
    Words result;
    for (Node n : nodes) result.push_back(value(n));
    return result;
  }

  uint32_t value(Node node) {
    const Code op = node->op;
    const Type kind = node->type;
    std::vector<Node> args(node->args.begin(), node->args.end());
    auto next = [&] { return value(binary(Add, iteration(), number(1))); };
    if (op == Word) return value(element(args[0], binary(Sub, make(Length, I32, args), number(1))));
    if (among(op, DeviceLength, Indirect)) return value(element(args[0], number(3)));
    if (op == BuiltinVar) {
      const bool second = node->name.ends_with(".y");
      auto name = node->name.substr(0, node->name.size() - 2 * second);
      if (std::ranges::any_of(INPUTS, [&](auto& i) { return i.first == name; })) return input(name, second);
    }
    if (op == Load && args[0]->type->image()) return pixel(args[0], args[1]);
    if (op == Sample) return sample(node);
    if (auto spot = locate(node)) return read(kind, *spot);
    if (kind == F32 || width(kind))
      if (auto known = folded(node, records)) return constantOf(kind, *known);
    if (op == Literal && kind == BOOL)
      return node->name == "true" ? declare("ConstantTrue", {type(kind)}) : declare("ConstantFalse", {type(kind)});
    if (op == Literal) return constantOf(kind, Value{parsed(node->name)});
    if (op == Length) {
      auto key = placeName(args[0]);
      if (auto count = places.find(text(key, ".count"))) return read(I32, *count);
      return this->op("Bitcast", I32, {this->op("ArrayLength", UINT, {places.at(key).variable, 0})});
    }
    if (op == Sequence) {
      for (Node s : node->body) statement(s);
      return value(args[0]);
    }
    if (op == Select) {
      const uint32_t test = value(args[0]);
      if (simple(args[1]) && simple(args[2])) return this->op("Select", kind, {test, value(args[1]), value(args[2])});
      return branch(test, [&] { return value(args[1]); }, [&] { return value(args[2]); }, kind);
    }
    if (among(op, Valid, Claim, CheckedCount)) return checked(node);
    if (op == Intact) return value(untroubled());
    if (op == Reserve) {
      const Spot spot = *locate(element(args[0], args[1]));
      return exchange(spot, next());
    }
    if (op == Owned) {
      const uint32_t whole = type(I32), slot = pointer(whole, *locate(element(args[0], args[1]))),
                     zero = constantOf(I32, 0),
                     owner = this->op("AtomicIAdd", I32, {slot, constantOf(UINT, 1), constantOf(UINT, 0), zero});
      return this->op("IEqual", BOOL, {owner, next()});
    }
    if (op == Range) {
      Node total = args[0];
      for (Node n : Nodes(args).skip(1)) total = binary(Mul, total, n);
      return value(total);
    }
    auto pair = arithmetic(op);
    if (pair && width(kind))
      for (Node& a : args)
        if (a->type != kind) a = make(Construct, kind, {a});
    if (op == Div && kind != I32)
      if (auto factor = reciprocal(args[1], records)) {
        const uint32_t x = value(args[0]);
        return this->op("FMul", kind, {x, constantOf(kind, *factor)});
      }
    const Words values = valuesOf(args);
    const Type first = args.empty() ? nullptr : args[0]->type;
    if (op == Neg) return kind == I32 ? this->op("SNegate", kind, values) : this->op("FNegate", kind, values);
    if (op == Not) return this->op("LogicalNot", kind, values);
    if (op == BitNot) return this->op("Not", kind, values);
    if (op == Member && width(first) && node->name.size() > 1) {
      Words all{values[0], values[0]};
      for (int i : components(node->name)) all.push_back(i);
      return this->op("VectorShuffle", kind, all);
    }
    if (op == Member) return this->op("CompositeExtract", kind, {values[0], uint32_t(field(node))});
    if (op == Mod && node->name.empty()) {
      // Vulkan leaves SRem and SMod undefined for negative operands.
      const uint32_t multiple = this->op("IMul", kind, {values[1], this->op("SDiv", kind, values)});
      return this->op("ISub", kind, {values[0], multiple});
    }
    if (pair) return this->op(first == I32 ? pair->whole : pair->real, kind, values);
    if (among(op, Cast, Construct)) return construct(kind, values, args);
    Words all;
    if (op == Call) {
      all = {calls.at(node->name)};
      append(all, values);
      return this->op("FunctionCall", kind, all);
    }
    auto entry = op == Builtin ? instruction(node) : nullptr;
    if (!entry) throw std::runtime_error(join("No SPIR-V for ", dump(node)));
    if (!entry->spirv.empty()) return this->op(Spv(entry->spirv), kind, values);
    all = {extended, uint32_t(entry->number)};
    append(all, values);
    return this->op("ExtInst", kind, all);
  }

  // Without an explicit mip level, a fragment shader selects it from derivatives. Other shaders use mip level 0.
  uint32_t sample(Node node) {
    Node image = node->args[0];
    uint32_t at = value(node->args[1]);
    if (image->op == Layer) {
      const uint32_t layer = op("ConvertSToF", F32, {value(image->args[1])});
      at = op("CompositeConstruct", VEC3, {at, layer});
      image = image->args[0];
    }
    if (node->name == "cube") image = faces(image);
    string_view name = image->type == DEPTH ? "nearest" : node->name == "tile" ? "tile" : "sample";
    Words level = valuesOf(node->args.skip(2));
    if (level.empty() && model != FRAGMENT) level = {constantOf(F32, 0)};
    if (!samplers.has(name)) {
      const uint32_t binding = uint32_t(std::ranges::find(SAMPLERS, name) - SAMPLERS);
      samplers[name] = variable(declare("TypeSampler", {}), UNIFORM, name, {{SET, 1}, {BINDING, binding}});
    }
    const uint32_t texels = op("Load", image->type, {places.at(placeName(image)).variable}),
                   sampler = op("Load", declare("TypeSampler", {}), {samplers.at(name)}),
                   source = op("SampledImage", declare("TypeSampledImage", {type(image->type)}), {texels, sampler});
    return shorten(level.empty() ? op("ImageSampleImplicitLod", VEC4, {source, at})
                                 : op("ImageSampleExplicitLod", VEC4, {source, at, LOD, level[0]}), node->type);
  }

  // A struct has one field for each image. A single color without alpha is opaque.
  void outputs(Node value, Nodes selected) {
    auto fields = records.find(value->type->name);
    if (!fields) {
      if (value->type == VEC3) value = make(Construct, VEC4, {value, literal(F32, "1.0")});
      return write(output(0, value->type), value);
    }
    const uint32_t whole = this->value(value);
    uint32_t field = 0, i = 0;
    for (auto& [_, kind] : *fields) {
      const auto index = field++;
      if (!selected.empty() && (i == selected.size() || integer(selected[i]) != index)) continue;
      uint32_t part = op("CompositeExtract", kind, {whole, index});
      if (kind == VEC3) part = op("CompositeConstruct", VEC4, {part, constantOf(F32, 1)});
      run("Store", {places.at(output(i++, kind)->name).variable, part});
    }
  }

  uint32_t construct(Type kind, Words values, Nodes args) {
    if (records.has(kind->name)) return op("CompositeConstruct", kind, values);
    const bool whole = among(kind, I32, IVEC2);
    const Type lane = whole ? I32 : F32;
    for (size_t i = 0; i < values.size(); ++i) {
      const Type source = args[i]->type, target = among(source, I32, F32) ? lane : whole ? IVEC2 : VEC2;
      if (source == BOOL) values[i] = op("Select", lane, {values[i], constantOf(lane, 1), constantOf(lane, 0)});
      else if (among(source, I32, IVEC2) != whole)
        values[i] = whole ? op("ConvertFToS", target, {values[i]}) : op("ConvertSToF", target, {values[i]});
    }
    if (values.size() == 1) {
      if (lanesOf(args[0]->type) || !lanesOf(kind)) return values[0];
      values.resize(lanesOf(kind), values[0]);
    }
    return op("CompositeConstruct", kind, values);
  }

  // Atomically store a value if the slot holds zero. Returns the old value in either case.
  uint32_t exchange(const Spot& spot, uint32_t value) {
    const uint32_t once = constantOf(UINT, 1), relaxed = constantOf(UINT, 0), slot = pointer(type(I32), spot);
    return op("AtomicCompareExchange", I32, {slot, once, relaxed, relaxed, value, constantOf(I32, 0)});
  }

  uint32_t checked(Node node) {
    Node fault = node->args[0];
    Nodes args = node->args.skip(1);
    if (node->op == Valid) {
      const Words i = valuesOf(axes(args[0])), n = valuesOf(axes(args[1]));
      Words tests;
      for (size_t k = 0; k < std::min(i.size(), n.size()); ++k) tests.push_back(op("ULessThan", BOOL, {i[k], n[k]}));
      uint32_t inside = tests[0];
      for (size_t k = 1; k < tests.size(); ++k) inside = op("LogicalAnd", BOOL, {inside, tests[k]});
      return report(inside, fault, 1, node->name, i, n);
    }
    if (node->op == Claim) {
      const uint32_t old = value(args[0]);
      const Words i = valuesOf(axes(args[1]));
      const uint32_t free = op("IEqual", BOOL, {old, constantOf(I32, 0)}),
                     mine = op("IEqual", BOOL, {old, value(binary(Add, iteration(), number(1)))}),
                     other = op("ISub", I32, {old, constantOf(I32, 1)});
      return report(op("LogicalOr", BOOL, {free, mine}), fault, 3, node->name, i, {other});
    }
    // Check a count against the limit of the device, or against another length that must be equal.
    const bool two = args.size() > 1;
    const uint32_t n = value(args[0]), limit = value(two ? args[1] : element(fault, number(1))),
                   test = two ? op("IEqual", BOOL, {n, limit}) : op("ULessThanEqual", BOOL, {n, limit}),
                   fits = report(test, fault, two ? 4 : 2, node->name, {n}, {limit});
    return op("Select", I32, {fits, n, constantOf(I32, 0)});
  }

  // Returns true in the shader if the fault record is still empty. An earlier launch or stage may have filled it.
  uint32_t untouched(Node fault) {
    const uint32_t whole = type(I32), place = pointer(whole, *locate(element(fault, number(0)))),
                   kind = op("AtomicLoad", I32, {place, constantOf(UINT, 1), constantOf(UINT, 0)});
    return op("IEqual", BOOL, {kind, constantOf(I32, 0)});
  }

  // Only the first failure fills the record, in the order that Frames::check reads.
  // After a failure the iteration leaves the innermost loop or continues with zeros. If the shader has INTACT, later
  // failures of the same invocation no longer access the shared buffer.
  uint32_t report(uint32_t test, Node fault, int kind, string_view site, Words i, Words n) {
    std::vector<Node> params;
    for (auto name : {"kind", "site", "i0", "n0", "i1", "i2", "n1", "n2", "rank"}) params.push_back(var(I32, name));

    auto fill = [&]() -> uint32_t {
      std::vector<Node> row{params[1], params[2], params[3], origin.first, builtin("vgTicket"), origin.second};
      row.insert(row.end(), params.begin() + 4, params.end());
      for (size_t k = 0; k < row.size(); ++k) write(element(fault, number(k + 2)), row[k]);
      return 0;
    };
    auto body = [&] {
      const Spot spot = *locate(element(fault, number(0)));
      // Once the record is filled, other failing invocations only read it. Many atomic exchanges in a row can exceed
      // the watchdog timeout of the driver.
      branch(untouched(fault), [&]() -> uint32_t {
        const uint32_t old = exchange(spot, value(params[0]));
        return branch(op("IEqual", BOOL, {old, constantOf(I32, 0)}), fill);
      });
    };
    auto once = [&]() -> uint32_t {
      write(untroubled(), literal(BOOL, "false"));
      body();
      return 0;
    };
    auto call = [&]() -> uint32_t {
      const uint32_t rank = uint32_t(i.size()), zero = constantOf(I32, 0);
      i.resize(3, zero), n.resize(3, zero);
      const uint32_t number = constantOf(I32, kind), where = constantOf(I32, int64_t(parsed(site)));
      op("FunctionCall", VOID, {reporter, number, where, i[0], n[0], i[1], i[2], n[1], n[2], constantOf(I32, rank)});
      // Leave the loop directly. The compiler of the driver then knows that nothing follows and generates faster code.
      if (breaks) run("Branch", {breaks});
      return 0;
    };
    if (!reporter)
      reporter = function("vgReport", VOID, params, [&] {
        if (shared.has(INTACT)) branch(value(untroubled()), once);
        else body();
      });
    branch(test, {}, call);
    return test;
  }

  // Statements

  uint32_t branch(uint32_t test, const Arm& then, const Arm& otherwise = {}, Type kind = VOID) {
    // No OpPhi for a record: the compiler of the NVIDIA driver crashes on one together with x - m*(x/m).
    const uint32_t record = records.has(kind->name) ? local("vgChoice", type(kind)) : 0, end = fresh(),
                   yes = then ? fresh() : end, no = otherwise ? fresh() : end;
    run("SelectionMerge", {end, 0});
    run("BranchConditional", {test, yes, no});
    Words values;
    bool reached = !(then && otherwise);
    for (auto [label, arm] : {std::pair(yes, &then), std::pair(no, &otherwise)}) {
      if (!*arm) continue;
      this->label(label);
      const uint32_t value = (*arm)();
      values.insert(values.end(), {value, block});
      if (!block) continue;
      if (record) run("Store", {record, value});
      run("Branch", {end});
      reached = true;
    }
    label(end);
    if (!reached) run("Unreachable", {});
    if (record) return op("Load", kind, {record});
    return kind == VOID ? 0 : op("Phi", kind, values);
  }

  uint32_t region(Nodes body) {
    auto outer = places;
    for (Node s : body)
      if (block) statement(s);  // Skip statements after a return, break, continue or discard.
    places = std::move(outer);
    return 0;
  }

  void statement(Node node) {
    Nodes args = node->args;
    if (node->site) site = node->site;
    switch (node->op) {
      case Let: return let(args[0], value(args[1]));
      case Assign: return write(args[0], args[1]);
      case Store: {
        if (args[0]->type->image()) return void(pixel(args[0], args[1], args[2]));
        Node target = element(args[0], args[1]);
        for (auto field : split(node->name, '.')) target = member(target, field, records, {});
        return write(target, args[2]);
      }
      case Merge: {
        const uint32_t whole = type(I32), slot = pointer(whole, *locate(element(args[0], args[1]))),
                       once = constantOf(UINT, 1), relaxed = constantOf(UINT, 0);
        op("AtomicIAdd", I32, {slot, once, relaxed, value(args[2])});
        return;
      }
      case Publish: {
        Node n = args.back();
        Node full = binary(Div, binary(Sub, n, number(1)), number(GROUP_SIZE));
        Node groups = make(Select, I32, {binary(Equal, n, number(0)), number(0), binary(Add, number(1), full)});
        for (Node packet : args.drop(1))
          for (int i = 0; Node v : {groups, number(1), number(1), n}) write(element(packet, number(i++)), v);
        return;
      }
      case If: {
        auto [yes, no] = branches(node);
        const uint32_t test = value(args[0]);
        branch(test, [&] { return region(yes); }, no.empty() ? Arm() : [&] { return region(no); });
        return;
      }
      case For: case While: return loop(node);
      case Block: return void(region(node->body));
      case Break: return run("Branch", {breaks});
      case Continue: return run("Branch", {continues});
      case Return: return args.empty() ? run("Return", {}) : run("ReturnValue", {value(args[0])});
      case Emit: return args.empty() ? void() : outputs(args[0], args.skip(1));  // A draw into depth has no color.
      case Discard: return run("Kill", {});
      case Barrier: {
        const uint32_t group = constantOf(UINT, 2);
        return run("ControlBarrier", {group, group, constantOf(UINT, 0x108)});  // Acquire, release and group memory.
      }
      default: value(node);
    }
  }

  void loop(Node node) {
    auto outer = places;
    const bool counted = node->op == For;
    Node test = node->args[counted], step = counted ? node->args[2] : Node();
    if (counted) statement(node->args[0]);
    const uint32_t head = fresh(), check = fresh(), body = fresh(), again = fresh(), end = fresh();
    const auto outside = std::pair(breaks, continues);
    breaks = end, continues = again;
    run("Branch", {head});
    label(head);
    run("LoopMerge", {end, again, 0});
    run("Branch", {check});
    label(check);
    run("BranchConditional", {value(test), body, end});
    label(body);
    if (step) region(stepFirst(node->body, step));
    else region(node->body);
    if (step && block) statement(step);
    if (block) run("Branch", {again});
    label(again);
    run("Branch", {head});
    label(end);
    std::tie(breaks, continues) = outside, places = std::move(outer);
  }

  // Add the entry point, after the helpers that its statements call.
  std::string finish(const Program& program, Nodes roots, const Fragment& body) {
    auto helpers = vg::helpers(program, roots);
    std::vector<Node> parts(roots.begin(), roots.end());
    for (auto& [_, fn] : helpers) parts.insert(parts.end(), fn.body.begin(), fn.body.end());
    auto nodes = walk(parts);
    auto intact = std::ranges::find_if(nodes, [](Node n) { return n->op == Intact; });
    if (intact != nodes.end()) share(INTACT, type(BOOL), PRIVATE);
    // Drivers may translate OpName into a function name. Keep it out of namespaces such as metal::level.
    for (auto& [name, fn] : helpers)
      calls[name] = function(text("vg_fn_", name), fn.result, fn.params, [&] { region(fn.body); });
    const uint32_t main = function("main", VOID, {}, [&] {
      if (intact != nodes.end()) run("Store", {shared.at(INTACT).variable, untouched((*intact)->args[0])});
      body();
    });
    Words result{0x07230203, 0x00010500, 0, bound, 0};
    for (uint32_t n : capabilities) put(result, "Capability", {n});
    Words library{extended}, entry{model, main};
    append(library, words("GLSL.std.450")), append(entry, words("main")), append(entry, interface);
    put(result, "ExtInstImport", library);
    put(result, "MemoryModel", {0, 1});
    put(result, "EntryPoint", entry);
    if (model == COMPUTE) put(result, "ExecutionMode", {main, 17, uint32_t(group[0]), uint32_t(group[1]), 1});
    if (model == FRAGMENT) {
      put(result, "ExecutionMode", {main, 7});  // The origin is the upper left corner.
      // Declare DepthReplacing if the shader writes the depth. Otherwise, without discard, force early fragment tests,
      // so that hidden pixels are not shaded although a fault report writes memory.
      if (shared.has("gl_FragDepth")) put(result, "ExecutionMode", {main, 12});
      else if (std::ranges::none_of(walk(roots), [](Node n) { return n->op == Discard; }))
        put(result, "ExecutionMode", {main, 9});
    }
    append(result, strings);
    namesAt = result.size();
    append(result, names);
    for (auto& mark : marks) {
      result.push_back(uint32_t(mark.size()) << 16 | mark[0]);
      result.insert(result.end(), mark.begin() + 1, mark.end());
    }
    append(result, globals), append(result, functions);
    return {reinterpret_cast<const char*>(result.data()), 4 * result.size()};
  }
};

// Each invocation combines every n-th element, where n is the number of invocations in the dispatch. Then each step
// halves the number of active invocations in the workgroup, until invocation 0 holds the result of the workgroup.
std::vector<Node> reduction(Node loop, Node shared) {
  Node index = loop->args[0], count = loop->args[1], last = loop->body.back();
  Node to = last->args[0], group = last->args[1], value = last->args[2];
  const Type kind = value->type;
  Node lane = builtin("lane"), acc = builtin("acc", kind), step = builtin("step");
  Node identity = literal(kind, loop->name == "sum" ? "0" : kind == I32 ? "-2147483648" : "-1e999");
  auto combine = [&](Node x, Node y) {
    return loop->name == "sum" ? binary(Add, x, y) : make(Builtin, kind, {x, y}, "max");
  };
  // Invocations without an element contribute the identity and still reach every workgroup barrier.
  Node stride = binary(Mul, builtin("gl_NumWorkGroups"), number(GROUP_SIZE));
  Node merge = store(shared, lane, combine(element(shared, lane), element(shared, binary(Add, lane, step))));
  auto body = Nodes{assign(iteration(), index)} + loop->body.drop(1) + Nodes{assign(acc, combine(acc, value))};
  return {let(lane, builtin("gl_LocalInvocationID")), let(group, builtin("gl_WorkGroupID")), let(acc, identity),
          make(For, {let(index, builtin("gl_GlobalInvocationID")), binary(Less, index, count),
                     assign(index, binary(Add, index, stride))}, {}, body),
          store(shared, lane, acc), make(Barrier, VOID),
          make(For, {let(step, number(GROUP_SIZE / 2)), binary(Greater, step, number(0)),
                     assign(step, binary(Div, step, number(2)))}, {},
               {when(binary(Less, lane, step), {merge}), make(Barrier, VOID)}),
          when(binary(Equal, lane, number(0)), {store(to, group, element(shared, number(0)))})};
}

// Computes the prefix sums of one block, which is one workgroup. The window of each invocation ends at its own element.
// Each step doubles the maximum size of the window, which stops at the start of the block.
std::vector<Node> scan(Node loop, Node shared) {
  Node index = loop->args[0], count = loop->args[1], to = loop->body.back()->args[0],
       value = loop->body.back()->args[2];
  const Type kind = value->type;
  Node lane = builtin("lane"), size = builtin("size"), step = builtin("step");
  Node item = builtin("item", kind), delta = builtin("delta", kind), zero = literal(kind, "0");
  Node before = make(Select, kind, {binary(GreaterEqual, lane, step), element(shared, binary(Sub, lane, step)), zero});
  Node live = binary(Less, index, size);
  auto body = Nodes{assign(iteration(), index)} + loop->body.drop(1) + Nodes{assign(item, value)};
  return {let(lane, builtin("gl_LocalInvocationID")), let(size, count), let(index, builtin("gl_GlobalInvocationID")),
          let(item, zero), when(live, body), store(shared, lane, item), make(Barrier, VOID),
          make(For, {let(step, number(1)), binary(Less, step, number(GROUP_SIZE)),
                     assign(step, binary(Mul, step, number(2)))}, {},
               {let(delta, before), make(Barrier, VOID), store(shared, lane, binary(Add, element(shared, lane), delta)),
                make(Barrier, VOID)}),
          when(live, {store(to, index, element(shared, lane))})};
}

// Returns the index and the bound of a loop that prefetch() can change: it runs over a whole read-only array of small
// records, reads the element more than once, and has only simple assignments. Otherwise returns std::nullopt.
std::optional<CountedRange> prefetchBounds(Node loop, const Access& access, const Records& records,
                                           const Layouts& abi) {
  if (loop->op != For || loop->args[0]->op != Let) return {};
  auto bounds = countedRange(loop);
  if (!bounds || bounds->bound->op != Length || bounds->start) return {};
  Node array = bounds->bound->args[0];
  const Type kind = array->type->element;
  auto use = access.uses.find(array->name);
  if (!records.has(kind->name) || abi.at(kind).size > 32 || !use || *use != "read") return {};
  Node item = element(array, bounds->index);
  auto nodes = walk(loop->body);
  if (std::ranges::count_if(nodes, [&](Node n) { return same(n, item); }) < 2 ||
      std::ranges::any_of(loop->body, [](Node s) { return !is(s, Let, Assign); }) ||
      std::ranges::any_of(nodes, [](Node n) { return is(n, Call, Valid, Select, Store); }))
    return {};
  return bounds;
}

// Load the records in chunks, so that the independent loads overlap. The original loop handles the remaining elements.
Node prefetch(Module& module, Node loop, const CountedRange& bounds) {
  constexpr int WIDTH = 8;  // At most 256 bytes per invocation.
  Node index = bounds.index, bound = bounds.bound, array = bound->args[0];
  const Type kind = array->type->element;
  Node base = builtin("vgBase"), k = builtin("vgK"), chunk = builtin("vgChunk", arrayOf(kind)), size = number(WIDTH);
  module.local("vgChunk", module.array(kind, WIDTH));
  Table<Node, Node> bindings;
  bindings[element(array, index)] = element(chunk, k);
  auto body = each(loop->body, [&](Node s) { return substitute(s, bindings); });
  auto forEach = [&](Nodes body) {
    return make(For, {let(k, number(0)), binary(Less, k, size), assign(k, binary(Add, k, number(1)))}, {}, body);
  };
  Node fill = store(chunk, k, element(array, binary(Add, base, k)));
  return make(vg::Block, {}, {}, {
      let(base, number(0)),
      make(While, {binary(LessEqual, base, binary(Sub, bound, size))}, {},
           {forEach({fill}), forEach(Nodes{let(index, binary(Add, base, k))} + body),
            assign(base, binary(Add, base, size))}),
      make(For, {let(index, base), binary(Less, index, bound), assign(index, binary(Add, index, number(1)))}, {},
           loop->body)});
}

Module shader(const Program& program, Model model, const Interface& interface, const Layouts& abi,
              std::pair<Node, Node> origin) {
  Module module{program.records, abi, origin, model};
  auto& [rows, storage, fields, images] = interface;
  for (auto& row : rows)
    if (auto label = text("v_", row.name); row.type->image()) module.picture(label, row.number, row.type, row.mode);
    else module.buffer(label, row.type->element, row.number, row.mode);
  for (auto& [name, binding] : images)
    if (name[0] == '#')
      module.picture(text("v_", rows.at(size_t(parsed(name.substr(1)))).name, ".cube"), binding, CUBE);
    else module.picture(text("v_", name), binding);
  if (!fields.empty()) module.push(storage, fields);
  module.share(ITERATION, module.type(I32), PRIVATE);
  return module;
}
}

ComputeShader computeShader(const Program& program, const Interface& interface, Node loop, const Access& access,
                            const Layouts& abi, bool tile) {
  Module module = shader(program, COMPUTE, interface, abi, {iteration(), number(-1)});
  Node flat = unfold(loop), index = flat->args[0], source = flat->args[1], lane = builtin("gl_GlobalInvocationID");
  auto stop = [](Node i, Node n) { return when(binary(GreaterEqual, i, n), {make(Return, VOID)}); };
  std::vector<Node> body;
  if (is(loop, Reduce, Scan)) {
    const Type kind = loop->body.back()->args[2]->type;
    Node shared = builtin("vgShared", arrayOf(kind));
    module.share("vgShared", module.array(kind, GROUP_SIZE), WORKGROUP);
    body = loop->op == Scan ? scan(loop, shared) : reduction(loop, shared);
  } else if (loop->op == Vertices) {
    Node vertices = builtin("vgVertices", arrayOf(index->type)), i = builtin("i");
    auto mode = access.uses.at(resourceName(source));
    module.buffer("vgVertices", index->type, 0, mode);
    auto inner = Nodes{let(index, element(vertices, i))} + loop->body;
    if (mode == "read_write") inner.push_back(store(vertices, i, index));
    body = {let(i, lane), assign(iteration(), i), when(binary(Less, i, make(Length, I32, {vertices})), inner)};
  } else if (module.shared.has("vgFirst")) {
    body = Nodes{stop(lane, builtin("vgCount")), let(index, binary(Add, lane, builtin("vgFirst"))),
                 stop(index, source), assign(iteration(), index)} + flat->body;
  } else if (tile) {
    module.group[0] = TILE[0], module.group[1] = TILE[1];
    Node y = loop->args[0]->args[0], x = loop->args[0]->args[1], height = source->args[0], width = source->args[1];
    body = Nodes{let(x, lane), let(y, builtin("gl_GlobalInvocationID.y")), stop(x, width), stop(y, height),
                 let(index, binary(Add, binary(Mul, y, width), x)), assign(iteration(), index)} + loop->body;
  } else {
    Node bound = loop->name == "serial" ? number(1) : source;
    body = Nodes{let(index, lane), stop(index, bound), assign(iteration(), index)} + flat->body;
  }
  auto bytes = module.finish(program, loop->body, [&] {
    module.site = loop->site;
    for (Node s : body) {
      auto bounds = loop->op == Parallel ? prefetchBounds(s, access, program.records, abi) : std::nullopt;
      module.statement(bounds ? prefetch(module, s, *bounds) : s);
    }
  });
  auto key = bytes;
  key.erase(4 * module.namesAt, 4 * module.names.size());
  return {std::move(bytes), std::move(key)};
}

// A fault report stores the index of the vertex, and row -2 marks it as a vertex. Without a payload the shader exports
// only the position, for a draw that writes only depth.
std::string vertexShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi) {
  Module module = shader(program, VERTEX, interface, abi, {iteration(), number(-2)});
  Node exported = loop->args[2];
  const Type kind = loop->args[1]->type->element;
  Node index = builtin("gl_VertexIndex"), vertices = builtin("vgVertices", arrayOf(kind));
  module.buffer("vgVertices", kind, 0, "read");
  module.share("gl_VertexIndex", module.type(I32), INPUT, {{BUILTIN, 42}});
  if (std::ranges::any_of(walk(exported), [](Node n) { return n->op == Instance; }))
    module.share("gl_InstanceIndex", module.type(I32), INPUT, {{BUILTIN, 43}});
  std::vector<Node> body{assign(iteration(), index), let(make(Input, kind), element(vertices, index))};
  for (size_t i = 0; i < exported->args.size(); ++i) {
    Node value = exported->args[i], target = i ? builtin("vgSurface", value->type) : builtin("gl_Position", VEC4);
    module.share(target->name, module.varyings(target->type), OUTPUT, {i ? Words{LOCATION, 0} : Words{BUILTIN, 0}});
    body.push_back(assign(target, value));
  }
  return module.finish(program, {exported}, [&] {
    module.site = loop->site;
    module.region(body);
  });
}

// A fault report stores the pixel. Only the report reads the position, because every read slows the shader down.
std::string fragmentShader(const Program& program, const Interface& interface, Node loop, const Layouts& abi) {
  Module module = shader(program, FRAGMENT, interface, abi, {pixelAxis("x"), pixelAxis("y")});
  Node surface = loop->args[0];
  module.share("gl_FragCoord", module.type(VEC4), INPUT, {{BUILTIN, 15}});
  for (uint32_t i = 0; Node target : colors(loop)) {
    const Type kind = target->type->element;
    module.share(output(i, kind)->name, module.type(kind), OUTPUT, {{LOCATION, i}});
    ++i;
  }
  std::vector<Node> body(loop->body.begin(), loop->body.end());
  auto fields = program.records.find(surface->type->name);
  if (fields && std::ranges::any_of(*fields, [](auto& f) { return f.second == I32; })) {
    // Only the type of this input can have the Flat decorations, so copy it to an ordinary record.
    Node from = builtin("vgSurface", surface->type);
    module.share("vgSurface", module.varyings(surface->type), INPUT, {{LOCATION, 0}});
    std::vector<Node> parts;
    for (auto& [name, _] : *fields) parts.push_back(member(from, name, program.records, {}));
    body.insert(body.begin(), let(surface, make(Construct, surface->type, parts)));
  } else {
    std::vector<Words> decorations{{LOCATION, 0}};
    if (surface->type == I32) decorations.push_back({FLAT});
    module.share(placeName(surface), module.type(surface->type), INPUT, decorations);
  }
  return module.finish(program, loop->body, [&] {
    module.site = loop->site;
    module.region(body);
  });
}

std::pair<std::string, std::string> loadShaders(const Program& program, Node loop, int first, const Layouts& abi) {
  const std::pair origin(iteration(), number(-1));
  Module vertex = shader(program, VERTEX, {}, abi, origin);
  Node index = builtin("gl_VertexIndex");
  vertex.share("gl_VertexIndex", vertex.type(I32), INPUT, {{BUILTIN, 42}});
  vertex.share("gl_Position", vertex.type(VEC4), OUTPUT, {{BUILTIN, 0}});
  // One triangle covers the image: (-1,-1), (3,-1), (-1,3).
  auto side = [&](int i) { return make(Select, F32, {binary(Equal, index, number(i)), real(3), real(-1)}); };
  Node corner = assign(builtin("gl_Position", VEC4), make(Construct, VEC4, {side(1), side(2), real(0), real(1)}));

  Module fragment = shader(program, FRAGMENT, {}, abi, origin);
  fragment.share("gl_FragCoord", fragment.type(VEC4), INPUT, {{BUILTIN, 15}});
  Node at = make(vg::Index, {pixelAxis("y"), pixelAxis("x")});
  std::vector<Node> body;
  for (uint32_t i = 0; Node image : attachments(loop)) {
    fragment.picture(text("v_", image->name), first + int(i));
    const Type kind = image->type->element;
    const bool depth = image->type == DEPTH;
    Node place = depth ? builtin("gl_FragDepth", kind) : output(i, kind);
    fragment.share(place->name, fragment.type(kind), OUTPUT, {depth ? Words{BUILTIN, 22} : Words{LOCATION, i}});
    body.push_back(assign(place, make(Load, kind, {image, at})));
    ++i;
  }
  return {vertex.finish(program, {}, [&] { vertex.region({corner}); }),
          fragment.finish(program, {}, [&] { fragment.region(body); })};
}
}
