#pragma once
// Typed VG computation. No target language, resource slots or device handles.
#include <algorithm>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include "table.hpp"

namespace vg {
using std::string_view;

struct TypeData {
  string_view name;
  const TypeData* element = nullptr;
  int rank = 1;

  // An image is an array with two axes and its own storage. Images add a layer axis.
  bool image() const { return name == "Image" || name == "Images" || name == "Depth"; }
  bool array() const { return name == "Array" || image(); }
  // Copied on assignment, but lazily: only when one side changes.
  bool resource() const { return array() || name == "Mesh"; }

  static void fields(auto& x, auto visit) { visit(x.name), visit(x.element), visit(x.rank); }
};
using Type = const TypeData*;  // A compilation has every type once, so pointers tell them apart.

namespace types {
inline constexpr TypeData i32{"i32"}, i64{"@i64"}, f32{"f32"}, boolean{"bool"}, nothing{"void"}, string{"string"},
    vec2{"vec2"}, vec3{"vec3"}, vec4{"vec4"}, ivec2{"ivec2"}, mat4{"mat4"},
    depth{"Depth", &f32, 2}, color{"Image", &vec4, 2},
    array{"Array", &i32};
inline constexpr Type all[]{&i32, &i64, &f32, &boolean, &nothing, &string, &vec2, &vec3, &vec4, &ivec2, &mat4, &depth,
                            &color, &array};
}
inline constexpr Type I32 = &types::i32, F32 = &types::f32, BOOL = &types::boolean, VOID = &types::nothing,
    I64 = &types::i64,  // Host comparisons only. No record can have this name.
    STRING = &types::string, VEC2 = &types::vec2, VEC3 = &types::vec3, VEC4 = &types::vec4, IVEC2 = &types::ivec2,
    MAT4 = &types::mat4, DEPTH = &types::depth, COLOR = &types::color, INTEGERS = &types::array;

struct Site {
  string_view file;
  int line = 0, column = 0;
  string_view text, function;
  std::vector<string_view> expanded;
  string_view inside;  // The place in the library that this call reached.

  std::string label() const;
  std::string show(string_view reason = "") const;
  bool operator==(const Site&) const = default;
  static void fields(auto& x, auto visit) {
    visit(x.file), visit(x.line), visit(x.column), visit(x.text), visit(x.function), visit(x.expanded), visit(x.inside);
  }
};

// Names, nodes, types and places live until their compilation ends. Nothing else may keep a view of a text.
struct Compilation {
  std::pmr::monotonic_buffer_resource memory;
  std::vector<Type> types{std::begin(types::all), std::end(types::all)};
  std::deque<Site> sites;
  Compilation* outer;

  Compilation();
  ~Compilation();
  Compilation(const Compilation&) = delete;
};
inline thread_local constinit Compilation* now = nullptr;

Type type(string_view name, Type element = nullptr, int rank = 1);
Type arrayOf(Type element, int rank = 1);
const Site* place(Site site);

// A mistake in the user's program or files. Everything else is a mistake of the compiler.
struct Error : std::runtime_error {
  using runtime_error::runtime_error;
};
std::string diagnostic(string_view code, string_view message, const Site* site);
[[noreturn]] void fail(string_view code, string_view message, const Site* site);

std::string show(Type type);
inline std::string show(string_view text) { return std::string(text); }
inline std::string show(std::integral auto number) { return std::to_string(number); }
// All parts as one text. The second kind lives as long as the compilation.
std::string join(const auto&... parts) { return (show(parts) + ...); }
std::vector<string_view> split(string_view text, char separator);
std::string listed(const auto& items, string_view separator) {
  std::string result;
  for (string_view between = ""; auto&& item : items) result += join(between, item), between = separator;
  return result;
}
string_view keep(string_view text);
string_view text(const auto&... parts) { return keep(join(parts...)); }

enum class Code : uint8_t {
#define OP(name, text) name,
#include "ops.def"
#undef OP
};
using enum Code;
string_view name(Code op);
std::optional<Code> code(string_view name);

struct Op;
// One node of a program. Two equal expressions at different places are two nodes, so say which comparison you mean:
// same(a, b) for the structure, a.op == b.op for the node.
struct Node {
  const Op* at = nullptr;

  const Op* operator->() const { return at; }
  explicit operator bool() const { return at; }
  bool operator==(const Node&) const = delete;
};

// A parameter, or operands inside a node. Everything else owns its list as a vector.
struct Nodes : std::span<const Node> {
  using span::span;
  Nodes(std::span<const Node> nodes) : span(nodes) {}
  Nodes(std::initializer_list<Node> nodes) : span(nodes.begin(), nodes.size()) {}
  Nodes skip(size_t n) const { return subspan(std::min(n, size())); }
  Nodes drop(size_t n) const { return first(size() - std::min(n, size())); }
};

// A typed expression or statement. Regions own their statements in source order.
struct Op {
  Code op;
  Type type;
  Nodes args;
  string_view name;
  Nodes body;
  const Site* site;  // Metadata. It must never change substitution or CSE.
  size_t hash;
  uint32_t depth;
};

Node make(Code op, Type type, Nodes args = {}, string_view name = {}, Nodes body = {}, const Site* site = nullptr);
inline Node make(Code op, Nodes args, string_view name = {}, Nodes body = {}, const Site* site = nullptr) {
  return make(op, VOID, args, name, body, site);
}
Node literal(Type type, string_view name);
Node number(int64_t value);
int64_t integer(Node literal);
Node var(Type type, string_view name);
inline Node boolean(bool value) { return literal(BOOL, value ? "true" : "false"); }

struct Change {
  std::optional<Code> op = {};
  std::optional<Type> type = {};
  std::optional<Nodes> args = {};
  std::optional<string_view> name = {};
  std::optional<Nodes> body = {};
  std::optional<const Site*> site = {};
};
Node replace(Node node, const Change& change);

std::vector<Node> each(Nodes nodes, auto change) {
  std::vector<Node> result;
  for (Node n : nodes) result.push_back(change(n));
  return result;
}
// A new node with changed operands and statements. A node without any stays itself.
Node rebuilt(Node node, auto change) {
  if (node->args.empty() && node->body.empty()) return node;
  auto args = each(node->args, change);
  return replace(node, {.args = args, .body = each(node->body, change)});
}

bool same(Node a, Node b);
bool same(Nodes a, Nodes b);
inline bool equal(Node a, Node b) { return same(a, b); }
bool is(Node node, auto... ops) { return ((node->op == ops) || ...); }
inline bool isPart(Node node) { return is(node, Layer, Level); }  // Of an image.
bool among(const auto& value, const auto&... others) { return ((value == others) || ...); }

// The nodes themselves, then all below them, in source order.
std::vector<Node> walk(Nodes roots);
inline std::vector<Node> walk(Node root) { return walk(Nodes{root}); }
bool has(Nodes list, Node node);
// Is this node one of the roots, or below them?
bool occurs(Node node, Nodes roots);
// Do the roots contain one of these operations?
bool contain(Nodes roots, auto... ops) {
  return std::ranges::any_of(walk(roots), [&](Node n) { return is(n, ops...); });
}
bool contains(Node root, auto... ops) { return contain({root}, ops...); }
std::string dump(Node node, string_view indent, const Table<struct Function>& functions);
std::string dump(Node node);

std::vector<Node> operator+(Nodes a, Nodes b);
inline void operator+=(std::vector<Node>& to, Nodes more) { to.insert(to.end(), more.begin(), more.end()); }

struct Function {
  static constexpr string_view title = "Function";
  string_view stage;
  std::vector<Node> params, body;
  Type result = VOID;
  std::optional<std::vector<string_view>> external;  // One access mode per parameter, empty for values.
  Set<> writable;
  string_view provided;  // The name of an external function declared in lib/, which VG itself defines.
  string_view owner;     // The GPU entry whose arrays this helper reads.

  bool entry() const { return stage == "gpu" && result == VOID; }
  static void fields(auto& x, auto visit) {
    visit("stage", x.stage), visit("params", x.params), visit("body", x.body), visit("result", x.result);
    visit("external", x.external), visit("writable", x.writable), visit("provided", x.provided);
    visit("owner", x.owner);
  }
};

struct Mesh {
  static constexpr string_view title = "Mesh";
  Type vertex = nullptr;
  std::vector<Node> vertices;
  string_view path;

  static void fields(auto& x, auto visit) {
    visit("vertex", x.vertex), visit("vertices", x.vertices), visit("path", x.path);
  }
};

using Nothing = std::monostate;

struct Conflict {
  int64_t minimum = 0;
  string_view message;
  const Site* site = nullptr;
};

struct Access {
  static constexpr string_view title = "Access";
  Table<string_view> uses;
  Table<const Site*> samples, pixels, cubes;  // Pixels are the images sampled or read by subscript.
  Table<Nothing> lengths;
  bool ordered = false;
  Set<> writesEach;
  Table<Conflict, std::pair<string_view, string_view>> conflicts;

  static void fields(auto& x, auto visit) {
    visit("uses", x.uses), visit("samples", x.samples), visit("pixels", x.pixels), visit("cubes", x.cubes);
    visit("lengths", x.lengths), visit("ordered", x.ordered), visit("writes_each", x.writesEach);
    visit("conflicts", x.conflicts);
  }
};

struct Program;
string_view resourceName(Node value);
// All reference parameters in the caller's scope.
Table<string_view> arguments(Nodes params, Nodes args, const Table<string_view>& scope);
// Every helper that these statements call, callees first.
Table<Function> helpers(const Program& program, Nodes roots);
struct Arms {
  Nodes yes, no;
};
// Both bodies of an if. An else is its last statement.
Arms branches(Node node);
// The last statement of every path, no node where a path has none.
std::vector<Node> endings(Nodes body);
// Every path ends in one of these statements.
bool ends(Nodes body, auto... ops) {
  return std::ranges::all_of(endings(body), [&](Node s) { return s && is(s, ops...); });
}
// Run the step of the enclosing loop before each continue that belongs to it.
std::vector<Node> stepFirst(Nodes body, Node step);
// The variable that an assignment changes, perhaps only in one field or one part.
Node assignedVariable(Node node);
// Does a loop over vertices change them?
bool updates(Node loop);
inline bool writes(string_view mode) { return mode.find("write") != mode.npos; }
void merge(Table<string_view>& uses, string_view name, string_view mode);
// One traversal for bindings, sampler order and stage legality.
Access inspect(Node root, const Table<Function>& functions);
// The images a draw uses as its target, without how it uses them.
std::vector<Node> attachments(Node loop);
std::vector<Node> colors(Node loop);

struct Batch {
  static constexpr string_view title = "Batch";
  string_view function;
  std::vector<Node> loops;
  Table<string_view> resources;
  std::vector<std::tuple<string_view, Type, string_view>> arrays;
  string_view output;  // The image to show if nothing is presented.
  std::vector<Access> accesses;
  // output -> (input, copy old contents). No answer compares extents at dispatch.
  Table<std::pair<string_view, std::optional<bool>>> versions;
  Table<string_view> owners;      // Per-dispatch write ownership.
  Table<string_view> sparseKeys;  // owner -> immutable keys
  std::optional<int> fast;        // The variant to launch when all of its tests hold.
  std::vector<Node> tests;

  // The array that this name stands for before the launch.
  string_view origin(string_view name) const;
  std::vector<std::string> storagePlan() const;
  std::string row() const;
  static void fields(auto& x, auto visit) {
    visit("function", x.function), visit("loops", x.loops), visit("resources", x.resources), visit("arrays", x.arrays);
    visit("output", x.output), visit("accesses", x.accesses), visit("versions", x.versions), visit("owners", x.owners);
    visit("sparse_keys", x.sparseKeys), visit("fast", x.fast), visit("tests", x.tests);
  }
};

// A number, or for a temporary an expression of the CPU. An array without a declared length has neither at first.
struct Size {
  std::optional<int64_t> number = {};
  Node node = {};

  bool operator==(const Size& other) const { return number == other.number && same(node, other.node); }
  explicit operator bool() const { return node || number.value_or(0); }
};
using Array = std::pair<Type, Size>;
// An array of one function, or a global one.
using Owner = std::pair<std::optional<string_view>, string_view>;

struct Program {
  Table<Array> arrays;
  Table<Node> values;
  Table<Function> functions;
  Table<Table<Type>> records;
  Table<Mesh> meshes;
  bool merge = true;
  Table<Array> eliminated;
  Set<Owner> lengths;                                    // A launch may have written the length.
  Table<Set<std::optional<int64_t>>, Owner> capacities;  // Parameters and globals that are assigned another array.
  std::vector<Batch> plan;
  Table<Function> source;
  Node fault;
  Table<std::vector<Node>> entering;  // What a function does before its launches.
  Table<string_view> exports;
  Set<> files;
  std::vector<Node> startup;
  Table<Node> levels;  // scan level -> scanned array
  Set<> countOnly;
  Names reserved;
  Table<string_view> names;         // A temporary or function -> what a message calls it.
  Table<const Site*> declarations;  // Of arrays. "" is the end of loops outside functions.
  Table<Function> library;          // Expanded with placeholders, and what these call.
  string_view target;
  std::vector<string_view> sites;
  Table<std::vector<int64_t>> shapes;  // Global arrays with several axes.
  Table<string_view> formats;          // The Surface of each global image.
  Table<Node> axes;                    // Hidden kernel integer -> axis at entry.

  // Reserve a fresh typed name, optionally backed by an array.
  Node temporary(string_view name, std::optional<Size> capacity, Type kind = INTEGERS);
  // The capacity of an array in this function, as a number or as an expression that each call evaluates.
  Size room(string_view function, Node array) const;
  // All that a function does, with what the CPU prepares for its launches.
  std::vector<Node> steps(string_view function) const;
  // Arrays of this function whose length may exist only on the device.
  Set<> live(string_view function) const;
  // Arrays of this function whose length can differ between two launches.
  Set<> changing(string_view function) const;
  // Global arrays that always have their declared length in this function.
  Table<Array> fixed(string_view function) const;
  // The length on the device of each array of a function that uses it.
  Table<Node, Node> packets(string_view function) const;
  Table<string_view> effects(Node node) const { return inspect(node, functions).uses; }

  static void fields(auto& x, auto visit) {
    visit("arrays", x.arrays), visit("values", x.values), visit("functions", x.functions);
    visit("records", x.records), visit("meshes", x.meshes), visit("merge", x.merge);
    visit("eliminated", x.eliminated), visit("lengths", x.lengths), visit("capacities", x.capacities);
    visit("plan", x.plan), visit("source", x.source), visit("fault", x.fault), visit("entering", x.entering);
    visit("exports", x.exports), visit("files", x.files), visit("startup", x.startup), visit("levels", x.levels);
    visit("count_only", x.countOnly), visit("reserved", x.reserved), visit("names", x.names);
    visit("declarations", x.declarations), visit("library", x.library), visit("target", x.target);
    visit("sites", x.sites), visit("shapes", x.shapes), visit("formats", x.formats), visit("axes", x.axes);
  }
};
// The scalars and arrays that reductions and scalar launches write.
Set<Node> scalarOutputs(const Program& program);
// A fresh name that no other part of the program has.
string_view fresh(Names& reserved, string_view name);
}
