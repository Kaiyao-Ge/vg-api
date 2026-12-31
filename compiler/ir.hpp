#pragma once
// Typed VG computation. No target language, resource slots or device handles.
#include <algorithm>
#include <cstdint>
#include <memory>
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
  // Assignment has value semantics, but the copy is delayed until one side changes.
  bool objects() const { return name == "@objects"; }
  bool resource() const { return array() || objects() || name == "Mesh"; }

  static void fields(auto& x, auto visit) { visit(x.name), visit(x.element), visit(x.rank); }
};
using Type = const TypeData*;  // Types are unique within a compilation, so comparing pointers compares types.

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
  string_view inside;  // Set in the library: the location there. The other fields name the call in the program.
  string_view path = {};  // Absolute file name for tools. Keep machine paths out of the IR text and the executable.
  int width = 1;          // Length of the source token in Unicode code points.

  std::string label() const;
  std::string show(string_view reason = "") const;
  bool operator==(const Site&) const = default;
  static void fields(auto& x, auto visit) {
    visit(x.file), visit(x.line), visit(x.column), visit(x.text), visit(x.function), visit(x.expanded), visit(x.inside);
  }
};

// Owns all names, nodes, types and sites. They stay valid until the compilation ends, so an object that outlives it
// must not keep a string_view of them.
struct Compilation {
  std::pmr::monotonic_buffer_resource memory;
  std::vector<Type> types{std::begin(types::all), std::end(types::all)};
  std::deque<Site> sites;
  Compilation* outer;

  Compilation();
  void detach();  // A cache can retain its own memory without keeping it current.
  ~Compilation();
  Compilation(const Compilation&) = delete;
};
inline thread_local constinit Compilation* now = nullptr;

Type type(string_view name, Type element = nullptr, int rank = 1);
Type arrayOf(Type element, int rank = 1);
const Site* place(Site site);

// A single token. Positions count Unicode code points from 1, excluding endColumn.
struct Location {
  std::string path;
  int line = 1, column = 1, endColumn = 1;
};

// An error in the user's program or files. The command line reports every other exception as a compiler error, except
// std::filesystem::filesystem_error.
struct Error : std::runtime_error, Location {
  using runtime_error::runtime_error;
  Error(string_view code, string_view message, const Site* site);
  std::string code, message, function, lineText, inside;
  std::vector<std::string> expanded;
};
std::string diagnostic(string_view code, string_view message, const Site* site);
[[noreturn]] void fail(string_view code, string_view message, const Site* site);

std::string show(Type type);
inline std::string show(string_view text) { return std::string(text); }
inline std::string show(std::integral auto number) { return std::to_string(number); }
// join() concatenates all parts. text() does the same and keeps the result until the compilation ends.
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
// A handle to one node of a program. Equal expressions at different places are different nodes, so operator== is
// deleted. Use same(a, b) for structural equality, which ignores the site, and a.at == b.at for node identity.
struct Node {
  const Op* at = nullptr;

  const Op* operator->() const { return at; }
  explicit operator bool() const { return at; }
  bool operator==(const Node&) const = delete;
};

// A view of a node list, for function parameters and for the lists inside a node. All other code owns its lists as
// std::vector<Node>.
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
// Returns a copy of the node with `change` applied to each operand and statement. A node that has neither is returned
// unchanged.
Node rebuilt(Node node, auto change) {
  if (node->args.empty() && node->body.empty()) return node;
  auto args = each(node->args, change);
  return replace(node, {.args = args, .body = each(node->body, change)});
}

bool same(Node a, Node b);
bool same(Nodes a, Nodes b);
inline bool equal(Node a, Node b) { return same(a, b); }
bool is(Node node, auto... ops) { return ((node->op == ops) || ...); }
inline bool isPart(Node node) { return is(node, Slice, Layer, Level); }
bool among(const auto& value, const auto&... others) { return ((value == others) || ...); }

// The roots and all their descendants in preorder. The operands of a node come before its statements.
std::vector<Node> walk(Nodes roots);
inline std::vector<Node> walk(Node root) { return walk(Nodes{root}); }
// What the evaluation of a node evaluates first. A length does not read the contents of its array, but it evaluates what
// selects the array: a call, or the coordinates of a part.
std::vector<Node> operands(Node node);
bool has(Nodes list, Node node);
// Returns true if the roots or their descendants contain a node that is structurally equal to this one.
bool occurs(Node node, Nodes roots);
// Returns true if the roots or their descendants contain one of these operations.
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
  Table<std::vector<int>> writesEach;  // Overwritten array -> the axis of the loop that indexes each of its axes.
  Table<Conflict, std::pair<string_view, string_view>> conflicts;

  static void fields(auto& x, auto visit) {
    visit("uses", x.uses), visit("samples", x.samples), visit("pixels", x.pixels), visit("cubes", x.cubes);
    visit("lengths", x.lengths), visit("ordered", x.ordered), visit("writes_each", x.writesEach);
    visit("conflicts", x.conflicts);
  }
};

struct Program;
string_view resourceName(Node value);
// The variable and fields naming a location, without its coordinates. Empty for a temporary value.
std::vector<string_view> location(Node value);
// Maps each array, image and mesh parameter to the resource that the call passes. `scope` maps the caller's own
// parameters in the same way.
Table<string_view> arguments(Nodes params, Nodes args, const Table<string_view>& scope);
// Every helper that these statements call, callees first.
Table<Function> helpers(const Program& program, Nodes roots);
struct Arms {
  Nodes yes, no;
};
// The two bodies of an If. Its Else is stored as the last statement of the If.
Arms branches(Node node);
// The last statement of every path, or an empty node for a path without statements.
std::vector<Node> endings(Nodes body);
// Returns true if every path ends in one of these statements.
bool ends(Nodes body, auto... ops) {
  return std::ranges::all_of(endings(body), [&](Node s) { return s && is(s, ops...); });
}
// Run the step of the enclosing loop before each continue that belongs to it.
std::vector<Node> stepFirst(Nodes body, Node step);
// The variable that an assignment changes, even if it changes only a field, a layer or a mip level.
Node assignedVariable(Node node);
// Returns true if a loop over vertices assigns to its vertex.
bool updates(Node loop);
inline bool writes(string_view mode) { return mode.find("write") != mode.npos; }
void merge(Table<string_view>& uses, string_view name, string_view mode);
// Collects all resource accesses of a node in one traversal, for bindings, sampler order and stage checks.
Access inspect(Node root, const Table<Function>& functions);
// The target images of a draw, without their In and Smooth marks.
std::vector<Node> attachments(Node loop);
std::vector<Node> colors(Node loop);

// A matrix that a launch reads across its rows: array[base + o*step + i] for o < rows and i < columns. If the tests
// hold, the launch can run a variant that reads copy[i*rows + o].
struct Turn {
  static constexpr string_view title = "Turn";
  Node array, copy, base, step, rows, columns;
  std::vector<Node> tests = {};
  int variant = 0;

  std::vector<Node> parts() const { return {array, base, step, rows, columns}; }
  static void fields(auto& x, auto visit) {
    visit("array", x.array), visit("copy", x.copy), visit("base", x.base), visit("step", x.step);
    visit("rows", x.rows), visit("columns", x.columns), visit("tests", x.tests), visit("variant", x.variant);
  }
};

struct Batch {
  static constexpr string_view title = "Batch";
  string_view function;
  std::vector<Node> loops;
  Table<string_view> resources;
  std::vector<std::tuple<string_view, Type, string_view>> arrays;
  string_view output;  // The image to show if nothing is presented.
  std::vector<Access> accesses;
  // output -> (input, copy old contents). Without a value, the dispatch compares the extents and copies if needed.
  Table<std::pair<string_view, std::optional<bool>>> versions;
  Table<string_view> owners;      // ownership buffer -> array whose writers each dispatch checks
  Table<string_view> sparseKeys;  // owner -> immutable keys
  Table<Node, Node> lengths;      // array length -> the integer that the shader gets instead
  std::optional<int> fast;        // The variant to launch when all of its tests hold.
  std::vector<Node> tests;
  std::optional<Turn> turn;
  Table<string_view> refused;     // array read across its rows -> why the launch cannot use a copy
  std::shared_ptr<const struct Schedule> schedule = {};
  string_view scheduleReason = {};
  bool swapped = false;  // Vulkan launch axes.

  // The input array if the name is an output in `versions`, otherwise the name itself.
  string_view origin(string_view name) const;
  std::vector<std::string> storagePlan() const;
  std::string row() const;
  static void fields(auto& x, auto visit) {
    visit("function", x.function), visit("loops", x.loops), visit("resources", x.resources), visit("arrays", x.arrays);
    visit("output", x.output), visit("accesses", x.accesses), visit("versions", x.versions), visit("owners", x.owners);
    visit("sparse_keys", x.sparseKeys), visit("fast", x.fast), visit("tests", x.tests);
    visit("turn", x.turn), visit("refused", x.refused);
  }
};

// The capacity of an array: a number, or for a temporary an expression that the CPU evaluates. Both are empty for an
// array without a declared length until its capacity is inferred.
struct Size {
  std::optional<int64_t> number = {};
  Node node = {};

  bool operator==(const Size& other) const { return number == other.number && same(node, other.node); }
  explicit operator bool() const { return node || number.value_or(0); }
};
using Array = std::pair<Type, Size>;
// An array and the function that it belongs to. A global array has no function.
using Owner = std::pair<std::optional<string_view>, string_view>;

// A statically resolved binding. State 0 requires all work, 1 keeps the result, 2 follows the last writer's commands.
struct Reuse {
  static constexpr string_view title = "Reuse";
  string_view function;
  Table<string_view> actual;  // Resource parameter -> global slot. Captures retain their own names.
  string_view transient;  // A local edge, never a global allocation or a saved result.
  int64_t extent = 0;
  Node state;
  Set<> inputs, outputs;
  Table<int> writers;         // State to set after a write. Zero invalidates the result, two selects a GPU command.
  std::vector<Node> packets;  // One per launch after splitting scans. Equal full extents can share a command.
  string_view publisher = {};  // Original single writer for a command relayed through another result.
  bool small = false;          // Automatic mode chose a full command over a proven local window.
  int64_t before = -1, after = -1;  // Cumulative 1D expansion from the original writer, if remapped.

  string_view slot(string_view object) const;
  Table<Array> fixed(const Program&) const;
  std::string decision(const Batch& batch, const Program& program) const;

  static void fields(auto& x, auto visit) {
    visit("function", x.function), visit("actual", x.actual);
    visit("transient", x.transient), visit("extent", x.extent);
    visit("state", x.state), visit("inputs", x.inputs), visit("outputs", x.outputs);
    visit("writers", x.writers), visit("packets", x.packets), visit("publisher", x.publisher);
    visit("small", x.small), visit("before", x.before), visit("after", x.after);
  }
};

// One launch interface per function, irrespective of the number of bindings.
struct RegionSlots {
  string_view binding;
  std::vector<int64_t> dimensions;
  int64_t lanes = 0;
};

// A complete value can remember its producer without a fixed caller or a region command.
struct ResultInputs {
  static constexpr string_view title = "ResultInputs";
  string_view domain;
  Set<> inputs, shapes, scalars, outputs;
  static void fields(auto& x, auto visit) {
    visit("domain", x.domain), visit("inputs", x.inputs), visit("shapes", x.shapes);
    visit("scalars", x.scalars), visit("outputs", x.outputs);
  }
};

struct Program {
  Table<Array> arrays;
  Table<Node> values;
  Table<Function> functions;
  Table<Table<Type>> records;
  Table<Mesh> meshes;
  bool merge = true;
  Table<Array> eliminated;
  Set<Owner> lengths;                                    // Arrays whose length a launch may have written.
  Table<Set<std::optional<int64_t>>, Owner> capacities;  // Parameters and globals that are assigned another array.
  std::vector<Batch> plan;
  Table<Function> source;
  Node fault;
  Table<std::vector<Node>> entering;  // What a function does before its launches.
  Set<> exports, files;
  std::vector<Node> startup;
  Table<Node> levels;  // scan level -> scanned array
  Set<> countOnly;
  Names reserved;
  Table<string_view> names;         // A temporary or function -> what a message calls it.
  Table<const Site*> declarations;  // Of arrays. For top-level loops, "" is the end of the program.
  Table<Function> library;          // Library functions expanded with placeholder arguments, and their callees.
  string_view target;
  string_view turner;  // The library function that copies a matrix with its axes exchanged.
  std::vector<string_view> sites;
  Table<std::vector<int64_t>> shapes;  // Global arrays with several axes.
  Table<string_view> formats;          // The Surface of each global image.
  Table<Node> axes;                    // Hidden kernel integer -> axis at entry.
  Table<Reuse> reuse;
  Table<ResultInputs> results;
  Table<RegionSlots> regions;
  Table<string_view> reuseRejected;

  // Reserve a fresh typed name, optionally backed by an array.
  Node temporary(string_view name, std::optional<Size> capacity, Type kind = INTEGERS);
  // The capacity of an array in this function, as a number or as an expression that each call evaluates.
  Size room(string_view function, Node array) const;
  // The `entering` statements of a function, followed by its body.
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
    visit("count_only", x.countOnly), visit("names", x.names);
    visit("declarations", x.declarations), visit("library", x.library), visit("target", x.target);
    visit("sites", x.sites), visit("shapes", x.shapes), visit("formats", x.formats), visit("axes", x.axes);
    visit("reuse", x.reuse), visit("results", x.results);
    visit("reuse_rejected", x.reuseRejected);
  }
};
// The scalars and arrays that reductions and scalar launches write.
Set<Node> scalarOutputs(const Program& program);
// A fresh name that no other part of the program has.
string_view fresh(Names& reserved, string_view name);
}
