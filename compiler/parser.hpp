#pragma once
// Parse VG into a single typed program for the CPU and GPU.
#include "borrows.hpp"
#include "lexer.hpp"
#include "vgtypes.hpp"

namespace vg {
struct Signature {
  string_view stage;
  std::vector<Node> params;
  Type result;
  int start;  // The first token of the body.
};

// The result of a call: a value, or, if `value` is empty, the steps that the call expands to in a GPU entry.
struct Called {
  Node value = {};
  std::vector<Node> steps = {};
};

// A function that a stream argument of a GPU region calls, and what the region writes before the last such call.
// checkBorrows reports an error if the function reads any of it.
struct Reading {
  string_view caller, reader;
  Table<bool> written;
  const Site* site;
};

Type numeric(string_view name);  // Numbers and vectors.
bool isSampling(string_view name);
// The step that writes one number between the loops of a GPU function.
Node scalarStep(Node to, Node value);

std::string typesOf(Nodes nodes);
bool privateFunction(string_view name);

// Optional source annotations for the editor. Positions are token numbers. A function
// reference identifies the selected overload by its body start, before specialization.
struct Bindings {
  struct Declaration {
    int at;
    string_view kind;
    Type type;
    string_view record = {};
    int start = 0, end = 0;
    bool steady = false;
  };
  struct Reference {
    int at;
    string_view record;
    int target;
  };
  std::vector<Declaration> declarations;
  std::vector<Reference> references;
  std::vector<std::pair<Node, int>> arguments;
  std::vector<std::string> operators;
  bool formulas = false;
};

struct Parser {
  std::span<const Token> tokens;
  string_view root;
  Set<> files;
  int pos = 0;
  int depth = 0, total = 0;  // The nesting depth in this function, and with all callers. See NESTING and CALLED.
  string_view function, stage = "cpu", format, looping;
  const Type automatic = type("auto"), sampled = type("sampled");
  Type result = VOID;
  bool constant = true;           // True outside functions, where every expression must be constant.
  bool trial = false;
  int regionCall = -1;            // The token of the last call that is a whole statement of a GPU entry.
  const Site* entry = nullptr;    // Inside the library: the call in the program that led there. Otherwise null.
  std::vector<string_view> context, callers;  // `callers`: the calls that instantiated the function being parsed.
  Table<Node> vars;
  Node fragment;
  Set<> readonly, expanding;
  std::vector<Type> outputs;
  Uses* uses = newUses();         // The uses of the body being parsed.

  Table<const Site*> entries;     // Copy of a library function -> the value of `entry` for its body.
  Table<std::optional<string_view>> copies;
  Table<std::pair<string_view, Table<Node>>> origins;  // The source of a copy, and the functions among its arguments.
  Table<Function> functions;
  Table<std::vector<string_view>> overloads[2];  // Of the program, then of the library, by the name in the source.
  Names reserved;
  Set<> libraryRecords;
  string_view hostedPrefix = "vgHost_";
  Table<Array> arrays;
  Table<std::vector<int64_t>> shapes;
  Table<string_view> formats;
  Table<const Site*> declarations;
  Table<Steady> steady;
  Table<SteadyCall, const Site*> steadyCalls;
  Table<string_view> places;      // The line of each global name.
  Table<string_view> names;       // What messages call a temporary, or a function that needed another name here.
  Table<Node> values;
  Table<Node> globals, shared;    // Constants of the program and the library. `globals` later gets arrays and values.
  Records records, state;         // `state`: records with storage or nested records, passed as separate leaves.
  struct Layout {
    size_t depth = 1, leaves = 0;
    Table<size_t> offsets;        // First leaf of each field, in declaration order.
  };
  Table<Layout> layouts;
  size_t leaves(Type kind) const {
    auto layout = layouts.find(kind->name);
    return layout ? layout->leaves : 1;
  }
  Table<Mesh> meshes;
  Table<Signature> signatures;
  std::vector<string_view> work;
  Table<Set<>> writable;
  Table<Uses*> bodyUses;          // The uses of each function body.
  Table<std::vector<string_view>> externals;
  std::vector<Reading> reads;
  Table<bool> launches;           // The known results of launched().
  Set<> exports;
  std::vector<Node> startup;
  Bindings* bindings = nullptr;

  bool recording() const { return bindings && !trial && expanding.empty() && callers.empty() && !entry; }
  void declare(int at, string_view kind, Type type, string_view record = {}, bool marked = false);
  void refer(int at, string_view record = {}, int target = 0) const;
  void closeScope(int start);

  explicit Parser(Source& source);

  // Tokens and messages.
  string_view token() const { return tokens[pos].text; }
  string_view ahead() const { return size_t(pos) + 1 < tokens.size() ? tokens[pos + 1].text : ""; }
  const Site* site() const { return site(pos); }
  const Site* site(int at) const;
  string_view title(string_view function) const;
  [[noreturn]] void fail(string_view message, const Site* site = nullptr) const;
  [[noreturn]] void fail(string_view message, int at) const { fail(message, site(at)); }
  Fail failing() const { return [this](string_view message) { fail(message); }; }
  bool accept(string_view token);
  bool word(string_view token);
  string_view take(string_view expected = "");
  string_view identifier();
  bool library() const { return library(pos); }
  bool library(int at) const { return tokens[at].file->library; }
  string_view line(int at) const;

  // Declarations.
  Type kind(string_view stage = "", bool formats = false);
  string_view declaration(bool function = false);
  void fresh(string_view name, Type kind, bool marked = false);
  Table<Node>& scope() { return library() ? shared : globals; }
  string_view separate(string_view name);
  string_view overload(string_view name, string_view stage, Nodes params, bool single);
  std::string described(string_view function) const;
  std::string described(const std::vector<string_view>& functions, string_view separator = ", ") const;
  void record();
  void mesh();
  Node allocation(Type kind, string_view name);
  void signature();
  void checkExports(const std::vector<std::string>& exports);
  // No entry point required. Return the clears and initial values for a full compilation.
  struct Initializers { std::vector<Node> clears, setup; };
  Initializers parseDeclarations(const std::vector<std::string>& exports = {});
  void parse(const std::vector<std::string>& exports);
  Function externalFunction(string_view name) const;
  void parseBody(string_view name);
  Program bind(bool fuse);
  Program program(bool fuse, const Table<Function>& library) const;
  Table<Function> expansions() const;

  // Functions and their steps.
  std::pair<std::vector<Node>, Set<>> enter(string_view name);
  Function definition(string_view name, const std::vector<Node>& params, const Set<>& writable);
  bool launched(string_view name);
  bool tried(string_view name) const;
  Parser apart() const;
  void needsLaunch() const;
  std::vector<Node> target();
  Node temporary(string_view name, std::optional<Size> capacity, Type kind = INTEGERS);
  Node local(string_view name, std::optional<Size> capacity, Type kind, string_view meaning = "");
  void resultEntry(string_view name, const std::vector<Node>& params, Type result, const Set<>& writable);
  std::vector<Node> gpuBody(string_view name, Node output = {}, bool scalar = false);
  std::vector<Node> steps(Called step);
  Called streamAssignment(Node to = {}, bool scalar = false);
  Node parallel(std::vector<Node>& before);
  std::vector<Node> skip(Nodes body, Node done = {});
  std::vector<Node> other(Nodes body, Node done);
  std::vector<Node> region(const Table<Node>& bindings = {});
  std::vector<Node> loopBody();

  // Expressions.
  Node convert(Node value, Type target, const Site* site = nullptr) const;
  bool composite(Type kind) const { return records.has(kind->name) || kind == MAT4; }
  Node operatorCall(string_view name, Nodes args, int at);
  Node binary(string_view op, Node left, Node right, int at);
  Node variable(string_view name, bool target = false);
  void renamed(string_view name, int at) const;
  Node arraySuffix(Node value, int start, bool target = false);
  Node fields(Node base);
  std::vector<Node> elements(Type kind);
  std::vector<Node> fill(Node array, Nodes values) const;
  Node initializer(Type kind);
  Node staticValue(Type kind, string_view name);
  Node settled(Node value, string_view role) const;
  Node computed(Node value) const;
  Node expr(int minimum = 1) { return operators(primary(), minimum); }
  Node primary(bool layers = false);
  Node operators(Node value, int minimum = 1);
  Node choice(Node test);
  Node imageArgument(Type kind);
  Node nested(auto parse);
  Node located(Node node, int start) const;

  // Statements.
  void checkWritable(string_view name) const;
  Node texel(Node old, Node value, string_view field) const;
  Node emission();
  Called assignment();
  Node written(Node base, Node target, Node value) const;
  Node statement();
  Node statementBody();

  // Calls, in calls.cpp.
  std::vector<string_view> visible(string_view name) const;
  std::optional<int> fit(string_view function, Nodes args) const;
  Type vector(string_view function, Nodes args) const;
  string_view resolve(const std::vector<string_view>& functions, Nodes args) const;
  std::pair<std::vector<Node>, std::vector<Node>> streamInputs(Nodes args) const;
  Called call(string_view name, Node output = {}, Type kind = nullptr);
  Node argument(const std::vector<Type>& kinds);
  Called callBody(string_view name, Node output, Type kind, const Site* site);
  Called language(string_view name, std::vector<Node> args, const Site* site,
                  const std::vector<string_view>& functions);
  [[noreturn]] void unfit(const std::vector<string_view>& functions, Nodes args, string_view more = "") const;
  Called knownCall(string_view function, Nodes args, Node output, Type kind, const Site* site, bool region);
  Node applied(Node function, Nodes args, const Site* site);
  Called standard(string_view name, Nodes args, const Site* site = nullptr);
  string_view shipped(string_view name) const;
  auto body();
  Uses* usesOf(string_view name);
  Called invoke(string_view name, Nodes args, Node output = {}, const Site* site = nullptr, bool region = false);
  Node perComponent(string_view name, Type kind, Nodes args, const Site* site);
  Node save(Node value, std::vector<Node>& steps, const Site* site);
  Node keep(Node arg, string_view param, Table<Node>& isolated);
  std::vector<Node> release(string_view name, std::vector<Node> steps, const Table<Node>& isolated, const Site* site);
  bool isElement(Type kind) const;
  std::optional<string_view> typed(string_view name, Nodes args, const Site* site);
  string_view hosted(string_view name, const Site* site);
  std::vector<Node> scatter(Nodes args, const Site* site);
  Node coverage(Nodes args) const;
};
}
