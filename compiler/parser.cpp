#include "parser.hpp"

#include <charconv>
#include <cmath>
#include <ranges>

#include "collectives.hpp"
#include "files.hpp"
#include "instructions.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "utf8.hpp"
#include "values.hpp"

namespace vg {
constexpr int NESTING = 200;    // Maximum nesting of statements, operands and ?: in one function.
constexpr int CALLED = 20'000;  // Maximum nesting including all callers.
constexpr int LONGEST = 5000;   // Maximum depth of an expression that a chain of operators builds.

// Returns 0 if the token is not a binary operator.
static int precedence(string_view op) {
  constexpr std::pair<string_view, int> LEVELS[] = {
      {"||", 1}, {"&&", 2}, {"|", 3}, {"^", 4}, {"&", 5}, {"==", 6}, {"!=", 6}, {"<", 7}, {"<=", 7}, {">", 7},
      {">=", 7}, {"<<", 8}, {">>", 8}, {"+", 9}, {"-", 9}, {"*", 10}, {"/", 10}, {"%", 10}};
  for (auto& [name, level] : LEVELS)
    if (name == op) return level;
  return 0;
}
constexpr int SUM = 9, UNARY = 11;

static bool isName(string_view token) {
  auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
  return !token.empty() && letter(token[0]) &&
         std::ranges::all_of(token, [&](char c) { return letter(c) || (c >= '0' && c <= '9'); });
}

Type numeric(string_view name) {
  if (name == "int") return I32;
  if (name == "float") return F32;
  return name == "vec2" ? VEC2 : name == "vec3" ? VEC3 : name == "vec4" ? VEC4 : nullptr;
}

bool isSampling(string_view name) { return among(name, "sample", "tile", "cube"); }

// A call of one of these always means the language's own function.
static bool isReserved(string_view name) {
  return among(name, "print", "clear", "present", "target", "depthOnly", "ivec2") || runtimeFunction(name) ||
         numeric(name);
}

// An export becomes a method of a C++ class, so it cannot have the name of a member that this class uses or inherits,
// or of a C++ keyword. The keywords start at alignas.
constexpr string_view NO_METHOD =
    " main array values Module Session Call invoke "
    "alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class "
    "compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype "
    "default delete do double dynamic_cast else enum explicit export extern false for friend goto if inline long "
    "mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register "
    "reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch template "
    "this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t "
    "while xor xor_eq ";

// The names of the records that these tokens declare.
static Set<> structs(std::span<const Token> tokens) {
  Set<> result;
  for (size_t i = 0; i + 1 < tokens.size(); ++i)
    if (tokens[i].text == "struct") result.add(tokens[i + 1].text);
  return result;
}

// Returns true if these statements contain a continue of the enclosing loop.
static bool skips(Nodes body) {
  return std::ranges::any_of(body, [](Node s) { return s->op == Continue || (is(s, If, Else) && skips(s->body)); });
}

Node scalarStep(Node to, Node value) {
  return single({to->type->array() ? make(Store, {to, number(0), value}) : make(Assign, {to, value})}, "scalar");
}

Parser::Parser(Source& source) : tokens(source.tokens), root(source.root), files(source.files) {
  for (auto& token : tokens) reserved.insert(token.text);
  libraryRecords = structs(tokens.first(source.library));
  // If the program and the library declare a record with the same name, rename the one of the library.
  auto own = structs(tokens.subspan(source.library));
  for (auto name : libraryRecords)
    if (own.has(name)) {
      auto aside = vg::fresh(reserved, name);
      for (auto& token : source.tokens)
        if (token.text == name && token.file->library) token.text = aside;
    }
  while (std::ranges::any_of(reserved, [&](string_view word) { return word.starts_with(hostedPrefix); }))
    hostedPrefix = text(hostedPrefix, "_");
}

const Site* Parser::site(int at) const {
  auto& token = tokens[at];
  Site site{token.file->name, token.line, token.column, token.code, title(function), context, {},
            token.file->path, token.width()};
  if (!entry) return place(site);
  // Report an error in the library at the call in the program that led there.
  Site reached = *entry;
  reached.inside = text(site.label());
  return place(reached);
}

string_view Parser::title(string_view function) const {
  return names.get(function, function);
}

void Parser::fail(string_view message, const Site* site) const {
  Site full = site ? *site : *this->site();
  full.expanded.insert(full.expanded.begin(), callers.begin(), callers.end());
  vg::fail("E0101", message, &full);
}

bool Parser::accept(string_view token) {
  if (this->token() != token) return false;
  ++pos;
  return true;
}

// Accept a word that is special only as long as no variable has its name.
bool Parser::word(string_view token) { return !vars.has(token) && accept(token); }

string_view Parser::take(string_view expected) {
  auto token = this->token();
  if (token.empty() || (!expected.empty() && token != expected))
    fail(join("Expected ", expected.empty() ? "token" : expected, ", got ", token.empty() ? "end of source" : token));
  ++pos;
  return token;
}

string_view Parser::identifier() {
  if (!isName(token())) fail(join("Expected identifier, got ", token()));
  return take();
}

string_view Parser::line(int at) const { return text(tokens[at].file->name, ":", tokens[at].line); }

void Parser::declare(int at, string_view kind, Type type, string_view record, bool marked) {
  if (recording()) bindings->declarations.push_back({at, kind, type, record, 0, 0, marked});
}

void Parser::refer(int at, string_view record, int target) const {
  if (recording()) bindings->references.push_back({at, record, target});
}

void Parser::closeScope(int start) {
  if (!recording()) return;
  for (auto& d : bindings->declarations | std::views::reverse) {
    if (d.at < start) break;
    if (!d.end) d.end = pos;
  }
}

Type Parser::kind(string_view stage, bool formats) {
  format = {};
  if (token() == "steady") fail("steady requires a global or CPU local variable");
  if (stage == "cpu" && accept("string")) return STRING;
  if (accept("Depth")) return DEPTH;
  auto container = among(token(), "Array", "Mesh", "Image", "Images") ? take() : "";
  if (!container.empty()) take("<");
  auto name = identifier();
  if (records.has(name)) refer(pos - 1);
  if (container == "Array" && state.has(name) && stage == "cpu") {
    if (accept(",") && !accept("1")) fail("A collection of composite records has one dimension");
    take(">");
    return type("@objects", type(name));
  }
  if (stage == "entry" && state.has(name)) {
    auto containsTable = [&](auto& self, string_view record) -> bool {
      for (auto& [_, field] : state.at(record))
        if (field->objects() || (state.has(field->name) && self(self, field->name))) return true;
      return false;
    };
    if (containsTable(containsTable, name)) fail(join(name, " contains a host collection, select an element in CPU code"));
  }
  if (state.has(name) && (!container.empty() || !among(stage, "cpu", "entry"))) {
    for (auto& [field, type] : state.at(name))
      if (type->resource() || records.has(type->name))
        fail(join(name, ".", field, " has type ", type, ". Composite records require CPU scope or a GPU entry parameter"),
             pos - 1);
  }
  if (container == "Images" && name == "Depth") fail("There are no lists of depth images, use Images<float>");
  if (!numeric(name) && !records.has(name) && name != "mat4") fail(join("Unknown type ", name));
  int rank = container == "Image" ? 2 : container == "Images" ? 3 : 1;
  const bool image = rank > 1;
  if (container == "Array" && accept(",")) {
    if (!among(token(), "1", "2", "3")) fail("An Array has 1 to 3 dimensions");
    rank = take()[0] - '0';
  }
  if (image && formats && accept(",")) format = take();
  if (!container.empty()) take(">");
  const Type kind = numeric(name) ? numeric(name) : type(name);
  if (image && !among(kind, F32, VEC2, VEC4)) fail(join("An ", container, " holds float, vec2 or vec4"));
  if (!among(format, "", "f32", "unorm8", "srgb8") || (format == "srgb8" && kind != VEC4))
    fail(join("Cannot store ", kind, " as ", format));
  if (container == "Mesh" && !records.has(name)) fail("Expected a vertex struct");
  return container.empty() ? kind : type(container, kind, rank);
}

string_view Parser::declaration(bool function) {
  auto name = identifier();
  if (function && name == "operator" && among(token(), "+", "-", "*", "/")) return text(name, take());
  if (arrays.has(name) || values.has(name) || scope().has(name) || (records.has(name) && !libraryRecords.has(name)) ||
      meshes.has(name) || (!function && overloads[library()].has(name)))
    fail(join("Duplicate declaration ", name));
  places[name] = line(pos - 1);
  auto known = signatures.find(name);
  if (known && library(known->start) && !library()) {
    // If the program and the library declare a function with the same name, rename the one of the library.
    auto aside = separate(name);
    auto move = [&](auto& table) {
      if (!table.has(name)) return;
      auto value = table.at(name);
      table.erase(name);
      table[aside] = value;
    };
    move(signatures), move(writable), move(externals);
    std::ranges::replace(overloads[true].at(name), name, aside);
  }
  return name;
}

// Reports an error if a variable with this name is already visible.
void Parser::fresh(string_view name, Type kind, bool marked) {
  declare(pos - 1, "variable", kind, {}, marked);
  if (marked) {
    auto supported = [&](auto& self, Type type) -> bool {
      if (auto fields = state.find(type->name))
        for (auto& [_, field] : *fields)
          if (!self(self, field)) return false;
      return type != STRING && type->name != "Mesh" && !type->objects();
    };
    if (!supported(supported, kind)) fail(join("Unsupported steady type ", kind), pos - 1);
  }
  auto known = vars.find(name);
  if (!known) return;
  auto global = scope().find(name);
  fail(join("Duplicate variable ", name, global && global->at == known->at ? join(", see ", places.at(name)) : ""));
}

// Reserves a new internal name for a function whose name is already in use. Messages still show the original name.
string_view Parser::separate(string_view name) {
  auto result = temporary(name.substr(0, name.find_last_not_of("+-*/") + 1), {})->name;
  names[result] = name;
  return result;
}

// Overloads differ in the types of their parameters. The first one keeps its name, unless it is an operator. All
// others get new internal names.
string_view Parser::overload(string_view name, string_view stage, Nodes params, bool single) {
  auto& family = overloads[library()][name];
  for (auto other : family) {
    auto& its = signatures.at(other);
    if (single || its.stage != stage || (stage == "cpu" && externals.has(other)) ||
        std::ranges::equal(its.params, params, [](Node a, Node b) { return a->type == b->type; }))
      fail(join("Duplicate declaration ", name, ", see ", described(other)));
  }
  return family.emplace_back(!family.empty() || !isName(name) ? separate(name) : name);
}

std::string typesOf(Nodes nodes) {
  return join("(", listed(nodes | std::views::transform([](Node n) { return n->type; }), ", "), ")");
}

std::string Parser::described(string_view function) const {
  auto& its = signatures.at(function);
  return join(title(function), typesOf(its.params), " at ", line(its.start - 1));
}

std::string Parser::described(const std::vector<string_view>& functions, string_view separator) const {
  return listed(functions | std::views::transform([&](auto function) { return described(function); }), separator);
}

void Parser::record() {
  auto name = declaration();
  const auto start = pos - 1;
  declare(pos - 1, "struct", nullptr);
  if (numeric(name) || among(name, "Array", "Mesh", "Image", "Images", "Depth", "auto", "mat4", "i32", "f32", "void",
                             "bool", "ivec2", "string"))
    fail(join("Duplicate type ", name));
  take("{");
  Table<Type> fields;
  while (!accept("}")) {
    if (!numeric(token()) && !records.has(token()) && !among(token(), "Array", "Image", "Images", "Depth", "mat4"))
      fail(join("Unsupported field type ", token()));
    auto kind = this->kind("cpu");
    auto field = identifier();
    declare(pos - 1, "field", kind, name);
    if (fields.has(field)) fail(join("Duplicate field ", field));
    fields[field] = kind;
    take(";");
  }
  take(";");
  if (fields.empty()) fail("Empty struct");
  records[name] = fields;
  // A flat numeric record keeps its existing device layout. In a containing record it occupies one leaf.
  if (std::ranges::none_of(fields, [&](auto& field) {
        return field.second->resource() || records.has(field.second->name);
      })) return;
  state[name] = fields;
  auto& layout = layouts[name];
  for (auto& [key, type] : fields) {
    layout.offsets[key] = layout.leaves;
    layout.leaves += leaves(type);
    if (auto inside = layouts.find(type->name)) layout.depth = std::max(layout.depth, inside->depth + 1);
    if (layout.leaves > 256 || layout.depth > 32)
      fail(join(name, " exceeds the composite record limit of 256 leaves or 32 levels"), start);
  }
}

// The path with the separators of the system, without empty and "." components.
static string_view plain(const std::filesystem::path& path) {
  std::filesystem::path result;
  for (const auto& part : path)
    if (!part.empty() && part != ".") result /= part;
  auto name = (result.empty() ? "." : result.make_preferred()).u8string();
  return keep({reinterpret_cast<const char*>(name.data()), name.size()});
}

void Parser::mesh() {
  take("<");
  Mesh mesh{.vertex = kind(), .vertices = {}, .path = {}};
  if (!records.has(mesh.vertex->name)) fail(join("Expected a vertex struct, got ", mesh.vertex));
  take(">");
  auto name = declaration();
  if (recording()) declare(pos - 1, "variable", type("Mesh", mesh.vertex));
  take("=");
  if (accept("load")) {
    take("(");
    auto path = take();
    if (!path.starts_with('"') || path.size() < 3) fail("Expected a mesh path");
    take(")");
    auto file = fromUtf8(path.substr(1, path.size() - 2));
    auto owner = tokens[pos - 2].file->path;
    mesh.path = plain(owner == root ? file : fromUtf8(owner).parent_path() / file);
  } else {
    take("{");
    while (token() != "}") {
      mesh.vertices.push_back(staticValue(mesh.vertex, text("vertex ", mesh.vertices.size(), " of ", name)));
      if (!accept(",")) break;
    }
    take("}");
    if (mesh.vertices.empty() || mesh.vertices.size() % 3) fail(join("Mesh ", name, " requires complete triangles"));
  }
  take(";");
  meshes[name] = mesh;
}

Node Parser::allocation(Type kind, string_view name) {
  if (!accept("(")) fail(join(name, " requires an initializer"));
  const int start = pos;
  const auto form = format;
  if (kind->image()) {
    const bool shadow = kind == DEPTH && word("shadowSize");
    if (shadow || word("size")) take(",");
    Node initial = expr();
    if (initial->type != I32 || (kind == DEPTH && token() != ",")) {
      if (!form.empty() || !among(kind, DEPTH, COLOR)) fail(join(name, " requires two lengths"));
      initial = convert(initial, kind->element);
      if (constant) initial = settled(initial, join("initializer for ", name));
      take(")");
      auto stored = make(BuiltinVar, VOID, {},
                         shadow ? "Surface::Depth32" : kind == DEPTH ? "Surface::Depth" : "Surface::Color");
      return make(Allocate, kind, {number(shadow ? 2048 : 1080), number(shadow ? 2048 : 1440), stored, initial}, name);
    }
    pos = start;
  }
  auto first = site();
  std::vector<Node> sizes;
  while (int(sizes.size()) < kind->rank) {
    if (!sizes.empty()) take(",");
    auto place = site();
    Node size = expr();
    if (constant || !varying(size, records)) size = settled(size, join("array length for ", name));
    sizes.push_back(size);
    int64_t count = 1;
    bool positive = true;
    for (Node s : sizes)
      if (s->op == Literal && s->type == I32) count *= integer(s), positive &= integer(s) > 0;
    if (size->type != I32 || !positive || count >= int64_t(1) << 31)
      fail(join("Invalid array length for ", name), place);
  }
  if (kind->objects()) {
    if (!accept(",")) fail(join(name, " needs an initial ", kind->element, " after the length"));
    Node seed = temporary("vgSeed", {}, kind->element), value = initializer(kind->element);
    take(")");
    Node list = temporary("vgList", {}, kind), i = temporary("vgRow", {}, I32);
    Node create = make(Objects, kind, sizes, text(leaves(kind->element)), {}, first);
    Node loop = make(For, {make(Let, {i, number(0)}), make(Less, BOOL, {i, make(Length, I32, {list})}),
                           make(Assign, {i, make(Add, I32, {i, number(1)})})}, {},
                     {make(Assign, {make(ObjectItem, kind->element, {list, i}, {}, {}, first), seed})});
    return make(Sequence, kind, {list}, {}, {make(Let, {list, create}), make(Let, {seed, value}), loop});
  }
  take(")");
  if (kind->image()) sizes.push_back(make(BuiltinVar, VOID, {}, surface(kind, form)));
  return make(Allocate, kind, sizes, name, {}, first);
}

// The head of a function. Its body is read later.
void Parser::signature() {
  const bool external = accept("extern");
  const auto stage = take(external && !library() ? "cpu" : "");
  std::vector<string_view> modes;
  const Type result = stage == "gpu" && accept("auto") ? automatic : !external && accept("bool") ? BOOL
                      : accept("void") ? VOID : kind(stage);
  const int at = pos;
  auto name = declaration(true);
  const auto index = bindings ? bindings->declarations.size() : 0;
  declare(at, "function", result);
  take("(");
  std::vector<Node> params;
  Set<> writable;
  while (token() != ")") {
    string_view mode;
    if (external && among(token(), "in", "out", "inout")) {
      auto word = take();
      mode = word == "in" ? "read" : word == "out" ? "write" : "read_write";
    }
    const bool any = stage == "gpu" && among(result, automatic, VOID) && accept("auto");
    const Type kind = any ? automatic : this->kind(stage == "gpu" && result == VOID && !external ? "entry" : stage);
    if (external) {
      if (kind->array() == mode.empty()) fail("Only extern array parameters require in, out or inout");
      if (stage != "gpu" && !(kind->name == "Array" ? among(kind->element, I32, F32) : among(kind, I32, F32, STRING)))
        fail(join("Unsupported extern parameter ", kind));
      modes.push_back(mode);
    }
    if (stage == "gpu" && result != VOID && kind->name == "Mesh")
      fail("Storage arguments require a GPU entry function");
    const bool borrow = accept("&");
    auto param = identifier();
    declare(pos - 1, "parameter", kind);
    if (borrow) {
      if (external || !(kind->resource() || state.has(kind->name) || kind == automatic))
        borrowError("Expected an array, mesh or CPU state parameter", site(pos - 1));
      writable.add(param);
    }
    if (std::ranges::any_of(params, [&](Node p) { return p->name == param; }))
      fail(join("Duplicate parameter ", param));
    params.push_back(make(kind->name == "Mesh" ? MeshRef : Var, kind, {}, param));
    if (!accept(",")) break;
  }
  take(")");
  if (!isName(name) && (stage == "cpu" || (params.size() != 2 && (params.size() != 1 || name != "operator-")) ||
                        std::ranges::none_of(params, [&](Node p) { return composite(p->type); })))
    fail(join(name, " expects a GPU function of two operands, at least one of them a struct or a mat4"));
  if (!isName(name) && result == VOID) fail(join(name, " needs a result"));
  if (!library() && (isReserved(name) || (external && name == "main"))) fail(join("Reserved function name ", name));
  name = overload(name, stage, params, (external && stage == "cpu") || name == "main");
  this->writable[name] = writable;
  if (external) {
    if (stage == "gpu" && !instruction(title(name), params)) fail(join("Unknown instruction ", title(name)));
    if (stage == "cpu" && !among(result, VOID, I32, F32, STRING)) fail(join("Unsupported extern result ", result));
    externals[name] = modes;
    signatures[name] = {stage, params, result, pos};
    if (recording()) bindings->declarations[index].start = pos;
    return void(take(";"));
  }
  if (stage == "gpu" && result->resource() && result->name != "Array")
    fail("Only CPU functions return image or mesh storage");
  take("{");
  signatures[name] = {stage, params, result, pos};
  for (int level = 1; level;) {
    auto token = take();
    level += (token == "{") - (token == "}");
  }
  if (recording()) {
    auto& d = bindings->declarations[index];
    d.start = signatures.at(name).start, d.end = pos;
  }
}

void Parser::checkExports(const std::vector<std::string>& wanted) {
  for (auto& name : wanted) {
    auto found = overloads[false].find(name);
    if (found && found->size() > 1) fail(join("An export needs a name of its own, there is ", described(*found)));
    if (!found || !isName(name) || externals.has(name) || NO_METHOD.find(join(" ", name, " ")) != NO_METHOD.npos)
      fail(join("Invalid export ", name));
    auto& [stage, params, result, start] = signatures.at(name);
    auto simple = [](Node p) {
      return among(p->type, I32, F32) ||
             (p->type->array() && p->type->rank == 1 && among(p->type->element, I32, F32));
    };
    if (!among(result, VOID, I32, F32) || (stage == "gpu" && result != VOID) || !std::ranges::all_of(params, simple))
      fail(join("Unsupported export signature for ", name), start - 1);
    exports.add(text(name));
  }
  if (!token().empty()) fail("A module cannot contain top-level loops");
}

Parser::Initializers Parser::parseDeclarations(const std::vector<std::string>& wanted) {
  // Collect signatures before checking bodies so CPU code can call later definitions.
  Initializers init;
  while (!token().empty() && token() != "parallel") {
    vars = scope();
    const bool marked = accept("steady");
    if (marked && (among(token(), "struct", "Mesh", "const", "cpu", "gpu", "extern", "string", "void") ||
                   state.has(token())))
      fail("steady requires a supported global variable or a CPU local", pos - 1);
    if (accept("struct")) {
      record();
    } else if (accept("Mesh")) {
      mesh();
    } else if (among(token(), "Array", "Image", "Images", "Depth")) {
      auto kind = this->kind("", true);
      auto name = declaration();
      declare(pos - 1, "variable", kind, {}, marked);
      declarations[name] = site(pos - 1);
      if (marked) steady[name] = {name, declarations.at(name), true, {}};
      if (accept("=")) {
        auto values = elements(kind);
        if (std::ranges::any_of(walk(values), [](Node n) { return n->op == Call; }))
          fail(join("The elements of ", name, " can only call GPU functions that consist of one return"));
        take(";");
        arrays[name] = {kind, {int64_t(values.size())}};
        init.setup += fill(var(kind, name), values);
        continue;
      }
      if (kind->rank == 1 && accept(";")) {
        arrays[name] = {kind, {}};  // Infer capacity from the defining stream.
        continue;
      }
      auto args = allocation(kind, name)->args;
      take(";");
      std::vector<int64_t> sizes;
      int64_t count = 1;
      for (Node n : args.first(kind->rank)) sizes.push_back(integer(n)), count *= sizes.back();
      auto rest = args.skip(kind->rank);
      arrays[name] = {kind, {count}};
      if (kind->rank > 1) shapes[name] = sizes;
      if (!kind->image()) continue;
      formats[name] = rest[0]->name;
      for (Node color : rest.skip(1)) init.clears.push_back(make(Clear, {var(kind, name), color}));
    } else if (accept("const")) {  // Has no storage. Every use is replaced by the value.
      auto kind = this->kind();
      auto name = declaration();
      declare(pos - 1, "constant", kind);
      take("=");
      scope()[name] = vars[name] = staticValue(kind, name);
      take(";");
    } else if (!among(token(), "cpu", "gpu", "extern")) {
      auto kind = this->kind();
      auto name = declaration();
      declare(pos - 1, "variable", kind, {}, marked);
      if (marked) steady[name] = {name, site(pos - 1), true, {}};
      values[name] = accept("=") ? staticValue(kind, name) : filled(kind, records);
      take(";");
    } else {
      signature();
    }
  }
  if (!wanted.empty()) {
    checkExports(wanted);
  } else if (token() == "parallel") {
    for (auto& [_, its] : signatures)
      if (!library(its.start) &&
          (its.stage == "cpu" || (its.result == VOID && std::ranges::none_of(its.params, [&](Node p) {
             return p->type == automatic;
           }))))
        fail("Cannot mix top-level loops with function entries");
    signatures[""] = {"gpu", {}, VOID, pos};
    declarations[""] = site(int(tokens.size()) - 1);
  }

  for (auto& [name, array] : arrays) globals[name] = var(array.first, name);
  for (auto& [name, value] : values) globals[name] = make(Global, value->type, {}, name);
  for (auto& [name, result] : steady) result.targets = {globals.at(name)};
  constant = false;
  return init;
}

void Parser::parse(const std::vector<std::string>& wanted) {
  auto [clears, setup] = parseDeclarations(wanted);
  if (wanted.empty() && !signatures.has("")) {
    auto main = signatures.find("main");
    if (!main || main->stage != "cpu" || !main->params.empty() || main->result != VOID)
      fail("Expected cpu void main()");
  }
  for (auto& [name, its] : signatures)
    if (!library(its.start)) work.push_back(name);
  for (size_t i = 0; i < work.size(); ++i) parseBody(work[i]);
  function = "", entry = nullptr, pos = int(tokens.size()) - 1;  // Later errors refer to the end of the source.
  if (auto main = functions.find("main"); main && !setup.empty() && exports.empty()) {
    main->body = setup + main->body;
    setup.clear();
  }
  startup = clears + setup;
}

Function Parser::externalFunction(string_view name) const {
  auto& [stage, params, result, start] = signatures.at(name);
  return {stage, params, {}, result, externals.at(name), {}, library(start) ? title(name) : "", {}};
}

void Parser::parseBody(string_view name) {
  const auto [stage, params, result, start] = signatures.at(name);
  if (externals.has(name)) {
    if (stage == "cpu") functions[name] = externalFunction(name);
    return;
  }
  if (result == automatic || std::ranges::any_of(params, [&](Node p) { return p->type == automatic; }))
    return;  // Specialize generic helpers at the call site.
  const bool launch = launched(name);
  auto [own, writable] = enter(name);
  if (launch) resultEntry(name, own, result, writable);
  else functions[name] = definition(name, own, writable);
}

Program Parser::bind(bool fuse) {
  checkRecursion(*this);
  checkBorrows(*this);
  // Capture whole-result calls before inlining can erase them or argument ordering can introduce temporaries.
  if (!steady.empty()) {
    for (auto& [_, fn] : functions) {
      if (fn.stage != "cpu") continue;
      for (Node s : walk(fn.body)) {
        if (!is(s, Let, Assign)) continue;
        Node target = s->args[0], value = s->args[1];
        if (!is(target, Var, Global) || !steady.has(target->name)) continue;
        if (value->op == Cast && !value->site) value = value->args[0];  // Implicit int-to-float conversion.
        if (value->op != Call || !value->site) continue;
        if (auto origin = origins.find(value->name)) names[value->name] = title(origin->first);
        int outputs = state.has(value->type->name) ? int(leaves(value->type)) : 0;
        steadyCalls[value->site] = {target->name, value->name, {}, {}, outputs,
                                    {value->args.begin(), value->args.end()}, s->op == Let};
      }
    }
  }
  inlineCalls(functions, reserved, state, steadyCalls);
  // Fix the order of evaluation before bindValues splits CPU records into their fields.
  orderValues(functions, reserved, state);
  bindValues(*this);
  auto library = expansions();
  return program(fuse, library);
}

Program Parser::program(bool fuse, const Table<Function>& library) const {
  Program result;
  result.arrays = arrays, result.values = values, result.functions = functions;
  for (auto& [name, fields] : records)
    if (!state.has(name)) result.records[name] = fields;
  result.meshes = meshes, result.merge = fuse, result.exports = exports, result.files = files, result.shapes = shapes;
  result.formats = formats, result.names = names, result.declarations = declarations, result.reserved = reserved;
  result.library = library, result.startup = startup;
  result.steady = steady, result.steadyCalls = steadyCalls;
  return result;
}

// The library functions that later passes need, each expanded once with placeholders for its arguments.
Table<Function> Parser::expansions() const {
  Set<> needed;
  Table<Function> found;
  for (auto& [_, fn] : functions)
    for (Node step : fn.entry() ? Nodes(fn.body) : Nodes()) {
      if (step->op == Filter)
        for (string_view name : {"vgCompact", "vgCount", "vgEmpty", "vgScan"}) needed.add(name);
      else if (is(step, Scan, Reduce) && step->name == "sum" && step->args.back()->type == I32)
        needed.add(vg::definition(step));
    }
  for (auto name : needed) {
    auto own = apart();
    own.stage = "gpu", own.result = VOID;
    // These names can repeat, because each use of an expansion renames its temporaries.
    std::erase_if(own.reserved, [](string_view word) { return word.starts_with("vg_"); });
    std::vector<Node> args;
    for (Node p : own.signatures.at(own.shipped(name)).params) {
      const Type element = p->name == "flags" ? BOOL : I32;
      args.push_back(var(p->type == I32 ? I32 : arrayOf(element), text("@", p->name)));
    }
    auto body = own.standard(name, args).steps;
    found[name] = {"gpu", args, body, VOID, {}, {}, {}, {}};
    for (Node n : walk(body))
      if (n->op == Call) found[n->name] = own.functions.at(n->name);
  }
  return found;
}

// Start the body of a function in a scope of its own.
std::pair<std::vector<Node>, Set<>> Parser::enter(string_view name) {
  auto its = signatures.at(name);
  stage = its.stage, result = its.result, pos = its.start;
  auto origin = origins.find(name);
  function = origin ? origin->first : name;
  uses = usesOf(name);
  constant = false, entry = entries.get(name), depth = 0;
  vars = scope();
  Set<> writable;
  for (Node& p : its.params) {
    const auto source = p->name;
    // Rename a parameter that hides a global, because a helper expanded in this body can still use the global.
    p = replace(p, {.name = globals.has(source) || meshes.has(source) ? temporary(source, {}, p->type)->name : source});
    if (auto borrowed = this->writable.find(name); borrowed && borrowed->has(source)) writable.add(p->name);
    vars[source] = p;
  }
  if (origin)
    for (auto& [param, value] : origin->second) vars[param] = value;
  readonly = {};
  for (auto& [variable, value] : vars)
    if (!value->type->array()) readonly.add(variable);
  fragment = {};
  return {its.params, writable};
}

Function Parser::definition(string_view name, const std::vector<Node>& params, const Set<>& writable) {
  std::vector<Node> body;
  if (stage == "gpu" && result == VOID) {
    body = gpuBody(name);
    if (body.empty()) fail("Expected parallel for");
  } else {
    // Whole-array results go through resultEntry instead. Only element calls own their parameters.
    if (stage == "gpu")
      for (Node p : signatures.at(name).params) {
        auto kind = vars.at(p->name)->type;
        if (isElement(kind)) readonly.erase(p->name);
      }
    while (!accept("}")) body.push_back(statement());
  }
  if (result != VOID && !ends(body, Return)) fail(join("Missing return from ", name));
  Function fn{stage, params, body, result, {}, writable, {}, {}};
  if (stage == "gpu" && result != VOID && !trial) {
    // Keep formal inputs immutable even after inlining. Bind only written ones to a private local.
    Set<> assigned;
    for (Node s : walk(body))
      if (s->op == Assign) assigned.add(assignedVariable(s)->name);
    std::vector<Node> locals;
    for (Node& p : fn.params)
      if (assigned.has(p->name)) {
        Node arg = temporary(join("vgArg_", p->name), {}, p->type);
        locals.push_back(make(Let, {p, arg}));
        p = arg;
      }
    if (!locals.empty()) fn.body = locals + Nodes(body);
  }
  return fn;
}

namespace {
struct Launch {};  // Thrown by a trial if the function needs a launch of its own.
struct Undecided {  // Thrown by a trial if the function calls another one that must be tried first.
  string_view name;
};
}

// Returns true if this function has a result and needs a launch of its own. Otherwise its calls are ordinary calls or
// are expanded. The overloads that the body calls depend on types, so a copy of the parser tries to parse the body.
bool Parser::launched(string_view name) {
  auto& its = signatures.at(name);
  if (its.stage == "cpu" || constant || externals.has(name) || among(its.result, VOID, automatic)) return false;
  if (auto known = launches.find(name)) return *known;
  if (trial) throw Undecided{name};
  for (std::vector waiting{name}; !waiting.empty();) {  // An explicit stack, so long chains of calls do not recurse.
    try {
      launches[waiting.back()] = tried(waiting.back());
      waiting.pop_back();
    } catch (const Undecided& callee) {
      if (std::ranges::count(waiting, callee.name)) launches[callee.name] = false;  // Recursion is an error anyway.
      else waiting.push_back(callee.name);
    }
  }
  return launches.at(name);
}

// Returns true if the result is an array or the body needs a launch.
bool Parser::tried(string_view name) const {
  auto& its = signatures.at(name);
  if (its.result->array()) return true;
  auto other = apart();
  other.trial = true;
  try {
    auto [params, writable] = other.enter(name);
    other.definition(name, params, writable);
  } catch (const Launch&) {
    if (!among(its.result, I32, F32)) fail("Expected an array or scalar GPU result", its.start - 1);
    return true;
  }
  return false;
}

// A copy of this parser that can parse further functions. It shares the Uses lists. Its other changes do not affect
// this parser.
Parser Parser::apart() const {
  auto result = *this;
  result.context = {}, result.callers = {}, result.expanding = {}, result.looping = {};
  return result;
}

void Parser::needsLaunch() const {
  if (trial) throw Launch{};
}

// The images of target(a, b, z): colors first, then at most one depth.
std::vector<Node> Parser::target() {
  std::vector<Node> targets;
  while (targets.empty() || accept(",")) {
    const bool in = word("in"), smooth = !in && word("smooth");
    if (smooth) take("(");
    if (!in) checkWritable(token());
    Node image = imageArgument(nullptr);
    if (smooth) take(")");
    if (std::ranges::any_of(targets, [](Node t) { return t->type == DEPTH; }) ||
        ((in || smooth) && in != (image->type == DEPTH)))
      fail("Expected target(color, ..., depth) with at most one depth, which can be marked in");
    targets.push_back(in || smooth ? make(in ? In : Smooth, image->type, {image}) : image);
  }
  if (targets[0]->op == In) fail("A draw needs an image to write");
  Set<Code> marks;
  Set<Node> images;
  for (Node t : targets) {
    images.add(t);
    if (t->type != DEPTH) marks.add(t->op);
  }
  if (marks.size() > 1) fail("Mark all colors smooth or none");
  if (images.size() < targets.size()) fail("The same image is named twice");
  return targets;
}

Node Parser::temporary(string_view name, std::optional<Size> capacity, Type kind) {
  name = vg::fresh(reserved, vg::keep(name));
  if (capacity) arrays[name] = {kind, *capacity};
  return var(kind, name);
}

// A temporary for something in the source. Messages show `meaning`, or if it is empty the name without vg_.
Node Parser::local(string_view name, std::optional<Size> capacity, Type kind, string_view meaning) {
  Node result = temporary(name, capacity, kind);
  names[result->name] = !meaning.empty() ? meaning : vg::keep(name.starts_with("vg_") ? name.substr(3) : name);
  return result;
}

// Split a GPU function that needs a launch: a GPU entry computes the result, and a CPU function with the original name
// allocates the result, calls the entry and returns.
void Parser::resultEntry(string_view name, const std::vector<Node>& params, Type result, const Set<>& writable) {
  auto kind = result->array() ? result : arrayOf(result);
  Node to = local(join("vgOut_", name), {}, kind, text("the result of ", name));
  auto entry = temporary(join("vgRun_", name), {})->name;
  this->result = VOID;
  auto body = gpuBody(name, to, !result->array());
  auto all = params + Nodes{to};
  auto outputs = writable;
  outputs.add(to->name);
  std::vector<Node> size{number(1)};
  Node value = to;
  if (result->array()) {
    Node origin = body.back()->args[1];  // The last step makes the result from this array.
    if (kind->rank > 1) size = axes(shape(origin));
    else size = {make(Capacity, I32, {origin})};
  } else {
    value = make(Load, result, {to, number(0)});
  }
  Node alloc = make(Let, {to, make(Allocate, kind, size, to->name)});
  functions[entry] = {"gpu", all, body, VOID, {}, outputs, {}, {}};
  functions[name] = {"cpu", params, {alloc, make(Call, all, entry), make(Return, {value})}, result, {}, writable,
                     {}, {}};
  if (result->array()) functions[name].output = to->name;
}

std::vector<Node> Parser::gpuBody(string_view name, Node output, bool scalar) {
  std::vector<Node> body;
  depth = 1;  // Each step has the nesting depth of a statement.
  while (!token().empty() && (name.empty() || !accept("}"))) {
    if (token() == "steady" && isName(ahead())) fail("steady requires a global or CPU local variable");
    if (token() == "parallel") {
      std::vector<Node> before;
      Node loop = parallel(before);
      before.push_back(loop);
      body += before;
    } else if (accept("return")) {
      if (!output) fail("A GPU entry requires an output to return a stream");
      body += steps(streamAssignment(output, scalar));
      take("}");
      return body;
    } else if (among(token(), "int", "float")) {
      auto kind = this->kind();
      auto name = identifier();
      fresh(name, kind);
      take("=");
      Node slot = local(join("vg_", name), Size{1}, arrayOf(kind));
      body += steps(streamAssignment(slot, true));
      vars[name] = make(Load, kind, {slot, number(0)});
    } else if (token() == "Array") {
      auto kind = this->kind();
      auto name = identifier();
      auto place = site(pos - 1);
      fresh(name, kind);
      if (kind->rank > 1) fail("A temporary with several dimensions requires CPU scope");
      if (accept("=")) {
        Node var = local(join("vg_", name), {}, kind);
        arrays[var->name] = {kind, {}};
        declarations[var->name] = place;
        body += steps(streamAssignment(var));
        vars[name] = var;
        continue;
      }
      Node size = allocation(kind, name)->args[0];
      take(";");
      Node var = vars[name] = local(join("vg_", name), {}, kind);
      arrays[var->name] = {kind, {}};
      if (size->op == Literal) arrays[var->name].second.number = integer(size);
      declarations[var->name] = place;
      if (size->op == Length)
        body.push_back(make(Map, {var, size->args[0], filled(kind->element, records)}, "declared", {}, place));
      else if (size->op != Literal)
        body.push_back(make(Declared, {var, size}, "declared", {}, place));
    } else if (among(token(), "for", "while", "if", "Image", "Images", "Mesh") || isName(ahead())) {
      fail(join("Between its parallel loops a GPU entry allows declarations of int, float and Array, "
                "stream assignments and calls of GPU regions, got ", token()));
    } else if (ahead() == "(") {
      regionCall = pos;
      auto call = assignment();
      take(";");
      if (call.value) fail("Expected an expandable GPU function");
      body += call.steps;
    } else {
      body += steps(streamAssignment());
    }
  }
  if (output) fail(join("Missing return from ", name));
  return body;
}

std::vector<Node> Parser::steps(Called step) {
  Node value = step.value;
  if (!value) return step.steps;
  // Store the result of a filter in a temporary first, so that length inference treats named and inline filters alike.
  Node origin = value->args[1];
  if (origin->op != Filter) return {value};
  Node to = local(join("vgFiltered_", value->args[0]->name), {}, origin->args[0]->type, "the result of filter");
  declarations[to->name] = origin->site ? origin->site : value->site;
  arrays[to->name] = {to->type, {}};
  Table<Node, Node> bindings;
  bindings[origin] = to;
  return {make(Filter, Nodes{to} + origin->args), substitute(value, bindings)};
}

Node Parser::located(Node node, int start) const { return node->site ? node : replace(node, {.site = site(start)}); }

Called Parser::streamAssignment(Node to, bool scalar) {
  const int start = pos;
  auto step = [&](Code op, Nodes args, string_view name = {}) -> Called {
    return {located(make(op, args, name), start)};
  };
  fragment = {};
  if (!to) {
    auto name = identifier();
    checkWritable(name);
    to = variable(name);
    if (!function.empty() && isElement(to->type) && to->op != Global &&
        std::ranges::any_of(signatures.at(function).params, [&](Node p) { return p->name == name; }))
      fail(join("Cannot assign to ", name, " in a GPU entry. Copy it to a local variable inside the loop"), site(start));
    take("=");
  }
  if (to->type->image()) fail("Copy an image in CPU scope or in a loop over both lengths");
  const bool array = to->type->array();
  const Type kind = scalar && array ? to->type->element : to->type;
  Node value;
  if (ahead() == "(" && std::ranges::any_of(visible(token()), [&](string_view f) { return launched(f); })) {
    auto called = call(identifier(), to, kind);
    if (!called.value) {
      take(";");
      return called;
    }
    value = operators(fields(called.value));
  } else {
    value = expr();
  }
  take(";");
  const auto place = site(start);  // For errors, because the current token already belongs to the next statement.
  if ((scalar || (to->op == Global && among(kind, I32, F32))) && value->op != Aggregate)
    return {located(scalarStep(to, convert(value, kind, place)), start)};
  if (value->type->array() && value->type == to->type) value = stream(value);
  if (array && !scalar &&
      std::ranges::any_of(value->args.drop(1), [&](Node a) { return a->type->rank != to->type->rank; }))
    fail(join("Expected ", to->type->rank, "-dimensional inputs"), place);
  if (value->op == Aggregate) {
    auto all = Nodes{to} + value->args;
    if (value->name == "scan" && array && !scalar) {
      all.back() = convert(all.back(), to->type->element, place);
      return step(Scan, all, "sum");
    }
    if (value->name != "scan" && (scalar || to->op == Global)) {
      all.back() = convert(all.back(), kind, place);
      return step(Reduce, all, value->name);
    }
    fail("Expected an Array for scan or a scalar for reduction", place);
  }
  if (!array) fail("Expected an Array map, scan or scalar reduction", place);
  if (value->op == Filter) {
    if (to->type != value->args[0]->type)
      fail(join("filter preserves the input element type, expected ", value->args[0]->type), place);
    return step(Filter, Nodes{to} + value->args);
  }
  if (value->op != Stream || value->args[0]->type->name == "Mesh") fail("Expected map over an Array", place);
  auto all = Nodes{to} + value->args;
  all.back() = convert(all.back(), to->type->element, place);
  return step(Map, all);
}

Node Parser::parallel(std::vector<Node>& before) {
  const int start = pos;
  fragment = {};
  take("parallel"), take("for"), take("(");
  const bool automatic = accept("auto");
  if (!automatic) take("int");
  const int first = pos;
  std::vector names{identifier()};
  while (!automatic && accept(",")) {
    take("int");
    auto name = identifier();
    if (std::ranges::count(names, name)) fail(join("Loop variable ", name, " is repeated"), pos - 1);
    names.push_back(name);
  }
  take(":");
  auto place = site();
  std::vector<Node> targets, args;
  Code op = Parallel;
  Type kind = I32;
  string_view mesh;
  if (accept("range")) {
    take("(");
    std::vector sizes{expr()};
    while (accept(",")) sizes.push_back(expr());
    if (std::ranges::any_of(sizes, [](Node n) { return n->type != I32; }))
      fail("range expects an integer value or array.length()");
    if (sizes.size() != names.size() || sizes.size() > 3)
      fail("range expects one length for each of 1 to 3 loop variables");
    take(")");
    for (Node& n : sizes)
      if (!whole(n) && !is(n, Global, Load, Length, Axis)) n = save(n, before, place);
    args = {sizes.size() == 1 ? sizes[0] : make(Range, I32, sizes, {}, {}, place)};
  } else {
    if (!automatic) fail("Expected auto for mesh or raster iteration");
    mesh = token();
    Node source = expr();
    kind = source->type->element;
    if (source->op == Coverage) {
      op = Coverage;
      args.assign(source->args.begin(), source->args.end());
      targets.assign(args.begin() + 2, args.end());
      outputs.clear();
      for (Node t : targets)
        if (t->type != DEPTH) outputs.push_back(t->type->element);
    } else if (source->op == Stream && source->args[0]->op == MeshRef && source->args[1]->op == Input) {
      op = Vertices, args = {source->args[0]};
    } else {
      fail("Expected writable mesh vertices or fragments");
    }
  }
  take(")");
  // A caller's array can have the same name as a library loop index.
  Node index;
  if (names.size() > 1) {
    std::vector<Node> parts;
    for (auto name : names) parts.push_back(expanding.empty() ? var(I32, name) : temporary(join("vg_", name), {}, I32));
    index = make(Index, type("@index", nullptr, int(names.size())), parts);
  } else {
    index = !expanding.empty() && op == Parallel ? make(BuiltinVar, I32, {}, "vgIndex") : var(kind, names[0]);
  }
  fragment = targets.empty() ? Node{} : index;
  readonly = {};
  for (auto& [name, value] : vars)
    if (!value->type->array()) readonly.add(name);
  Table<Node> bindings;
  auto parts = axes(index);
  for (size_t i = 0; i < names.size(); ++i) {
    bindings[names[i]] = parts[i];
    declare(first + 3 * int(i), "variable", parts[i]->type);
    if (op != Vertices) readonly.add(names[i]);
  }
  auto outer = std::exchange(looping, "parallel");
  auto body = skip(region(bindings));
  closeScope(first);
  looping = outer;
  if (op == Vertices && updates(make(op, {index}, {}, body))) checkWritable(mesh);
  if (!targets.empty()) {
    auto emits = walk(body), last = endings(body);
    std::erase_if(emits, [](Node n) { return n->op != Emit; });
    std::erase_if(last, [](Node s) { return !s || s->op != Emit; });
    if (emits.empty() || emits.size() != last.size() || !ends(body, Emit, Discard))
      fail("Every path through a fragment ends in one emit(), over(), add() or discard");
    if (std::ranges::any_of(emits, [&](Node n) { return n->name != emits[0]->name; }))
      fail("A draw uses only one of emit(), over() and add()");
    Node vertex = args[1];
    if (outputs.empty() && same(body, emits))  // A pixel computes nothing, so the draw needs no attributes.
      args[1] = vertex = replace(vertex, {.args = vertex->args.first(1)});
    Set<Node> instances;
    for (Node n : walk(vertex))
      if (n->op == Instance) instances.add(n->args[0]);
    if (instances.size() > 1) fail("A draw requires a single instance domain");
  }
  return located(make(op, Nodes{index} + args, {}, body), start);
}

// Replace each continue of a parallel loop by branches, so that later checks find its condition in an If.
std::vector<Node> Parser::skip(Nodes body, Node done) {
  std::vector<Node> before;
  for (size_t k = 0; k < body.size(); ++k) {
    Node s = body[k];
    if (s->op == Continue) {
      if (done) before.push_back(make(Assign, {done, literal(BOOL, "true")}));
      return before;
    }
    if (!skips({s})) {
      before.push_back(s);
      continue;
    }
    auto [yes, no] = branches(s);
    auto rest = body.skip(k + 1);
    if (!yes.empty() && yes.back()->op == Continue && no.empty()) {
      auto arms = skip(yes, done);
      arms += other(rest, done);
      before.push_back(replace(s, {.body = arms}));
      return before;
    }
    if (!done) {
      done = temporary("vgDone", {}, BOOL);
      before.push_back(make(Let, {done, literal(BOOL, "false")}));
    }
    auto arms = skip(yes, done);
    arms += other(no, done);
    before.push_back(replace(s, {.body = arms}));
    if (!rest.empty()) before.push_back(make(If, {make(Not, BOOL, {done})}, {}, skip(rest, done)));
    return before;
  }
  return before;
}

std::vector<Node> Parser::other(Nodes body, Node done) {
  if (body.empty()) return {};
  return {make(Else, Nodes(), {}, skip(body, done))};
}

std::vector<Node> Parser::region(const Table<Node>& bindings) {
  const int start = pos;
  auto outer = vars;
  for (auto& [name, value] : bindings) {
    if (outer.has(name)) fail(join("Index ", name, " hides another variable"));
    vars[name] = value;
  }
  std::vector<Node> body;
  if (accept("{"))
    while (!accept("}")) body.push_back(statement());
  else
    body.push_back(statement());
  closeScope(start);
  vars = std::move(outer);
  return body;
}

std::vector<Node> Parser::loopBody() {
  auto outer = std::exchange(looping, "sequential");
  auto body = region();
  looping = outer;
  return body;
}

Node Parser::convert(Node value, Type target, const Site* site) const {
  if (value->type == target) return value;
  if (value->type == I32 && target == F32) return make(Cast, target, {value});
  fail(join("Expected ", target, ", got ", value->type), site);
}

// Calls the operator function for a struct or matrix operand. Returns an empty node if there is no such operand or no
// such function. The caller then uses the operator of the language.
Node Parser::operatorCall(string_view name, Nodes args, int at) {
  if (std::ranges::none_of(args, [&](Node a) { return composite(a->type); })) return {};
  auto family = join("operator", name);
  if (bindings) bindings->operators.push_back(family);
  auto functions = visible(family);
  if (functions.empty()) return {};
  auto known = resolve(functions, args);
  if (known.empty()) unfit(functions, args);
  if (recording()) refer(at, {}, signatures.at(known).start);
  return invoke(known, args, {}, site(pos - 1)).value;
}

Node Parser::binary(string_view op, Node left, Node right, int at) {
  if (Node value = operatorCall(op, {left, right}, at)) return value;
  if (left->op == Aggregate || right->op == Aggregate) fail("Save the result over the whole array in a variable first");
  if (left->type == BOOL && right->type == BOOL && among(op, "==", "!="))
    left = make(Cast, I32, {left}), right = make(Cast, I32, {right});
  const Type a = left->type, b = right->type;
  if (among(op, "&&", "||")) {
    if (a != BOOL || b != BOOL) fail(join(op, " requires boolean operands"));
    // Keep the right operand lazy, including any external calls.
    if (op == "&&") return make(Select, BOOL, {left, right, literal(BOOL, "false")});
    return make(Select, BOOL, {left, literal(BOOL, "true"), right});
  }
  const Code code = *vg::code(op);
  const bool compares = precedence(op) < SUM;
  if (among(op, "%", "&", "|", "^", "<<", ">>")) {
    if (a != I32 || b != I32) fail(join(op, " requires integer operands"));
    return make(code, I32, {left, right});
  }
  if (a == STRING && b == STRING && among(op, "+", "==", "!="))
    return make(code, op == "+" ? STRING : BOOL, {left, right});
  if (width(a) || width(b)) {
    const Type kind = width(a) ? a : b;
    if (compares || !among(a, kind, I32, F32) || !among(b, kind, I32, F32)) fail(join("Invalid ", a, " ", op, " ", b));
    auto real = [&](Node v) { return v->type == I32 ? convert(v, F32) : v; };
    return make(code, kind, {real(left), real(right)});
  }
  if (!among(a, I32, F32) || !among(b, I32, F32)) fail(join("Invalid operands of ", op));
  const Type kind = among(F32, a, b) ? F32 : I32;
  return make(code, compares ? BOOL : kind, {convert(left, kind), convert(right, kind)});
}

Node Parser::variable(string_view name, bool target) {
  const int start = pos - 1;
  if (fragment && name == fragment->name && ahead() == "pixel") {
    refer(start);
    auto record = records.find(fragment->type->name);
    if (!record || !record->has("pixel")) {
      pos += 2;
      return member(make(BuiltinVar, VEC4, {}, "gl_FragCoord"), "xy", records, failing());
    }
  }
  auto found = vars.find(name);
  if (!found) {
    if (auto mesh = library() ? nullptr : meshes.find(name)) {
      refer(start);
      uses->push_back({name});
      return make(MeshRef, type("Mesh", mesh->vertex), {}, name);
    }
    if (auto functions = visible(name); !functions.empty()) {
      Node value = make(FunctionRef, type("Function"), {}, listed(functions, " "));
      if (recording()) {
        if (functions.size() == 1) refer(start, {}, signatures.at(functions[0]).start);
        else bindings->arguments.emplace_back(value, start);
      }
      return value;
    }
    renamed(name, start);
    if (constant && isName(name)) fail(join("A constant expression cannot read ", name), start);
    fail(join(isName(name) ? "Unknown variable " : "Expected an expression, got ", name), start);
  }
  refer(start);
  Node value = *found;
  auto global = globals.find(name);
  if (global && global->at == value.at && value->type->resource() &&
      std::ranges::none_of(signatures.at(function).params, [&](Node p) { return p->name == name; }))
    uses->push_back({name});
  for (;;) {
    if (state.has(value->type->name) && accept(".")) {
      refer(pos, value->type->name);
      value = member(value, identifier(), records, failing());
    } else if (value->type->objects() && token() == "[") value = arraySuffix(value, start, target);
    else break;
  }
  if (value->op == Stream && value->args.size() == 2 && value->args[0]->type->array()) {
    Node source = value->args[0], item = arraySuffix(source, start);
    if (item->op != Load) return same(item, source) ? value : item;
    Table<Node, Node> bindings;
    bindings[element(source)] = item;
    return substitute(value->args[1], bindings);
  }
  return arraySuffix(value, start, target);
}

void Parser::renamed(string_view name, int at) const {
  if (auto other = replaced(name); !other.empty()) fail(join(name, " is now ", other), at);
}

Node Parser::arraySuffix(Node value, int start, bool target) {
  const Type kind = value->type;
  if (kind->objects() && accept("[")) {
    Node index = convert(expr(), I32);
    take("]");
    return make(ObjectItem, kind->element, {value, index}, {}, {}, site(start));
  }
  if (kind->name == "Images" && accept("[")) {
    value = make(Layer, type("Image", kind->element, 2), {value, convert(expr(), I32)}, {}, {}, site(start));
    take("]");
    return arraySuffix(value, start);
  }
  if (kind->image() && stage == "cpu" && token() == "[")
    fail("CPU code cannot index an image, copy the pixels to an array first");
  if (kind != STRING && accept("[")) {
    std::vector items{expr()};
    while (accept(",")) items.push_back(expr());
    if (!kind->array() || std::ranges::any_of(items, [](Node i) { return i->type != I32; }))
      fail(join("Invalid array index for ", value->name));
    if (stage == "cpu" && kind->name == "Array" && int(items.size()) < kind->rank) {
      take("]");
      for (Node i : items)
        value = make(Slice, arrayOf(kind->element, value->type->rank - 1), {value, i}, {}, {}, site(start));
      return arraySuffix(value, start, target);
    }
    if (int(items.size()) != kind->rank)
      fail(join(value->name, " expects ", kind->rank, " subscripts, got ", items.size()));
    take("]");
    // A store captures all coordinates before checking the current root. For a read, keep the earlier
    // selection whenever evaluating a later subscript might fail, observe state or change the root.
    auto simple = [](Node n) { return is(n, Literal, Var) || computes(n->op); };
    while (value->op == Layer || (value->op == Slice && (target || std::ranges::all_of(walk(items), simple))))
      items.insert(items.begin(), value->args[1]), value = value->args[0];
    Node index = items.size() == 1 ? items[0] : make(Index, type("@index", nullptr, int(items.size())), items);
    return make(Load, kind->element, {value, index}, {}, {}, site(start));
  }
  if (!(kind->array() || kind->objects()) || !accept(".")) return value;
  auto word = take();
  if (kind->image() && among(word, "level", "levels")) {
    if (stage != "cpu") fail(join(word, " requires CPU code"), pos - 1);
    take("(");
    if (word == "levels") {
      take(")");
      return make(Levels, I32, {value});
    }
    value = make(Level, kind, {value, convert(expr(), I32)}, {}, {}, site(start));
    take(")");
    return arraySuffix(value, start);
  }
  if (word != "length") fail(join("Expected length, got ", word), pos - 1);
  take("(");
  auto axis = token() == ")" ? "" : take();
  if (!axis.empty() && (axis.size() != 1 || axis[0] < '0' || axis[0] >= '0' + kind->rank))
    fail(join(value->name, " has no axis ", axis), pos - 1);
  take(")");
  if (value->op == Layer && stage == "gpu") {
    // One Axis keeps the layer as an operand, so that its index is checked. All layers have the same size.
    auto place = site(start);
    Node sides[] = {make(Axis, I32, value->args, "1", {}, place), make(Axis, I32, value->args, "2", {}, place)};
    if (!axis.empty()) return sides[axis[0] - '0'];
    return make(Mul, I32, {sides[0], replace(sides[1], {.args = value->args.first(1)})});
  }
  if (!axis.empty() && kind->rank > 1) return make(Axis, I32, {value}, axis);
  return make(Length, I32, {value});
}

Node Parser::fields(Node base) {
  if (base->type->objects() && among(token(), "[", ".")) base = arraySuffix(base, pos - 1);
  for (bool index; (index = base->type == STRING && accept("[")) || accept(".");) {
    if (base->type == STRING) {
      auto place = site(pos - 1);
      std::vector args{base};
      if (index) args.push_back(convert(expr(), I32));
      else take("length"), take("(");
      take(index ? "]" : ")");
      base = make(Builtin, I32, args, index ? "textAt" : "textLength", {}, place);
    } else if (base->type->name == "Mesh" && accept("vertices")) {
      base = stream(base);
    } else {
      refer(pos, base->type->name);
      base = member(base, identifier(), records, failing());
      if (base->type->array() || base->type->objects()) base = arraySuffix(base, pos - 1);
    }
  }
  return base;
}

std::vector<Node> Parser::elements(Type kind) {
  if (kind->rank > 1 || (kind->name != "Array" && !kind->objects())) fail("Only a one-dimensional Array has a list of elements");
  take("{");
  std::vector<Node> values;
  while (token() != "}") {
    values.push_back(initializer(kind->element));
    if (!accept(",")) break;
  }
  take("}");
  if (values.empty()) fail("An Array needs at least one element");
  return values;
}

std::vector<Node> Parser::fill(Node array, Nodes values) const {
  std::vector<Node> result;
  for (Node value : values) result.push_back(make(Store, {array, number(int64_t(result.size())), value}));
  return result;
}

Node Parser::initializer(Type kind) {
  if ((kind->array() || kind->objects()) && stage == "cpu" && token() == "{") {
    auto site = this->site();
    auto values = elements(kind);
    Node list = temporary("vgList", {}, kind);
    if (kind->objects()) {
      Node create = make(Objects, kind, {number(values.size())}, text(leaves(kind->element)), {}, site);
      std::vector<Node> init{make(Let, {list, create})};
      for (size_t i = 0; i < values.size(); ++i)
        init.push_back(make(Assign, {make(ObjectItem, kind->element, {list, number(i)}, {}, {}, site), values[i]}));
      return make(Sequence, kind, {list}, {}, init);
    }
    Node alloc = make(Let, {list, make(Allocate, kind, {number(int64_t(values.size()))}, list->name)});
    return make(Sequence, kind, {list}, {}, Nodes{alloc} + fill(list, values));
  }
  if (auto record = records.find(kind->name); record && accept("{")) {
    std::vector<Node> args;
    for (auto& [_, type] : *record) {
      if (!args.empty()) take(",");
      args.push_back(initializer(type));
    }
    take("}");
    return make(Construct, kind, args);
  }
  return convert(expr(), kind);
}

Node Parser::staticValue(Type kind, string_view name) {
  return settled(initializer(kind), join("initializer for ", name));
}

// Evaluates an expression that must be constant. Reports an error if it has no constant value.
Node Parser::settled(Node value, string_view role) const {
  try {
    return filled(value->type, records, vg::constant(value, records));
  } catch (const NoValue& error) {
    fail(join("Invalid ", role, ": ", error.reason), error.site);
  }
}

// Evaluates a constant expression. Returns any other expression, or one without a valid result, unchanged.
Node Parser::computed(Node value) const {
  try {
    return filled(value->type, records, vg::constant(value, records));
  } catch (const NoValue&) {
    return value;
  }
}

Node Parser::nested(auto parse) {
  if (depth > NESTING) fail(join("Nested deeper than ", NESTING, " levels"));
  if (total > CALLED) fail("These calls are nested too deeply");
  ++depth, ++total;
  Node result = parse();
  --depth, --total;
  return result;
}

// The text between the quotes with its escapes replaced. Returns std::nullopt if it contains a control character, an
// invalid escape or \u0000.
static std::optional<std::string> unescaped(string_view token) {
  std::string result;
  auto unit = [&](size_t at) {
    unsigned code = 0;
    auto digits = token.substr(std::min(at, token.size()), 4);
    auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), code, 16);
    return error == std::errc() && end == digits.data() + 4 ? code : 0;
  };
  for (size_t i = 1; i + 1 < token.size(); ++i) {
    if (static_cast<unsigned char>(token[i]) < ' ') return {};
    if (token[i] != '\\') {
      result += token[i];
      continue;
    }
    constexpr string_view NAMES = "\"\\/bfnrt", VALUES = "\"\\/\b\f\n\r\t";
    const char name = token[++i];
    if (auto known = NAMES.find(name); known != NAMES.npos) {
      result += VALUES[known];
      continue;
    }
    char32_t code = name == 'u' ? unit(i + 1) : 0;
    i += 4;
    if (code >= 0xD800 && code < 0xDC00) {
      const auto low = token.substr(std::min(i + 1, token.size())).starts_with("\\u") ? unit(i + 3) : 0;
      code = low >= 0xDC00 && low < 0xE000 ? 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00) : 0;
      i += 6;
    } else if (code >= 0xDC00 && code < 0xE000) {
      code = 0;
    }
    if (!code) return {};
    append(result, code);
  }
  return result;
}

Node Parser::primary(bool layers) {
  return nested([&] {
    auto token = take();
    Node value;
    if (token == "&") borrowError("A writable borrow is only valid as a call argument", site(pos - 1));
    if (token == "(") {
      value = expr();
      take(")");
    } else if (token == "-") {
      const int at = pos - 1;
      value = expr(UNARY);
      Node own = operatorCall("-", {value}, at);
      if (!own && !among(value->type, I32, F32) && !width(value->type)) fail("Expected number");
      value = own ? own : make(Neg, value->type, {value});
    } else if (among(token, "!", "~")) {
      const Type kind = token == "!" ? BOOL : I32;
      value = make(token == "!" ? Not : BitNot, kind, {expr(UNARY)});
      if (value->args[0]->type != kind)
        fail(join(token, " requires ", token == "!" ? "a boolean" : "an integer", " operand"));
    } else if (token.starts_with('"')) {
      if (stage != "cpu") fail("String literals require CPU scope", pos - 1);
      auto text = unescaped(token);
      if (!text) fail("Expected a UTF-8 string without NUL", pos - 1);
      value = literal(STRING, *text);
    } else if (token.find_first_of("0123456789") == (token[0] == '.')) {
      const bool integral = token.find_first_not_of("0123456789") == token.npos;
      const double number = parsed(token);
      if (integral && number >= 0x1p31) fail("Integer outside i32 range");
      if (std::isinf(number)) fail("Numbers must be finite");
      value = literal(integral ? I32 : F32, token);
    } else if (among(token, "true", "false")) {
      value = literal(BOOL, token);
    } else if (records.has(token) && this->token() == "{") {
      refer(pos - 1);
      if (state.has(token) && stage != "cpu") fail("Records containing arrays require CPU scope");
      value = initializer(type(token));
    } else if (this->token() == "(") {
      value = call(token).value;
      if (!value || value->type == VOID) fail(join(token, " has no return value"));
    } else {
      value = variable(token);
      if (value->op == Layer && stage == "gpu" && !layers)
        fail(join("Sample ", value->args[0]->name, "[i] or read its pixels"));
    }
    return fields(value);
  });
}

Node Parser::operators(Node value, int minimum) {
  while (precedence(token()) >= minimum) {
    const int at = pos;
    auto op = take();
    value = binary(op, value, expr(precedence(op) + 1), at);
    if (value->depth > LONGEST) fail("This expression is too long, save a part of it in a variable");
  }
  return minimum == 1 && accept("?") ? choice(value) : value;
}

Node Parser::choice(Node test) {
  return nested([&] {
    Node yes = expr();
    take(":");
    Node no = expr();
    if (yes->type == F32 || no->type == F32) {
      if (whole(yes)) yes = convert(yes, F32);
      if (whole(no)) no = convert(no, F32);
    }
    if (test->type != BOOL || yes->type != no->type) fail("Invalid conditional expression");
    return make(Select, yes->type, {test, yes, no});
  });
}

Node Parser::imageArgument(Type kind) {
  return nested([&] {
    Node value = variable(identifier());
    if (!value->type->image() || (value->op == Layer && kind != sampled) || (!kind && value->type->rank > 2))
      fail(join("Expected an image, got ", value->op == Layer ? "a layer" : show(value->type)));
    return value;
  });
}

void Parser::checkWritable(string_view name) const {
  if (!library() && expanding.has(function) && !writable.at(function).has(name) &&
      std::ranges::any_of(signatures.at(function).params, [&](Node p) { return p->name == name; }) &&
      (vars.at(name)->type->resource() || state.has(vars.at(name)->type->name)))
    borrowError(join(function, ": ", name, " is read-only, mark the parameter and argument with &"), site());
}

// The new value of a whole pixel. An image store writes all components, so those not in `field` get their old value.
Node Parser::texel(Node old, Node value, string_view field) const {
  constexpr string_view NAMES = "xyzw";
  auto chosen = components(field);
  std::vector<Node> lanes;
  for (int c = 0; c < width(old->type); ++c) {
    const size_t at = std::ranges::find(chosen, c) - chosen.begin();
    lanes.push_back(at == chosen.size() ? member(old, NAMES.substr(c, 1), records, failing())
                    : value->type == F32 ? value : member(value, NAMES.substr(at, 1), records, failing()));
  }
  return make(Construct, old->type, lanes);
}

// Parses emit, over or add. The argument is one value, or a struct with one field for each image.
Node Parser::emission() {
  take(".");
  auto blend = take();
  take("(");
  auto kinds = outputs;
  if (blend != "emit") {
    if (kinds.empty() || std::ranges::any_of(kinds, [](Type t) { return t != VEC4; }))
      fail(join(blend, " requires images of vec4"));
    kinds.assign(kinds.size(), blend == "over" ? VEC4 : VEC3);
  }
  std::vector<Node> args;
  if (token() != ")") args.push_back(expr());
  std::vector<Type> given;
  for (Node a : args) {
    auto record = records.find(a->type->name);
    if (!record) given.push_back(a->type);
    else for (auto& [_, type] : *record) given.push_back(type);
  }
  const bool opaque = blend == "emit" && kinds == std::vector{VEC4};
  if (given != kinds && !(opaque && given == std::vector{VEC3}))
    fail(join(blend, " expects ", opaque ? "(vec3) or " : "", "(", listed(kinds, ", "), "), got (",
              listed(given, ", "), ")"));
  take(")");
  return make(Emit, args, blend != "emit" ? blend : "");
}

Called Parser::assignment() {
  const int start = pos;
  auto prefix = among(token(), "++", "--") ? take() : "";
  auto name = identifier();
  if (token() == "(") return call(name);
  if (fragment && name == fragment->name && among(ahead(), "emit", "over", "add")) {
    refer(pos - 1);
    return {emission()};
  }
  checkWritable(name);
  Node base = variable(name, true), target = fields(base);
  if (stage == "cpu" && is(target, Var, Global))
    if (auto result = steady.find(target->name); result && !result->assignment) result->assignment = site(start);
  if (stage == "cpu" && target->type->resource() && accept("="))
    return {make(Assign, {target, initializer(target->type)}, {}, {}, target->site)};
  if (stage == "gpu" && (target->type->resource() || base->op == Global)) needsLaunch();
  if (target->type->resource() || target->op == Builtin || !is(base, Var, Global, Load, Member, ObjectItem))
    fail("Invalid assignment target");
  auto swizzle = target->op == Member && width(target->args[0]->type) ? target->name : "";
  for (size_t i = 1; i < swizzle.size(); ++i)
    if (swizzle.substr(0, i).find(swizzle[i]) != swizzle.npos) fail(join("Repeated component in ", swizzle));
  if (stage == "gpu" && readonly.has(name) && base->op != Load)
    fail(join("Cannot assign to ", name, ". Copy it to a local variable inside the function or loop"), site(start));
  if (stage == "gpu" && base->op == Load && (fragment || result != VOID))
    fail(join("Cannot assign to ", name));
  if (base->op == Load && base->args[0]->type == DEPTH) fail(join("Only a draw writes ", name));
  const int at = !prefix.empty() ? start : pos;
  auto op = !prefix.empty() ? prefix : take();
  const bool wide = stage == "cpu" && swizzle.size() > 1;
  // Evaluate the subscript only once. The store still checks it against the length at that time.
  std::vector<Node> binding;
  if (stage == "cpu" && (op != "=" || wide)) {
    auto capture = [&](auto& self, Node x) -> Node {
      if (!is(x, ObjectItem, Member, Load) && !isPart(x)) return x;
      Node parent = self(self, x->args[0]);
      if (x->op == Member) return replace(x, {.args = {{parent}}});
      Node index = x->args[1];
      if (!is(index, Literal)) {
        Node saved = temporary("vgIndex", {}, index->type);
        binding.push_back(make(Let, {saved, index}));
        index = saved;
      }
      return replace(x, {.args = {{parent, index}}});
    };
    Node saved = capture(capture, base);
    if (!same(saved, base)) {
      Table<Node, Node> bindings;
      bindings[base] = saved;
      target = substitute(target, bindings);
      base = saved;
    }
  }
  if (base->op == Load && base->args[0]->type->image() && base->args[0]->type->rank != 2)
    fail(join("A loop writes images created with two lengths, not ", base->args[0]->name));
  Node value;
  if (among(op, "++", "--")) value = binary(op.substr(0, 1), target, number(1), at);
  else if (op == "=") value = initializer(target->type);
  else if (among(op, "+=", "-=", "*=", "/=", "%=")) value = binary(op.substr(0, 1), target, expr(), at);
  else fail("Expected assignment");
  value = convert(value, target->type);
  if (wide) {
    // CPU code writes one component at a time.
    Node saved = temporary("vgValue", {}, value->type);
    binding.push_back(make(Let, {saved, value}));
    for (size_t i = 0; i < target->name.size(); ++i) {
      Node lane = replace(target, {.type = F32, .name = target->name.substr(i, 1)});
      binding.push_back(written(base, lane, make(Member, F32, {saved}, string_view("xyzw").substr(i, 1))));
    }
    return {make(Block, Nodes(), {}, binding)};
  }
  Node store = written(base, target, value);
  return {binding.empty() ? store : make(Sequence, {store}, {}, binding)};
}

Node Parser::written(Node base, Node target, Node value) const {
  if (base->op != Load) return make(Assign, {target, value});
  std::string fields;
  for (; target->op == Member; target = target->args[0])
    fields = join(target->name, fields.empty() ? "" : ".", fields);
  if (!fields.empty() && base->args[0]->type->image()) value = texel(base, value, fields), fields = "";
  return make(Store, base->args + Nodes{value}, fields, {}, base->site);
}

Node Parser::statement() {
  const int start = pos;
  return located(nested([&] { return statementBody(); }), start);
}

Node Parser::statementBody() {
  if (accept("return")) {
    if (result == VOID && token() == ";") {
      if (stage == "gpu") fail("Use continue to end an iteration");
      take(";");
      return make(Return, Nodes());
    }
    Node value = result == automatic ? expr() : initializer(result);
    result = value->type;  // The first return determines the result type of an auto function.
    take(";");
    return make(Return, {value});
  }
  if (among(token(), "break", "continue")) {
    if (token() == "continue" && looping == "parallel" && fragment) fail("Use discard to end a fragment");
    if (looping != "sequential" && (token() == "break" || looping.empty()))
      fail(join(token(), " requires a sequential loop"));
    auto op = take();
    take(";");
    return make(op == "break" ? Break : Continue, Nodes());
  }
  if (accept("discard")) {
    if (!fragment) fail("discard requires a fragment");
    take(";");
    return make(Discard, Nodes());
  }
  if (accept("for")) {
    take("(");
    const int start = pos;
    auto outer = vars;
    Node init = statement(), condition = expr();
    if (init->op != Let || condition->type != BOOL) fail("Expected a loop variable and condition");
    take(";");
    Node step = assignment().value;
    if (!step) fail("GPU regions must be called directly from a GPU entry");
    take(")");
    auto body = loopBody();
    closeScope(start);
    vars = std::move(outer);
    return make(For, {init, condition, step}, {}, body);
  }
  if (among(token(), "if", "while")) {
    const bool loop = take() == "while";
    take("(");
    Node test = expr();
    if (test->type != BOOL) fail("Expected a bool condition");
    take(")");
    auto body = loop ? loopBody() : region();
    if (!loop && accept("else"))
      if (auto other = region(); !other.empty()) body.push_back(make(Else, Nodes(), {}, other));
    return make(loop ? While : If, {test}, {}, body);
  }
  const bool marked = token() == "steady" && isName(ahead()) && accept("steady");
  if (marked && stage != "cpu") fail("steady requires a global or CPU local variable", pos - 1);
  if (among(token(), "parallel", "Array")) needsLaunch();
  auto variable = [&](string_view name, Type kind, int at) {
    if (!marked) {
      if (!expanding.empty()) return temporary(join("vg_", name), {}, kind);
      return make(kind->name == "Mesh" ? MeshRef : Var, kind, {}, name);
    }
    Node slot = local(name, {}, kind, name);  // Separate declarations may share the same source spelling.
    steady[slot->name] = {name, site(at), false, {slot}};
    return slot;
  };
  Node step;
  if (among(token(), "Array", "Image", "Images", "Depth", "Mesh")) {
    if (stage != "cpu") fail("Local storage requires CPU scope");
    auto kind = this->kind("cpu", true);
    int at = pos;
    auto name = identifier();
    fresh(name, kind, marked);
    if (meshes.has(name)) fail(join("Duplicate variable ", name, ", see ", places.at(name)));
    Node value;
    if (format.empty() && accept("=")) value = initializer(kind);
    else if (kind->name == "Mesh") fail("Local Mesh requires an initial value");
    else if (token() == "=") fail(join(name, " takes the format of its value, leave out ", format));
    else value = allocation(kind, name);
    step = make(Let, {vars[name] = variable(name, kind, at), value});
  } else if (numeric(token()) || among(token(), "mat4", "string", "bool") ||
             (records.has(token()) && isName(ahead()))) {
    auto kind = accept("bool") ? BOOL : this->kind(stage);
    int at = pos;
    auto name = identifier();
    fresh(name, kind, marked);
    take("=");
    Node value = initializer(kind);
    vars[name] = variable(name, kind, at);
    step = make(Let, {vars[name], value});
  } else {
    if (marked) fail("Expected a variable declaration after steady", pos - 1);
    step = assignment().value;
    if (!step) fail("GPU regions must be called directly from a GPU entry");
  }
  take(";");
  return step;
}
}
