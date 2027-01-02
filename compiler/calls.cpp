// Calls of functions: overloads, generic functions and the expansion of GPU regions.
#include "parser.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
// Library functions that a program cannot call. Only the compiler and the library use them.
bool privateFunction(string_view name) {
  return among(name, "vgCompact", "vgCount", "vgEmpty", "vgSum", "vgScan", "vgScatterOne");
}

// The functions that this name can refer to here.
std::vector<string_view> Parser::visible(string_view name) const {
  if (auto known = vars.find(name); known && (*known)->op == FunctionRef) return split((*known)->name, ' ');
  // A library body can only see user functions passed explicitly as arguments.
  std::vector<string_view> result;
  for (bool shipped : {false, true})
    if (auto found = overloads[shipped].find(name); found && (shipped || !library()))
      result.insert(result.end(), found->begin(), found->end());
  return result;
}

// Ranks how well the arguments match the parameters: 0 for equal types, 1 for int to float, 2 for a call per
// component and 3 for auto. Returns std::nullopt if they do not match.
std::optional<int> Parser::fit(string_view function, Nodes args) const {
  auto& params = signatures.at(function).params;
  if (args.size() != params.size()) return {};
  if (vector(function, args)) return 2;
  int result = 0;
  for (size_t i = 0; i < args.size(); ++i) {
    const Type from = args[i]->type, to = params[i]->type;
    if (from == to) continue;
    if (to != automatic && (from != I32 || to != F32)) return {};
    result = std::max(result, to == automatic ? 3 : 1);
  }
  return result;
}

// Returns the type of the vector arguments if this function of floats applies to each component, otherwise nullptr.
Type Parser::vector(string_view function, Nodes args) const {
  auto& its = signatures.at(function);
  Type kind = nullptr;
  for (Node a : args) {
    if (among(a->type, I32, F32)) continue;
    if (!width(a->type) || (kind && kind != a->type)) return nullptr;
    kind = a->type;
  }
  const bool numbers = its.result == F32 && std::ranges::all_of(its.params, [](Node p) { return p->type == F32; });
  return its.stage == "gpu" && numbers ? kind : nullptr;
}

// Selects an overload. Functions of the program come before those of the library, then the lowest rank of fit() wins.
// Returns an empty name if none matches. Reports an error if several share the lowest rank.
string_view Parser::resolve(const std::vector<string_view>& functions, Nodes args) const {
  for (bool shipped : {false, true}) {
    std::vector<string_view> best;
    int least = 4;
    for (auto function : functions) {
      auto rank = library(signatures.at(function).start) == shipped ? fit(function, args) : std::nullopt;
      if (!rank || *rank > least) continue;
      if (*rank < least) best.clear();
      least = *rank;
      best.push_back(function);
    }
    if (best.size() > 1) fail(join("This call equally means ", described(best, " and ")));
    if (!best.empty()) return best[0];
  }
  return {};
}

// The arrays or the mesh that these streams read, and the element of each stream.
std::pair<std::vector<Node>, std::vector<Node>> Parser::streamInputs(Nodes args) const {
  std::vector<Node> elements;
  Set<Node> origins;
  for (Node a : args) {
    Node source = a->type->array() || a->op == Filter ? stream(a) : a;
    if (source->op != Stream || source->args[0]->type->image()) fail("Expected an Array or vertex stream");
    for (Node origin : source->args.drop(1)) origins.add(origin);
    elements.push_back(source->args.back());
  }
  auto any = [&](auto test) { return origins.size() > 1 && std::ranges::any_of(origins, test); };
  if (any([](Node a) { return a->op == Filter; })) fail("A variable-length map needs a single input stream");
  if (any([](Node a) { return !a->type->array(); }))
    fail("Cannot combine different mesh origins or mix a mesh and an Array");
  if (any([&](Node a) { return a->type->rank != origins.rows[0]->type->rank; }))
    fail("Expected inputs with the same number of dimensions");
  return {{origins.begin(), origins.end()}, elements};
}

Called Parser::call(string_view name, Node output, Type kind) {
  auto place = site(pos - 1);
  auto result = callBody(name, output, kind, place);
  if (result.value && !result.value->site) result.value = replace(result.value, {.site = place});
  return result;
}

// Parses an argument. `kinds` are the types that the parameter has in the possible overloads.
Node Parser::argument(const std::vector<Type>& kinds) {
  auto image = [&](Type k) { return k->image() || k == sampled; };
  if (stage == "gpu" && !kinds.empty() && std::ranges::all_of(kinds, image)) return imageArgument(kinds[0]);
  if (auto known = vars.find(token()); known && (*known)->type->image() && std::ranges::count(kinds, sampled)) {
    Node value = primary(true);  // A subscript can follow, and then this is the start of an ordinary expression.
    return value->type->image() ? value : operators(value);
  }
  if (token() == "{" && !kinds.empty()) {
    auto lists = kinds;
    std::erase_if(lists, [&](Type k) { return !(k->array() && k->rank == 1) && !k->objects() && !records.has(k->name); });
    if (lists.empty()) lists = kinds;
    if (lists.size() > 1) fail("The type of this list is not clear, save it in a variable first");
    return initializer(lists[0]);
  }
  return expr();
}

Called Parser::callBody(string_view name, Node output, Type kind, const Site* site) {
  const int at = pos - 1;
  const bool region = regionCall == pos - 1;
  take("(");
  if (among(name, "depthOnly", "target")) {
    std::vector<Node> targets;
    if (name == "target") {
      targets = target();
    } else {
      checkWritable(token());
      targets = {convert(imageArgument(nullptr), DEPTH)};
    }
    take(")");
    return {make(Target, type("Target"), targets)};
  }
  auto functions = visible(name);
  if (functions.empty()) renamed(name, pos - 2);
  std::vector<Node> args;
  std::vector<std::pair<bool, const Site*>> marks;
  while (token() != ")") {
    const bool borrow = accept("&");
    marks.push_back({borrow, this->site()});
    if (borrow) checkWritable(token());
    std::vector<Type> kinds;
    if (isSampling(name) && stage == "gpu" && args.empty()) kinds.push_back(sampled);
    for (auto function : functions)
      if (auto& params = signatures.at(function).params; args.size() < params.size())
        if (Type k = params[args.size()]->type; !std::ranges::count(kinds, k)) kinds.push_back(k);
    args.push_back(argument(kinds));
    if (borrow && location(args.back()).empty())
      borrowError("Borrow a variable or field, not an element or temporary", site);
    if (!accept(",")) break;
  }
  take(")");
  auto known = resolve(functions, args);
  if (known.empty()) {
    if (auto result = language(name, args, site, functions); result.value) {
      for (auto& [borrow, place] : marks)
        if (borrow) borrowError("Unexpected writable argument", place);
      return result;
    }
    if (records.has(name) && functions.empty()) fail(join(name, " is a struct, write ", name, "{...}"), site);
    if (functions.empty()) fail(join("Unknown function ", name));
    if (functions.size() > 1) unfit(functions, args);
    known = functions[0];  // The checks of this call report why the arguments do not match.
  }
  auto& params = signatures.at(known).params;
  if (recording()) refer(at, {}, signatures.at(known).start);
  for (size_t i = 0; i < std::min(marks.size(), params.size()); ++i) {
    auto param = params[i]->name;
    const bool required = writable.at(known).has(param);
    if (required != marks[i].first)
      borrowError(join(name, ": ", required ? join("pass &", param) : "remove &", " for parameter ", param),
                  marks[i].second);
  }
  return knownCall(known, args, output, kind, site, region);
}

// Calls a function of the language. Returns an empty result if none with this name is available here. `functions` are
// the functions of the program and the library with the same name, for the error message.
Called Parser::language(string_view name, std::vector<Node> args, const Site* site,
                        const std::vector<string_view>& functions) {
  auto fail = [&](string_view message, const Site* at = nullptr) {
    if (!functions.empty()) unfit(functions, args, join(". In the language: ", message));
    this->fail(message, at);
  };
  auto isStream = [](Node a) { return a->type->array() || a->op == Stream; };
  const size_t count = args.size();
  const bool cpu = stage == "cpu";

  if (numeric(name) || among(name, "ivec2", "mat4"))
    return {constructor(numeric(name) ? numeric(name) : type(name), args, fail)};
  if (among(name, "clear", "present")) {
    if (!cpu || count != (name == "clear" ? 2 : 1)) fail(join("Invalid CPU ", name, " call"));
    if (name == "present") {
      convert(args[0], COLOR);
      return {make(Present, args)};
    }
    if (!args[0]->type->image()) fail("clear expects an image");
    return {make(Clear, {args[0], convert(args[1], args[0]->type->element)})};
  }
  if (name == "publish" && library()) {
    if (count != 2 || !args[0]->type->array() || args[1]->type != I32)
      fail("publish expects an output and an integer length");
    return {make(Publish, args)};
  }
  if (name == "merge" && library()) return {make(Merge, args)};
  if (name == "print") {
    if (count != 1 || !among(args[0]->type, I32, F32, BOOL, STRING) || !cpu) fail("print expects a CPU scalar");
    return {make(Call, VOID, args, name)};
  }
  if (const Type kind = runtimeFunction(name); cpu && kind) {
    if (count) fail(join(name, " takes no arguments"));
    return {make(Builtin, kind, args, name)};
  }
  if (among(name, "sum", "scan", "filter", "map") ||
      (among(name, "min", "max", "dot") && std::ranges::any_of(args, [](Node a) { return a->type->array(); }))) {
    needsLaunch();
    if (cpu) fail(join(name, " over an array requires a GPU function"), site);
  }
  if (among(name, "sum", "scan") || (among(name, "min", "max") && count == 1)) {
    if (!among(result, VOID, automatic) || count != 1 || !(isStream(args[0]) || args[0]->op == Filter))
      fail(join(name, " expects one Array stream"));
    auto [origins, values] = streamInputs(args);
    const Type kind = values[0]->type;
    if (origins[0]->type->name == "Mesh" || !among(kind, I32, F32)) fail(join(name, " requires int or float elements"));
    if (name == "scan" && origins[0]->type->rank > 1) fail("scan expects a one-dimensional Array");
    return {make(Aggregate, type("Aggregate", kind), origins + values, name)};
  }
  if (name == "dot" && count == 2 && isStream(args[0])) return standard("vgArrayDot", args);
  if (name == "instance") {
    if (fragment || stage != "gpu" || !among(result, VOID, automatic)) fail("instance requires a vertex expression");
    if (count != 1 || !args[0]->type->array() || args[0]->type->rank > 1)
      fail("instance expects a one-dimensional Array");
    return {make(Instance, args[0]->type->element, args)};
  }
  auto holds = [](Node a) { return a->type->element != nullptr; };
  if (name == "filter") {
    if (count < 2 || !args[0]->type->array() || args[1]->op != FunctionRef ||
        std::ranges::any_of(Nodes(args).skip(2), holds))
      fail("filter expects an Array, a GPU predicate and optional values");
    Node source = args[0];
    if (source->type->rank > 1) fail("filter expects a one-dimensional Array");
    Node predicate = applied(args[1], Nodes{element(source)} + Nodes(args).skip(2), site);
    if (predicate->type != BOOL) fail("filter predicate must return bool");
    return {make(Filter, type("Stream", source->type->element), {source, predicate})};
  }
  if (name == "map") {
    const size_t at = std::ranges::find_if(args, [](Node a) { return a->op == FunctionRef; }) - args.begin();
    if (at < 1 || at == count) fail("map expects a stream and a GPU function");
    auto [origins, elements] = streamInputs(Nodes(args).first(at));
    auto values = Nodes(args).skip(at + 1);
    if (std::ranges::any_of(values, holds)) fail("map expects streams before the function and values after it");
    Node mapped = applied(args[at], elements + values, site);
    const Type kind = mapped->type;
    if (!among(kind, I32, F32, MAT4) && !width(kind) && !records.has(kind->name))
      fail(join("Invalid map result ", kind));
    return {make(Stream, type("Stream", kind), origins + Nodes{mapped})};
  }
  if (!cpu && among(name, "reshape", "flatten", "mesh")) fail(join(name, " requires the CPU"), site);
  if (among(name, "reshape", "flatten")) {
    auto sizes = Nodes(args).skip(1);
    if (!count || args[0]->type->name != "Array" || std::ranges::any_of(sizes, [](Node n) { return n->type != I32; }) ||
        (name == "flatten" ? args[0]->type->rank == 1 || !sizes.empty() : !among(sizes.size(), 2u, 3u)))
      fail(join("Invalid ", name, " arguments"));
    const Type kind = arrayOf(args[0]->type->element, std::max(int(sizes.size()), 1));
    Node view = temporary("vgShaped", {}, kind);
    return {make(Sequence, kind, {view}, {}, {make(Let, {view, make(Reshape, kind, args, {}, {}, site)})})};
  }
  if (name == "mesh") {
    const Type source = count ? args[0]->type : VOID;
    if (source->name != "Array" || source->rank > 1 || !records.has(source->element->name) || count > 2 ||
        (count == 2 && args[1]->type != INTEGERS))
      fail("mesh expects an Array of vertex records and an optional Array<int>");
    return {make(Build, type("Mesh", source->element), args)};
  }
  if (among(name, "front", "back") && !cpu) {
    if (count != 1 || args[0]->op != MeshRef) fail(join(name, " expects a mesh"));
    return {make(name == "front" ? Front : Back, args[0]->type, args)};
  }
  if (name == "coverage") return {coverage(args)};
  if (runtimeFunction(name)) fail(join(name, " requires CPU"));
  if (isSampling(name)) {
    if (stage != "gpu") fail(join(name, " requires GPU code"));
    const bool fits = count >= 2 && count <= 3 && args[0]->type->image(), cube = name == "cube";
    if (cube) {
      if (!fits || args[0]->op == Layer || args[0]->type->rank < 3)
        fail("cube expects Images, a direction and an optional level");
    } else if (!fits || args[0]->type->rank > 2 || (name == "tile" && args[0]->type == DEPTH)) {
      fail(join(name, " expects an image, a position and an optional level"));
    }
    args[1] = convert(args[1], cube ? VEC3 : VEC2);
    if (count > 2) args[2] = convert(args[2], F32);
    return {make(Sample, args[0]->type->element, args, name)};
  }
  if (name == "mipmaps" && cpu) {
    if (count != 1 || !args[0]->type->image() || args[0]->type == DEPTH) fail("mipmaps expects an image");
    return {make(Mipmaps, args[0]->type, args)};
  }
  return {};
}

void Parser::unfit(const std::vector<string_view>& functions, Nodes args, string_view more) const {
  fail(join("No ", title(functions[0]), " takes ", typesOf(args), ". There is ", described(functions), more));
}

Called Parser::knownCall(string_view function, Nodes args, Node output, Type kind, const Site* site, bool region) {
  const bool shipped = library(signatures.at(function).start);
  if (!library() && shipped && privateFunction(title(function)))
    fail(join(title(function), " is private to the stream library"), site);
  if (shipped && title(function) == "scatterAdd") return {{}, scatter(args, site)};
  const Type result = signatures.at(function).result;
  if (output && !launched(function)) {
    if (result == VOID) fail(join(title(function), " has no return value"));
    output = {};
  }
  if (output) {
    if ((result->array() && result != kind) || (!output->type->array() && output->op != Global))
      fail(join("Invalid result destination for ", title(function)));
    if (result != kind) {
      Node slot = local(join("vg_", title(function)), Size{1}, arrayOf(result));
      Node value = convert(make(Load, result, {slot, number(0)}), kind);
      auto steps = invoke(function, args, slot, site, region).steps;
      steps.push_back(scalarStep(output, value));
      return {{}, steps};
    }
  }
  return invoke(function, args, output, site, region);
}

// Call a function that was itself an argument.
Node Parser::applied(Node function, Nodes args, const Site* site) {
  auto functions = split(function->name, ' ');
  auto known = functions.size() == 1 ? functions[0] : resolve(functions, args);
  if (known.empty()) unfit(functions, args);
  if (recording() && functions.size() > 1)
    for (auto& [arg, at] : bindings->arguments)
      if (arg.at == function.at) refer(at, {}, signatures.at(known).start);
  Node value = invoke(known, args, {}, site).value;
  if (!value) fail(join(title(known), " has no return value"), site);
  return value;
}

// Call a function that the compiler needs from the library.
Called Parser::standard(string_view name, Nodes args, const Site* site) {
  return invoke(shipped(name), args, {}, site);
}

string_view Parser::shipped(string_view name) const {
  auto found = overloads[true].find(name);
  if (!found) fail(join("Missing VG library function ", name));
  return found->at(0);
}

// The parser state that belongs to the function body being parsed. A nested expansion saves and restores it.
auto Parser::body() {
  return std::tie(pos, depth, vars, fragment, readonly, uses, entry, function, context, stage, result, constant,
                  expanding, looping, callers);
}
template<class... T> static std::tuple<T...> copied(std::tuple<T&...> values) { return values; }

Uses* Parser::usesOf(string_view name) {
  auto& found = bodyUses[name];
  if (!found) found = newUses();
  return found;
}

Called Parser::invoke(string_view name, Nodes args, Node output, const Site* site, bool region) {
  const auto its = signatures.at(name);
  auto& params = its.params;
  Type result = its.result;
  const bool gpu = its.stage == "gpu";
  auto generic = [&](Node p) { return p->type == automatic; };
  region = output || (result == VOID && (region || std::ranges::any_of(params, generic)));
  if (stage == "gpu" && !gpu) fail(join(title(name), " requires the CPU"));
  if (!fit(name, args)) unfit({name}, args);
  if (region && (stage != "gpu" || this->result != VOID)) {
    needsLaunch();
    fail("Generic GPU regions require a GPU entry");
  }
  if (stage == "gpu" && result == VOID && !region) {
    needsLaunch();
    fail("GPU entry calls require the CPU");
  }
  if (stage == "gpu" && !output && launched(name)) {
    needsLaunch();
    fail("Calls returning storage require a whole GPU entry");
  }
  // A constant expression is evaluated before the functions exist, so it needs the formula.
  const bool formula = constant && gpu && tokens[its.start].text == "return";
  if (bindings && formula) bindings->formulas = true;
  const bool onCpu = stage == "cpu" && gpu && result != VOID && !formula && !launched(name);
  const Type vector = this->vector(name, args);
  std::vector<Node> actual;
  for (size_t i = 0; i < args.size(); ++i) {
    Node a = args[i];
    const Type to = params[i]->type;
    if (vector) actual.push_back(a->type == vector ? a : make(Construct, vector, {convert(a, F32)}));
    else actual.push_back(to == automatic ? a : convert(a, to));
  }
  if (vector) result = vector;
  if (gpu && externals.has(name)) return {make(Builtin, result, actual, title(name), {}, site)};
  if (vector) return {perComponent(name, vector, actual, site)};
  auto copy = result == automatic && !formula ? typed(name, actual, site) : std::nullopt;
  if (onCpu && ((result == automatic && !copy) || std::ranges::any_of(actual, [](Node a) { return a->type->image(); })))
    fail("Cannot call a shader helper from the CPU");
  if (copy) {
    name = *copy, result = signatures.at(name).result;
    std::erase_if(actual, [](Node a) { return a->op == FunctionRef; });
  }
  const bool inlined = result == automatic || region || formula;
  auto own = inlined ? newUses() : usesOf(name);  // Each expansion has its own callbacks.
  uses->push_back({{}, make(Call, actual, name, {}, site), own});
  if (!inlined) {
    if (stage == "gpu" && std::ranges::any_of(actual, [](Node a) {
          return a->type->resource() && a->op != Var && (a->op != Member || location(a).empty());
        }))
      fail("Expected the name of an array or image");
    if (onCpu) name = hosted(name, site);
    else if (library(its.start) && !functions.has(name) && !std::ranges::count(work, name)) work.push_back(name);
    return {make(Call, result, actual, name)};
  }
  if (expanding.has(name)) fail(join("Recursive GPU helper ", name));
  // Specialize with typed arguments, never substitute source text.
  auto caller = copied(body());
  auto from = site ? site : this->site(pos - 1);
  expanding.add(name);
  if (library(its.start)) entry = entry ? entry : from;
  else context.push_back(text(from->label())), entry = nullptr;
  function = name, uses = own, pos = its.start, depth = 0;
  vars = scope();
  // Evaluate constant arguments first, because the formula can use an argument many times.
  for (size_t i = 0; i < params.size(); ++i)
    vars[params[i]->name] = formula ? computed(actual[i]) : actual[i];
  Called value;
  if (region) {
    auto computes = [](Node n) { return !is(n, Var, MeshRef, FunctionRef); };
    std::vector<Node> before;
    Table<Node> isolated;
    // Regions expand before composite parameters split into leaves. A whole record and one of its fields
    // cannot be isolated from each other yet. A CPU call can protect them at its boundary.
    for (size_t i = 0; i < params.size(); ++i) {
      if (writable.at(name).has(params[i]->name) || isElement(actual[i]->type)) continue;
      auto path = location(actual[i]);
      for (size_t j = 0; j < params.size(); ++j)
        if (writable.at(name).has(params[j]->name) &&
            (state.has(actual[i]->type->name) || state.has(actual[j]->type->name))) {
          auto other = location(actual[j]);
          auto count = std::min(path.size(), other.size());
          if (count && std::equal(path.begin(), path.begin() + count, other.begin()))
            borrowError(join(name, ": save the input of ", params[i]->name, " in CPU scope first"), site);
        }
    }
    // Give each distinct resource field a temporary name for keep/release. Passing the same field twice
    // must use the same name, including when a later step needs a snapshot of its old contents.
    Table<Node, Node> fields, restore;
    for (size_t i = 0; i < params.size(); ++i) {
      auto param = params[i]->name;
      Node arg = actual[i];
      if (arg->op == Member && arg->type->resource() && !location(arg).empty()) {
        if (!fields.has(arg)) restore[fields[arg] = temporary("vgMember", {}, arg->type)] = arg;
        vars[param] = arg = fields.at(arg);
      }
      if (isElement(arg->type)) vars[param] = save(arg, before, site);
      else if (arg->op == Member && state.has(arg->type->name) && !location(arg).empty()) continue;
      else if (arg->op != Stream && std::ranges::any_of(walk(arg), computes))
        fail("GPU region arguments require storage, functions or value snapshots", site);
      else if (!writable.at(name).has(param)) vars[param] = keep(arg, param, isolated);
    }
    auto steps = gpuBody(name, output, output && !result->array());
    auto rest = release(name, steps, isolated, site);
    if (!restore.empty())
      for (Node& s : rest) s = substitute(s, restore);
    value.steps = before + rest;
  } else {
    take("return");
    value.value = result == automatic ? expr() : initializer(result);
    take(";"), take("}");
  }
  body() = caller;
  return value;
}

// Call a function of numbers for each component. Outside constant expressions these calls are in a generated function,
// so that each argument is evaluated only once.
Node Parser::perComponent(string_view name, Type kind, Nodes args, const Site* site) {
  auto each = [&](Nodes vectors) {
    std::vector<Node> lanes;
    for (int c = 0; c < width(kind); ++c) {
      std::vector<Node> numbers;
      for (Node v : vectors) numbers.push_back(member(v, string_view("xyzw").substr(c, 1), records, failing()));
      lanes.push_back(invoke(name, numbers, {}, site).value);
    }
    return make(Construct, kind, lanes);
  };
  if (constant) return each(args);
  auto& copy = copies[text(name, ":", kind, ":", stage)];
  if (!copy) {
    copy = separate(name);
    auto its = signatures.at(name);
    for (Node& p : its.params) p = replace(p, {.type = kind});
    auto caller = std::exchange(uses, usesOf(*copy));
    Node body = make(Return, {each(its.params)}, {}, {}, site);
    functions[*copy] = {stage, its.params, {body}, kind, {}, {}, {}, {}};
    uses = caller;
    signatures[*copy] = {stage, its.params, kind, its.start};
    writable[*copy] = {};
  }
  uses->push_back({{}, make(Call, args, *copy, {}, site), bodyUses.at(*copy)});
  return make(Call, kind, args, *copy);
}

// Store a value in a temporary before the steps that follow, so that it is evaluated only once. Literals and variables
// are returned unchanged.
Node Parser::save(Node value, std::vector<Node>& steps, const Site* site) {
  if (is(value, Literal, Var)) return value;
  if (value->type == BOOL)  // A buffer cannot hold a bool, so store an int.
    return make(NotEqual, BOOL, {save(make(Cast, I32, {value}), steps, site), number(0)});
  Node slot = local("vgSaved", Size{1}, arrayOf(value->type));
  steps.push_back(replace(scalarStep(slot, value), {.site = site}));
  return make(Load, value->type, {slot, number(0)});
}

// Rename every resource, global and function that an argument uses, so that a write in the callee cannot refer to one
// of them by the same name.
Node Parser::keep(Node arg, string_view param, Table<Node>& isolated) {
  Table<string_view> own;
  for (auto& [name, node] : isolated) own[node->name] = name;
  for (Node n : walk(arg))
    if (!own.has(n->name) && ((n->type->resource() && is(n, Var, MeshRef)) || is(n, Global, Call))) {
      auto name = own[n->name] = temporary(join("vgInput_", param), {})->name;
      isolated[name] = n;
    }
  return rename(arg, own);
}

// Restore the original names. If the callee writes an input before its last read, the input is copied before the call.
// This is an error for images, meshes and arrays with several dimensions.
std::vector<Node> Parser::release(string_view name, std::vector<Node> steps, const Table<Node>& isolated,
                                  const Site* site) {
  std::vector<Node> before;
  for (auto& [own, old] : isolated) {
    auto key = resourceName(old);
    Node var = replace(old, {.name = own});
    if (old->type->rank > 1 || std::ranges::none_of(steps, [&](Node s) {
          return is(s, Map, Filter, Scan) && same(s->args[0], old);
        })) {
      // Only a map, filter or scan into a one-dimensional array can change its length. In all other cases, read the
      // length from the original array, which needs no copy.
      Table<Node, Node> sizes;
      for (Node n : walk(steps))
        if (is(n, Length, Axis) && same(n->args[0], var)) sizes[n] = replace(n, {.args = Nodes{old} + n->args.skip(1)});
      for (Node& s : steps) s = substitute(s, sizes);
    }
    auto written = overwritten(steps, own);
    if (old->op == Call) {
      // An outer expansion may have given the function a name of its own as well.
      for (auto& read : reads)
        if (read.reader == own) read.reader = old->name;
      reads.push_back({name, old->name, written, site});
    } else if (written.has(key) && old->op == Global) {
      for (Node& s : steps) {
        Table<Node, Node> bindings;
        bindings[var] = save(old, before, site);
        s = substitute(s, bindings);
      }
    } else if (written.has(key)) {
      if (old->type->name != "Array" || old->type->rank > 1)
        borrowError(join(name, ": save the input of ", own.substr(8), " in CPU scope first"), site);
      arrays[own] = {old->type, {}}, names[own] = own;
      declarations[own] = site;
      before.push_back(make(Map, {var, old, element(old)}, {}, {}, site));
      continue;
    }
    Table<string_view> back;
    back[own] = old->name;
    for (Node& s : steps) s = rename(s, back);
  }
  for (Node& s : steps)
    if (streams(s)) {  // Two inputs may now have the same name. Keep only one of them.
      Set<Node> inputs;
      for (Node a : s->args.skip(1).drop(1)) inputs.add(a);
      auto args = Nodes{s->args[0]} + std::vector<Node>(inputs.begin(), inputs.end());
      s = replace(s, {.args = args + Nodes{s->args.back()}});
    }
  return before + steps;
}

// Returns true for a number, bool, vector, matrix or record without arrays. The element is tested because a record can
// have the same name as a type of the compiler, such as Stream.
bool Parser::isElement(Type kind) const {
  return among(kind, I32, F32, MAT4, BOOL) || width(kind) ||
         (!kind->element && records.has(kind->name) && !state.has(kind->name));
}

// Instantiates an auto function for these argument types as an ordinary function. Returns std::nullopt if an
// argument is not an element, array or function, the result is not a single value or the body reads instance data.
// The caller then expands it.
std::optional<string_view> Parser::typed(string_view name, Nodes args, const Site* site) {
  const auto its = signatures.at(name);
  std::vector<Node> params;
  std::pair<string_view, Table<Node>> origin{name, {}};
  auto key = std::string(name);
  for (size_t i = 0; i < args.size(); ++i) {
    Node p = its.params[i], a = args[i];
    if (a->op == FunctionRef) {
      origin.second[p->name] = a;
      key += join(",@", a->name);
      continue;
    }
    if (!isElement(a->type) && !a->type->array()) return {};
    params.push_back(replace(p, {.type = a->type}));
    key += join(",", a->type);
  }
  if (auto known = copies.find(key)) {
    if (*known && (*known)->empty()) fail(join("Recursive GPU helper ", name));
    return *known;
  }
  auto& result = copies[text(key)];
  result = "";
  auto copy = temporary(name, {})->name;
  signatures[copy] = {"gpu", params, automatic, its.start};
  writable[copy] = Set<>(writable.at(name));
  origins[copy] = origin;
  auto caller = copied(body());
  auto from = site ? site : this->site(pos - 1);
  if (library(its.start)) {
    entries[copy] = entry ? entry : from;
  } else {
    callers.insert(callers.end(), context.begin(), context.end());
    callers.push_back(text(from->label()));
  }
  context = {}, expanding = {}, looping = {};
  auto [own, borrowed] = enter(copy);
  auto fn = definition(name, own, borrowed);
  body() = caller;
  if (isElement(fn.result) && std::ranges::none_of(walk(fn.body), [](Node n) { return n->op == Instance; })) {
    signatures[copy].result = fn.result;
    functions[copy] = fn;
    result = copy;
  } else {
    signatures.erase(copy), bodyUses.erase(copy);
    result = {};
  }
  return result;
}

// The CPU gets its own copy of a GPU helper, checked by the rules for CPU code.
string_view Parser::hosted(string_view name, const Site* site) {
  auto copy = text(hostedPrefix, name);
  if (signatures.has(copy)) return copy;
  auto its = signatures.at(name);
  its.stage = "cpu";
  signatures[copy] = its;
  writable[copy] = {};
  origins[copy] = origins.get(name, {name, {}});
  if (library(its.start)) entries[copy] = entry ? entry : site ? site : this->site(pos - 1);
  work.push_back(copy);
  return copy;
}

std::vector<Node> Parser::scatter(Nodes args, const Site* site) {
  if (args.size() != 3) fail("scatterAdd expects keys, values and &bins", site);
  const bool singleValue = args[1]->type == I32;
  std::vector<Node> origins;
  for (Node a : args.first(singleValue ? 1 : 2)) {
    Node origin = origins.emplace_back(a->op == Stream && a->args.size() == 2 ? a->args[0] : a);
    if (!among(a->type, INTEGERS, type("Stream", I32)) || !origin->type->array() || origin->type->rank != 1)
      fail(join("scatterAdd expects ", origins.size() == 1 ? "keys" : "values",
                " from a one-dimensional int array", origins.size() == 1 ? "" : " or a single int value"), site);
  }
  if (args[2]->type != INTEGERS) fail("scatterAdd expects bins to be a one-dimensional int array", site);
  auto steps = standard(singleValue ? "vgScatterOne" : "scatterAdd", args, site).steps;
  std::vector<Node> lengths;
  for (Node a : Nodes(origins).skip(1))
    if (!same(a, origins[0])) lengths.push_back(make(Length, I32, {a}));
  steps.back() = replace(steps.back(), {.args = steps.back()->args + lengths});
  return steps;
}

Node Parser::coverage(Nodes args) const {
  if (args.size() != 3 || args[0]->op != Stream || args[1]->op != Stream || args[2]->op != Target)
    fail("coverage expects positions, attributes and a target");
  Node mesh = args[0]->args[0], clip = args[0]->args.back(), payload = args[1]->args.back();
  const bool side = is(mesh, Front, Back);
  if (mesh->type->name != "Mesh" || !same(mesh, args[1]->args[0]))
    fail("Both vertex streams must have the same mesh origin");
  if (clip->type != VEC4) fail("Clip positions must be vec4");
  Node vertex = make(Export, {clip, payload}, side ? vg::name(mesh->op) : "");
  return make(Coverage, type("Fragments", payload->type), Nodes{side ? mesh->args[0] : mesh, vertex} + args[2]->args);
}
}
