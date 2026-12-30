#include "targets.hpp"

#include <cstdlib>

#include "access.hpp"
#include "collectives.hpp"
#include "domains.hpp"
#include "forward.hpp"
#include "layout.hpp"
#include "regions.hpp"
#include "reuse.hpp"
#include "streams.hpp"

namespace vg {
namespace {
// The functions that can run, each with the entry that needs it first. A caller comes before what it calls.
Table<string_view> reachable(const Program& program) {
  Table<string_view> found;
  auto visit = [&](auto& visit, string_view name, string_view entry) -> void {
    if (found.has(name)) return;
    found[name] = entry;
    for (Node n : walk(program.steps(name)))
      if (n->op == Call && program.functions.has(n->name)) visit(visit, n->name, entry);
  };
  for (auto entry : program.exports) visit(visit, entry, entry);
  if (program.exports.empty()) {
    const auto entry = program.functions.has("main") ? "main" : "";
    visit(visit, entry, entry);
  }
  return found;
}

bool graphical(Node node) {
  return is(node, Coverage, Vertices, Sample, Present, Clear) || node->type->image() || node->type->name == "Mesh";
}

bool needsGpu(const Program& program) {
  return std::ranges::any_of(reachable(program), [&](auto& row) {
    return program.functions.at(row.first).entry() || std::ranges::any_of(walk(program.steps(row.first)), graphical);
  });
}

// Reports an error if a program for the CPU uses graphics, or vectors and matrices in a GPU function. Removes the
// functions, arrays and values that no entry reaches.
void checkCompute(Program& program) {
  Set<> objects;
  auto found = reachable(program);
  auto vectors = [](Type t) { return width(t) || t == MAT4; };
  auto field = [&](auto& f) { return vectors(f.second); };
  for (auto& [name, entry] : found) {
    const bool gpu = program.functions.at(name).stage == "gpu";
    for (Node s : program.steps(name))
      for (Node n : walk(s)) {
        if (is(n, Var, Global)) objects.add(n->name);
        const Type kind = n->type->array() ? n->type->element : n->type;
        auto fields = program.records.find(kind->name);
        std::string problem;
        if (graphical(n)) problem = "requires graphics";
        else if (gpu && (vectors(kind) || (fields && std::ranges::any_of(*fields, field))))
          problem = join("uses unsupported type ", kind, " in a GPU function");
        if (!problem.empty())
          fail("E0102", join(program.target, ": ", entry, " ", problem, " (", name, ")"), n->site ? n->site : s->site);
      }
  }
  auto keep = [](auto& table, auto& names) {
    std::erase_if(table.rows, [&](auto& row) { return !names.has(row.first); });
  };
  keep(program.functions, found), keep(program.arrays, objects), keep(program.values, objects);
  program.meshes = {};
  std::erase_if(program.startup, [&](Node s) { return !objects.has(s->args[0]->name); });
}

// A shader function cannot take arrays or images as parameters. Create a copy of the helper for each combination of
// them that an entry passes.
void placeArrays(Program& program) {
  struct Copy {
    string_view owner, helper;
    std::vector<Node> arrays;
    string_view name;
  };
  std::deque<Copy> copies;
  Table<Function> helpers;
  for (auto& [name, fn] : program.functions)
    if (fn.stage == "gpu" && !fn.entry() && std::ranges::any_of(fn.params, [](Node p) { return p->type->resource(); }))
      helpers[name] = fn;
  std::erase_if(program.functions.rows, [&](auto& row) { return helpers.has(row.first); });

  auto place = [&](auto& place, Node node, string_view owner) -> Node {
    node = rebuilt(node, [&](Node n) { return place(place, n, owner); });
    auto fn = node->op == Call ? helpers.find(node->name) : nullptr;
    if (!fn) return node;
    Table<Node, Node> names;
    std::vector<Node> arrays, args;
    for (size_t i = 0; i < fn->params.size(); ++i)
      if (fn->params[i]->type->resource()) arrays.push_back(names[fn->params[i]] = node->args[i]);
    for (Node a : node->args)
      if (!a->type->resource()) args.push_back(a);
    auto known = std::ranges::find_if(copies, [&](auto& c) {
      return c.owner == owner && c.helper == node->name && same(c.arrays, arrays);
    });
    if (known != copies.end()) return replace(node, {.args = args, .name = known->name});
    const auto name = program.functions.has(node->name) ? program.temporary(node->name, {})->name : node->name;
    copies.push_back({owner, node->name, arrays, name});
    // The helper may use the name of such an array for a value of its own.
    auto rename = [&](Node v) {
      if (std::ranges::none_of(arrays, [&](Node a) { return a->name == v->name; })) return;
      Node own = program.temporary(v->name, {}, v->type);
      if (!v->type->resource() || !has(fn->params, v)) names[v] = own;
    };
    for (Node p : fn->params) rename(p);
    for (Node n : walk(fn->body))
      if (n->op == Let) rename(n->args[0]);
    Function copy = *fn;
    copy.owner = owner, copy.params = {};
    for (Node p : fn->params)
      if (!p->type->resource()) copy.params.push_back(names.has(p) ? names.at(p) : p);
    copy.body = each(fn->body, [&](Node s) { return place(place, substitute(s, names), owner); });
    program.functions[name] = copy;
    return replace(node, {.args = args, .name = name});
  };
  auto functions = program.functions;
  for (auto& [name, fn] : functions)
    if (fn.stage == "gpu") {
      const auto owner = fn.entry() ? name : "";
      auto body = each(fn.body, [&](Node s) { return place(place, s, owner); });
      program.functions[name].body = body;
    }
}
}

Program adapt(Program program, string_view target, bool reference) {
  if (!program.target.empty() || !among(target, "vulkan", "native"))
    throw Error(join("Expected a logical program and a supported target, got ", target));
  // A program without GPU work does not need Vulkan. A module keeps its target, because its C++ project has already
  // selected the runtime.
  if (program.exports.empty() && !needsGpu(program)) target = "native";
  program.target = keep(target), program.levels = {}, program.axes = {};
  // The host keeps a capacity and a length for these, without elements.
  std::vector<string_view> counted(program.countOnly.begin(), program.countOnly.end());
  std::ranges::sort(counted);
  if (target == "native") checkCompute(program);
  const auto option = std::getenv("VG_REUSE");
  const string_view reuse = option ? option : "";
  if (!reference && reuse != "off") bindResults(program);
  placeArrays(program);
  if (!reference && reuse != "off") reuseResults(program);
  if (target == "native") {
    // The host reads the extents of a launch and checks every subscript itself.
    auto unchecked = [&](auto& unchecked, Node n) -> Node {
      auto change = [&](Node x) { return unchecked(unchecked, x); };
      if (n->op == Select && n->args[0]->op == Valid) n = n->args[1];
      return replace(n, {.args = each(n->args, change), .body = each(n->body, change)});
    };
    for (auto& [_, fn] : program.functions)
      if (fn.entry())
        for (Node& s : fn.body)
          s = replace(s, {.args = each(s->args, [&](Node n) { return unchecked(unchecked, n); })});
  } else {
    auto check = [&](auto& check, Node n) -> Node {
      auto change = [&](Node x) { return check(check, x); };
      if (n->op != Valid) return rebuilt(n, change);
      auto args = each(n->args, change);
      // Serial definitions also keep every check in the shader.
      auto kept = reference ? Nodes(args).first(2) : Nodes(args);
      return replace(n, {.args = Nodes{faultBuffer(program)} + kept});
    };
    for (auto& [_, fn] : program.functions)
      if (fn.stage == "gpu" && contain(fn.body, Valid))
        fn.body = each(fn.body, [&](Node s) { return check(check, s); });
  }
  for (auto name : counted) program.arrays[name] = program.eliminated.at(name);
  bindScalars(program);
  bindLengths(program);
  if (target == "vulkan") {
    forwardValues(program);
    splitCollectives(program, reference);
    if (!program.reuse.empty())
      regions(program, reuse == "whole" ? RegionMode::Whole :
                       reuse == "region" ? RegionMode::Local : RegionMode::Automatic);
  }
  // Number checks after rewriting, including generated gather and range kernels.
  program.sites = {};
  Table<string_view, std::string> sites;
  auto locate = [&](auto& locate, Node n) -> Node {
    if (is(n, Valid, CheckedCount)) {
      auto shown = n->site ? n->site->show() : "generated check";
      if (!sites.has(shown)) sites[shown] = text(sites.size()), program.sites.push_back(vg::keep(shown));
      n = replace(n, {.name = sites.at(shown)});
    }
    return rebuilt(n, [&](Node x) { return locate(locate, x); });
  };
  for (auto& [_, fn] : program.functions)
    if (fn.stage == "gpu" && contain(fn.body, Valid, CheckedCount))
      fn.body = each(fn.body, [&](Node s) { return locate(locate, s); });
  return program;
}
}
