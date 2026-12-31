#include "check.hpp"

#include <set>

#include "elements.hpp"
#include "files.hpp"
#include "flow.hpp"
#include "lexer.hpp"
#include "regions.hpp"
#include "schedule.hpp"
#include "streams.hpp"

namespace vg {
namespace fs = std::filesystem;

bool entryTokens(std::span<const Token> tokens) {
  int depth = 0;
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    auto word = tokens[i].text;
    if (word == "{") ++depth;
    if (word == "}") --depth;
    if (depth) continue;
    if (word == "parallel" && tokens[i + 1].text == "for") return true;
    if (word == "main" && i >= 2 && tokens[i - 2].text == "cpu" && tokens[i + 1].text == "(") return true;
  }
  return false;
}

bool isEntry(const fs::path& path, const Overlay& overlay) try {
  Compilation compilation;
  auto full = utf8(path), name = utf8(path.filename());
  SourceFile file{full, name, false};
  return entryTokens(tokenize(sourceText(path, {.overlay = &overlay}), &file));
} catch (const Error&) {
  // A broken token may hide an entry. Check the file to report the error.
  return true;
}

namespace {
Json site(const Site* at) {
  if (!at) return {};
  return {{"path", at->path}, {"line", at->line}, {"column", at->column}, {"endColumn", at->column + at->width},
          {"function", at->function}};
}

Json plan(const Program& program) {
  const auto windows = changeWindows(program);
  const auto projected = follow(program.source, program.exports).projected;
  Table<Node, Node> sizes;
  for (auto& [name, length] : program.axes) sizes[make(Global, I32, {}, name)] = length;
  Json::Array batches;
  for (auto& batch : program.plan) {
    Json::Array loops, arrays, resources, versions, checks, tests;
    for (Node loop : batch.loops)
      loops.push_back({{"op", name(loop->op)}, {"name", loop->name}, {"site", site(loop->site)}});
    for (auto& [name, type, mode] : batch.arrays) {
      Json::Object slot{{"name", name}, {"type", show(type)}, {"access", mode}};
      if (projected.has({batch.function, name}))
        slot["projection"] = Json::Object{{"rank", int(type->rank)}, {"bounds", "local shape"},
                                          {"base", "argument"}, {"coverage", "selected elements only"}};
      arrays.push_back(std::move(slot));
    }
    for (auto& [name, mode] : batch.resources) resources.push_back({{"name", name}, {"access", mode}});
    for (auto& [output, version] : batch.versions) {
      auto& [input, preserve] = version;
      versions.push_back({{"input", input}, {"output", output},
                          {"policy", !preserve ? "conditional" : *preserve ? "preserve" : "overwrite"}});
    }
    for (auto& [buffer, name] : batch.owners) {
      auto keys = batch.sparseKeys.find(buffer);
      checks.push_back({{"kind", "writers"}, {"array", name}, {"buffer", buffer}, {"keys", keys ? Json(*keys) : Json()}});
    }
    for (auto& access : batch.accesses)
      for (auto& [pair, conflict] : access.conflicts)
        checks.push_back({{"kind", "conflict"}, {"first", pair.first}, {"second", pair.second},
                          {"site", site(conflict.site)}});
    auto checked = [&](Nodes body) {
      for (Node n : walk(body))
        if (is(n, Valid, CheckedCount))
          checks.push_back({{"kind", n->op == Valid ? "bounds" : "count"}, {"site", site(n->site)}});
    };
    checked(batch.loops);
    for (auto& [_, fn] : helpers(program, batch.loops)) checked(fn.body);
    for (Node test : batch.tests) tests.push_back(dump(substitute(test, sizes)));
    Json scheduling;
    if (auto& s = batch.schedule) {
      Json::Array guards;
      for (Node test : s->tests) guards.push_back(dump(substitute(test, sizes)));
      scheduling = Json::Object{{"strategy", s->strategy()}, {"swapped", s->swap}, {"guards", guards}};
    } else if (batch.swapped) {
      scheduling = Json::Object{{"strategy", "shader"}, {"swapped", true}};
    } else if (!batch.scheduleReason.empty()) {
      scheduling = Json::Object{{"strategy", "original"}, {"reason", batch.scheduleReason}};
    }
    Json turn;
    if (batch.turn) {
      auto expression = [&](Node x) { return Json(dump(substitute(x, sizes))); };
      auto& t = *batch.turn;
      Json::Array conditions;
      for (Node test : t.tests) conditions.push_back(expression(test));
      turn = Json::Object{{"array", t.array->name}, {"base", expression(t.base)}, {"step", expression(t.step)},
                          {"rows", expression(t.rows)}, {"columns", expression(t.columns)},
                          {"variant", t.variant}, {"conditions", conditions}};
    }
    Json::Array refused;
    for (auto& [name, reason] : batch.refused) refused.push_back({{"array", name}, {"reason", reason}});
    Json::Object row{{"id", batches.size()}, {"function", batch.function}, {"loops", loops}, {"arrays", arrays},
                       {"resources", resources}, {"versions", versions}, {"checks", checks},
                       {"fast", batch.fast ? Json(*batch.fast) : Json()}, {"tests", tests},
                       {"schedule", scheduling}, {"turned", turn}, {"kept", refused}};
    if (auto reuse = program.reuse.find(batch.function)) {
      row["reuse"] = reuse->decision(batch, program);
      Json::Array bindings;
      for (auto& [_, r] : program.reuse) {
        if (r.function != batch.function) continue;
        Json::Object actual;
        for (auto& [slot, key] : r.actual) actual[std::string(slot)] = key;
        Json::Object record{{"arguments", actual}, {"condition", r.decision(batch, program)},
                            {"command", !r.packets.empty()}};
        if (r.before >= 0) record["expand"] = Json::Array{int(r.before), int(r.after)};
        if (!r.transient.empty()) record["temporary"] = r.transient;
        bindings.emplace_back(std::move(record));
      }
      row["bindings"] = bindings;
    } else if (auto key = program.results.find(batch.function)) {
      auto names = [](const Set<>& set) { return Json::Array(set.begin(), set.end()); };
      Json::Object result{{"domain", key->domain}, {"inputs", names(key->inputs)},
                          {"shapes", names(key->shapes)}, {"scalars", names(key->scalars)},
                          {"outputs", names(key->outputs)}, {"requires", "same versions and full coverage"}};
      if (auto halo = windows.find(batch.function)) result["expand"] = Json::Array{halo->first, halo->second};
      row["result"] = std::move(result);
      if (auto reason = program.reuseRejected.find(batch.function)) row["binding_rejected"] = *reason;
    } else if (auto reason = program.reuseRejected.find(batch.function)) row["reuse_rejected"] = *reason;
    batches.emplace_back(std::move(row));
  }
  return batches;
}

// A record initializer declares empty slots and passes them to a call as writable parameters.
// Keep the lowered names. In particular a later writable borrow of the record is not its initializer.
Json demand(Program& program, const Json& batches) {
  Demands calls;
  struct Result {
    string_view owner;
    Node call;
    std::vector<size_t> slots;
  };
  struct Uses {
    size_t references = 0;
    Json::Array loads;
  };
  std::vector<Result> results;
  std::map<Owner, Uses> uses;
  Table<Set<>> children;
  for (auto& [owner, fn] : program.functions) {
    if (fn.stage != "cpu") continue;
    std::vector<std::pair<Node, string_view>> loops;
    auto visit = [&](auto& visit, Node s) -> void {
      if (is(s, For, While)) {
        bool counted = s->op == For;
        if (counted) visit(visit, s->args[0]);  // Runs once, outside the repeated region.
        loops.emplace_back(s, "test");
        visit(visit, s->args[counted]);
        loops.back().second = "body";
        for (Node n : s->body) visit(visit, n);
        loops.back().second = "step";
        if (counted) visit(visit, s->args[2]);
        loops.pop_back();
        return;
      }
      if (s->op == Let && s->args[1]->op == Slot && s->args[0]->type->array()) uses[{owner, s->args[0]->name}];
      if (s->op == Var && s->type->array())
        if (auto it = uses.find({owner, s->name}); it != uses.end()) ++it->second.references;
      if (s->op == Load && s->args[0]->op == Var)
        if (auto it = uses.find({owner, s->args[0]->name}); it != uses.end()) {
          Json::Array headers;
          for (auto [loop, part] : loops) {
            bool counted = loop->op == For;
            Json::Object header{{"op", name(loop->op)}, {"part", part}, {"test", dump(loop->args[counted])}};
            if (counted) header["init"] = dump(loop->args[0]), header["step"] = dump(loop->args[2]);
            headers.push_back(std::move(header));
          }
          it->second.loads.push_back({{"site", site(s->site)}, {"index", dump(s->args[1])}, {"loops", headers}});
        }
      for (Node n : s->body) visit(visit, n);
      for (Node n : s->args) visit(visit, n);
      if (s->op != Call) return;
      children[owner].add(s->name);
      if (uses.empty()) return;
      auto callee = program.functions.find(s->name);
      if (!callee || callee->stage != "cpu" || callee->external) return;
      std::vector<size_t> slots;
      for (size_t i = 0; i < callee->params.size(); ++i) {
        Node a = s->args[i];
        if (a->op != Var || !callee->writable.has(callee->params[i]->name)) continue;
        auto it = uses.find({owner, a->name});
        if (it != uses.end() && it->second.references == 2) slots.push_back(i);  // The declaration and this call.
      }
      if (slots.empty()) return;
      calls[s.at];
      results.push_back({owner, s, std::move(slots)});
    };
    for (Node s : fn.body) visit(visit, s);
  }
  Json::Array rows;
  if (calls.empty()) return rows;
  resultDemand(program, calls);
  Table<Json::Array> checked;
  for (auto& [owner, call, slots] : results) {
    auto& use = calls.at(call.at);
    auto& fn = program.functions.at(call->name);
    Json::Array reads, other;
    for (size_t i : slots) {
      Node actual = call->args[i], param = fn.params[i];
      if (!use.here.has(param->name)) {
        if (use.combined.has(param->name)) other.push_back(param->name);
        continue;
      }
      // Only describe indices if every other occurrence of this slot is a direct load.
      // Copies, reassignments and calls (including unknown consumers) keep the whole-array summary.
      auto& [occurrences, loads] = uses.at({owner, actual->name});
      Json::Object read{{"array", actual->name}, {"parameter", param->name}};
      if (occurrences == loads.size() + 2 && !loads.empty()) read["loads"] = loads;
      reads.push_back(std::move(read));
    }
    if (!checked.has(call->name)) {
      auto& ids = checked[call->name];
      auto reachable = reach(children, std::vector{call->name});
      for (auto& batch : batches.array())
        if (!batch["checks"].array().empty() && std::ranges::find(reachable, batch["function"].str()) != reachable.end())
          ids.push_back(batch["id"]);
    }
    rows.push_back({{"site", site(call->site)}, {"function", call->name}, {"mayRead", reads},
                    {"otherReaders", other}, {"checkedBatches", checked.at(call->name)}, {"policy", "combined"}});
  }
  return rows;
}
}

std::vector<fs::path> discover(const fs::path& folder, const Overlay& overlay) {
  const auto root = resolved(folder);
  auto excluded = [](const fs::path& name) { return among(name, ".git", "build", "dist", "node_modules", "archive"); };
  std::set<fs::path> paths;
  for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
    auto& path = it->path();
    if (excluded(path.filename())) it.disable_recursion_pending();
    else if (path.extension() == ".vg" && it->is_regular_file()) paths.insert(resolved(path));
  }
  for (auto& [path, _] : overlay) {
    auto relative = path.lexically_relative(root);
    if (!relative.empty() && *relative.begin() != ".." && path.extension() == ".vg" &&
        std::ranges::none_of(relative, excluded))
      paths.insert(path);
  }
  std::vector<fs::path> result;
  for (auto& path : paths)
    if (isEntry(path, overlay)) result.push_back(path);
  return result;
}

Check check(Options options, bool withPlan, const std::function<void(string_view)>& checkNative) {
  Check result;
  options.dependencies = &result.files;
  try {
    Compilation compilation;
    result.source = options.source = resolved(options.source);
    std::string declarations;
    if (checkNative) options.nativeHeader = &declarations;
    auto program = compile(sourceText(result.source, options), Place::Plan, options);
    if (checkNative) checkNative(declarations);
    result.target = program.target;
    if (withPlan) {
      result.plan = plan(program);
      result.demand = demand(program, result.plan);
    }
  } catch (const Error& error) {
    result.error = error;
  } catch (const fs::filesystem_error& error) {
    result.error.emplace("Cannot access " + utf8(error.path1()));
  }
  if (result.error) {
    auto& error = *result.error;
    if (error.path.empty()) error.path = utf8(options.source);
    if (error.code.empty()) error.code = "E0101", error.message = error.what();
  }
  return result;
}

Json report(const std::vector<Check>& results, const Options& options) {
  Json::Array entries;
  bool ok = true;
  for (auto& result : results) {
    Json::Array files, diagnostics;
    for (auto& path : result.files) files.push_back(utf8(path));
    if (result.error) {
      ok = false;
      auto& error = *result.error;
      diagnostics.push_back({{"code", error.code}, {"message", error.message}, {"path", error.path},
                             {"line", error.line}, {"column", error.column}, {"endColumn", error.endColumn},
                             {"function", error.function}, {"inside", error.inside},
                             {"expanded", Json::Array(error.expanded.begin(), error.expanded.end())}});
    }
    Json::Object item{{"source", utf8(result.source)}, {"target", result.target.empty() ? Json() : Json(result.target)},
                      {"files", files}, {"diagnostics", diagnostics}};
    if (!result.plan.null()) item["plan"] = result.plan;
    if (!result.demand.null()) item["demand"] = result.demand;
    entries.push_back(std::move(item));
  }
  return {{"version", 1}, {"ok", ok}, {"requestedTarget", options.target},
          {"exports", Json::Array(options.exports.begin(), options.exports.end())}, {"entries", entries}};
}
}
