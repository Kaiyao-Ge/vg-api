#include "check.hpp"

#include <set>

#include "files.hpp"
#include "lexer.hpp"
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
  Table<Node, Node> sizes;
  for (auto& [name, length] : program.axes) sizes[make(Global, I32, {}, name)] = length;
  Json::Array batches;
  for (auto& batch : program.plan) {
    Json::Array loops, arrays, resources, versions, checks, tests;
    for (Node loop : batch.loops)
      loops.push_back({{"op", name(loop->op)}, {"name", loop->name}, {"site", site(loop->site)}});
    for (auto& [name, type, mode] : batch.arrays)
      arrays.push_back({{"name", name}, {"type", show(type)}, {"access", mode}});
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
    if (auto reuse = program.reuse.find(batch.function)) row["reuse"] = reuse->decision(batch);
    if (auto reason = program.reuseRejected.find(batch.function)) row["reuse_rejected"] = *reason;
    batches.emplace_back(std::move(row));
  }
  return batches;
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
    if (withPlan) result.plan = plan(program);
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
    entries.push_back(std::move(item));
  }
  return {{"version", 1}, {"ok", ok}, {"requestedTarget", options.target},
          {"exports", Json::Array(options.exports.begin(), options.exports.end())}, {"entries", entries}};
}
}
