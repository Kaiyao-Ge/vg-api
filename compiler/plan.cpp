#include "plan.hpp"

#include "access.hpp"
#include "collectives.hpp"
#include "schedule.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "versions.hpp"

namespace vg {
// If the shader only needs a length known on the host, pass that integer instead of binding the array.
// A helper can still need the binding when all the lengths in the loop itself have been replaced.
static bool passLength(Program& program, Batch& batch, string_view name, Type kind) {
  Node length = make(Length, I32, {var(kind, name)});
  auto lengths = batch.lengths;
  lengths[length] = hidden(program, length);
  for (Node loop : batch.loops) {
    if (is(loop, Parallel, Reduce, Scan)) loop = replace(loop, {.args = loop->args.first(2)});
    if (program.effects(substitute(loop, lengths)).has(name)) return false;
  }
  batch.lengths = lengths;
  return true;
}

void finalize(Program& program, bool reference) {
  const bool sequential = reference && program.target == "vulkan";
  std::vector<Batch> batches;
  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    Nodes previous;
    for (Node loop : fn.body) {
      auto targets = loop->op == Coverage ? loop->args.skip(3) : Nodes();
      // Draws that share samples are one pass by definition.
      if (targets.empty() || !same(targets, previous) || (!program.merge && targets[0]->op != Smooth))
        batches.emplace_back().function = name;
      previous = targets;
      auto& batch = batches.back();
      batch.loops.push_back(loop);
      if (auto images = colors(loop); !images.empty() && name.empty()) batch.output = images[0]->name;
    }
  }
  std::vector<Table<Type>> scopes;
  std::vector<Node> coordinates;
  for (auto& batch : batches) {
    auto& original = coordinates.emplace_back();
    // Capture values by copy, but resolve array identities at the call site.
    auto& params = program.functions.at(batch.function).params;
    auto& scope = scopes.emplace_back();
    for (auto& [name, array] : program.arrays) scope[name] = array.first;
    for (Node p : params)
      if (p->type->array()) scope[p->name] = p->type;
    for (auto& [_, packet] : program.packets(batch.function)) scope[packet->name] = packet->type;
    for (auto& [name, to] : program.levels) scope[name] = to->type;
    for (Node& loop : batch.loops) {
      auto access = inspect(loop, program.functions);
      if (loop->op == Parallel) checkParallel(program, loop, access, batch.function);
      if (is(loop, Parallel, Scan)) std::tie(loop, access) = versionLoop(program, batch, loop, access, scope);
      if (sequential && integerSum(loop)) {
        loop = serial(program, loop);
        access = inspect(loop, program.functions);
      }
      Table<Node> sources;
      for (auto& [name, version] : batch.versions) sources[name] = var(scope.at(version.first), version.first);
      for (auto& [name, a] : batch.owners) sources[name] = var(scope.at(a), a);
      original = loop;
      loop = flatten(program, loop, params, sources);
      if (!reference && program.target == "native" && original->op == Parallel)
        schedule(batch, original, loop, params);
      batch.accesses.push_back(access);
    }
  }
  Node fault = program.fault;  // Now every check is known.
  for (auto& [_, fn] : program.functions)
    if (fn.stage == "gpu" && !fn.entry()) {
      auto flat = each(fn.body, [&](Node s) { return flatten(program, s); });
      auto body = stopLoops(make(Block, {}, {}, flat), fault)->body;
      fn.body = {body.begin(), body.end()};
    }
  for (size_t i = 0; i < batches.size(); ++i) {
    auto& batch = batches[i];
    auto& scope = scopes[i];
    Table<string_view> uses;
    Set<Node> params;
    for (Node p : program.functions.at(batch.function).params)
      if (!p->type->resource()) params.add(p);
    Set<> drawn;
    for (size_t j = 0; j < batch.loops.size(); ++j) {
      Node& loop = batch.loops[j];
      loop = stopLoops(loop, fault, params);
      if (fault && program.effects(loop).has(fault->name)) {
        scope[fault->name] = fault->type;
        merge(batch.accesses[j].uses, fault->name, "read");
      }
      for (auto& [resource, mode] : batch.accesses[j].uses) merge(uses, resource, mode);
      for (Node n : attachments(loop)) drawn.add(n->name);
    }
    auto live = program.live(batch.function);
    for (auto& [resource, mode] : uses) {
      auto kind = scope.find(resource);
      // The size of an image reaches the shader as integers. So does the length of an array that the shader does not
      // access, because an array needs memory only when a launch binds it.
      if (mode == "size" && kind && (*kind)->image()) continue;
      if (mode == "size" && kind && program.target == "vulkan" && !live.has(resource) &&
          passLength(program, batch, resource, *kind)) continue;
      if (kind && !drawn.has(resource)) batch.arrays.push_back({resource, *kind, mode});
      else if (kind || resource.ends_with(".vertices")) batch.resources[resource] = mode;
    }
  }
  for (size_t i = 0, all = batches.size(); i < all; ++i) {
    auto [loop, tests] = unchecked(batches[i].loops[0]);
    if (tests.empty()) continue;
    batches[i].fast = int(batches.size());
    auto fast = batches[i];
    fast.schedule = {}, fast.scheduleReason = {};
    fast.loops = {loop}, fast.fast = {}, fast.tests = tests;
    if (fault) {  // Without its last check, the loop at most tests whether an earlier launch has failed.
      auto mode = program.effects(loop).get(fault->name);
      std::erase_if(fast.arrays, [&](auto& a) { return std::get<0>(a) == fault->name && mode.empty(); });
      for (auto& [name, _, access] : fast.arrays)
        if (name == fault->name) access = mode;
    }
    batches.push_back(fast);
  }
  if (!reference && program.target == "vulkan")
    for (size_t i = 0; i < coordinates.size(); ++i) {
      auto& batch = batches[i];
      if (coordinates[i]->op != Parallel) continue;
      orderShader(batches[batch.fast.value_or(int(i))], coordinates[i], program.functions.at(batch.function).params);
    }
  program.plan = batches;
}
}
