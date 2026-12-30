#include "plan.hpp"

#include "access.hpp"
#include "collectives.hpp"
#include "schedule.hpp"
#include "shapes.hpp"
#include "streams.hpp"
#include "turns.hpp"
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
  Table<size_t> nextPacket;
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
      // An indirect command is also a device read, even if the shader never loads the command itself.
      if (auto slots = program.regions.find(batch.function)) {
        auto& packets = program.reuse.at(slots->binding).packets;
        merge(access.uses, packets.at(nextPacket[batch.function]++)->name, "read");
      }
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
  if (program.library.has("vgTurn") && program.target == "vulkan" && !sequential) {
    const size_t all = batches.size();
    for (size_t i = 0; i < all; ++i)
      if (batches[i].tests.empty()) turn(program, batches, i, batches[i].fast.value_or(int(i)));
    // A turned read may have been the last use of its source or the last check that needed a fault ticket.
    // Keep the binding order and the proofs about stores, which the rewrite leaves alone.
    for (size_t i = all; i < batches.size(); ++i) {
      auto& variant = batches[i];
      auto& access = variant.accesses[0];
      auto actual = inspect(variant.loops[0], program.functions);
      actual.writesEach = access.writesEach;
      actual.conflicts = access.conflicts;
      access = std::move(actual);
      auto live = program.live(variant.function);
      for (auto& [name, type, _] : std::exchange(variant.arrays, {})) {
        auto mode = access.uses.get(name);
        if (mode.empty() || (mode == "size" && !live.has(name) && passLength(program, variant, name, type))) continue;
        variant.arrays.emplace_back(name, type, mode);
      }
    }
    if (batches.size() > all) {
      Program own;
      own.target = program.target;
      program.turner = fresh(program.reserved, "vgTurn");
      // It gets the source location of the first loop that can use it.
      auto user = std::ranges::find_if(batches, [](auto& b) { return b.turn.has_value(); });
      own.functions[program.turner] = program.functions[program.turner] =
          expanded(program, "vgTurn", user->loops[0]->site);
      finalize(own, sequential);
      batches.insert(batches.end(), own.plan.begin(), own.plan.end());
    }
  }
  if (!reference && program.target == "vulkan")
    for (size_t i = 0; i < coordinates.size(); ++i) {
      auto& batch = batches[i];
      if (coordinates[i]->op != Parallel) continue;
      if (batch.turn) batch.scheduleReason = "layout copy variant";
      else
        orderShader(batches[batch.fast.value_or(int(i))], coordinates[i], program.functions.at(batch.function).params);
    }
  program.plan = batches;
}
}
