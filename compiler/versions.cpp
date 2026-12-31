#include "versions.hpp"

#include "access.hpp"
#include "disjoint.hpp"
#include "layout.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
Set<> capturedReads(const Program& program, Node call) {
  Set<> result;
  auto fn = call->op == Call ? program.functions.find(call->name) : nullptr;
  if (!fn) return result;
  std::vector<Node> args;
  for (size_t i = 0; i < fn->params.size(); ++i)
    args.push_back(fn->params[i]->type->resource() ? call->args[i] : fn->params[i]);
  for (auto& [k, mode] : program.effects(replace(call, {.args = args})))
    if (mode.starts_with("read")) result.add(k);
  return result;
}

namespace {
Set<> changes(string_view name, const Table<Function>& functions) {
  Set<> result;
  for (Node s : functions.at(name).body)
    for (auto [key, mode] : inspect(s, functions).uses)
      if (writes(mode)) result.add(key.ends_with(".vertices") ? key.substr(0, key.size() - 9) : key);
  return result;
}

bool pointwise(const Program& program, const Function& fn) {
  // One image cannot be fetched and written in the same layout, so it always needs a second version.
  if (!fn.entry() || fn.body.size() != 1 || fn.body[0]->op != Parallel ||
      std::ranges::any_of(fn.params, [](Node p) { return p->type->image(); }))
    return false;
  Node loop = fn.body[0];
  // The only store terminates the lane. Every source is read before it.
  return !loop->body.empty() && loop->body.back()->op == Store && !contain(loop->body.drop(1), Store) &&
         std::ranges::all_of(walk(loop), [&](Node n) {
           return capturedReads(program, n).empty() && (!is(n, Load, Store) || same(n->args[1], loop->args[0]));
         });
}

Node shared(Node x) {
  if (x->op == Select) return replace(x, {.args = {{x->args[0], shared(x->args[1]), shared(x->args[2])}}});
  if (x->op == Sequence) return replace(x, {.args = each(x->args, shared)});
  return is(x, Var, MeshRef, ObjectField) || isPart(x) ? make(Share, x->type, {x}, {}, {}, x->site) : x;
}

// Keep every parent handle alive until the operation finishes.
Node named(Program& program, Node x, std::vector<Node>& before) {
  if (is(x, Var, Literal, MeshRef)) return x;
  if (isPart(x)) x = replace(x, {.args = {{named(program, x->args[0], before), x->args[1]}}});
  Node var = program.temporary(isPart(x) ? "vgPart" : "vgArg", {}, x->type);
  before.push_back(make(Let, {var, x}, {}, {}, x->site));
  return var;
}

// Read values now, but only remember the coordinates of writable arguments. Resolve these against the current
// root after the last argument, then check exclusivity before protecting any overlapping input.
Node placed(Program& program, Node x, const std::vector<size_t>& changed, bool external) {
  if (std::ranges::none_of(x->args, isPart)) return x;
  std::vector<Node> before, args(x->args.begin(), x->args.end());
  auto coordinates = [&](auto& self, Node a) -> Node {
    if (!isPart(a)) return a;
    Node base = self(self, a->args[0]);
    return replace(a, {.args = {{base, named(program, a->args[1], before)}}});
  };
  auto writable = [&](size_t i) { return std::ranges::find(changed, i) != changed.end(); };
  for (size_t i = 0; i < args.size(); ++i)
    args[i] = writable(i) ? coordinates(coordinates, args[i]) : named(program, args[i], before);
  for (size_t i : changed)
    if (isPart(args[i])) args[i] = named(program, args[i], before);
  std::vector<Node> protect;
  for (size_t i = 0; i < args.size(); ++i) {
    if (x->op != Call || external || !isPart(x->args[i])) continue;  // Native calls enforce their own exclusivity.
    for (size_t j : changed) {
      if (!isPart(x->args[j]) || location(x->args[i]) != location(x->args[j])) continue;
      if (!writable(i)) protect.push_back(make(Apart, {args[i], args[j]}));
      else if (j < i) before.push_back(make(Distinct, {args[i], args[j]}, {}, {}, x->site));
    }
  }
  return make(Sequence, x->type, {replace(x, {.args = args})}, {}, before + protect, x->site);
}

// Let a copy own the storage when the source is replaced before its next use.
std::vector<Node> unshared(const Program& program, Nodes body) {
  std::vector<Node> result;
  for (size_t i = 0; i < body.size(); ++i) {
    Node s = body[i];
    result.push_back(replace(s, {.body = unshared(program, s->body)}));
    if (!is(s, Let, Assign)) continue;
    Set<Node> sources;
    for (Node n : walk(s))
      if (is(n, Share, Reshape)) sources.add(n->args[0]);
    for (Node v : sources) {
      if (v->op != Var || v->type->objects() || program.arrays.has(v->name)) continue;
      auto rest = body.skip(i + 1);
      auto use = std::ranges::find_if(rest, [&](Node s) {
        return std::ranges::any_of(walk(s), [&](Node n) { return same(n, v) || is(n, Return, Break, Continue); });
      });
      if (use != rest.end() && (*use)->op == Assign && same((*use)->args[0], v) && !occurs(v, {(*use)->args[1]}))
        result.push_back(make(Unshare, {v}));
    }
  }
  return result;
}

// Every ancestor of a modified cell, including a nested table, must be private.
Node writing(Node x) {
  if (!is(x, Member, ObjectField) && !isPart(x)) return x;
  return replace(x, {.args = Nodes{writing(x->args[0])} + x->args.skip(1),
                     .name = x->op == ObjectField ? "write" : x->name});
}
}

void shareValues(Program& program) {
  Table<Set<>> globalsWritten;
  for (auto& [name, fn] : program.functions) {
    auto& own = globalsWritten[name];
    for (auto key : changes(name, program.functions))
      if ((program.arrays.has(key) || program.meshes.has(key)) &&
          std::ranges::none_of(fn.params, [&](Node p) { return p->name == key; }))
        own.add(key);
  }
  Set<> allocated;
  auto rewrite = [&](auto& rewrite, Node x) -> Node {
    if (x->args.empty() && x->body.empty()) return x;
    auto change = [&](Node n) { return rewrite(rewrite, n); };
    auto args = each(x->args, change);
    if (is(x, Let, Assign, Return) && !args.empty() && args.back()->type->resource()) {
      const bool copied = x->op == Assign && isPart(args[0]);
      if (!copied && (x->op != Return || !allocated.has(args.back()->name))) args.back() = shared(args.back());
    }
    if (is(x, Reshape, Build))
      // C++ copies the chosen handle, so the callee can only mark that copy.
      for (Node& a : args)
        if (a->op == Select && a->type->array()) a = shared(a);
    auto fn = x->op == Call ? program.functions.find(x->name) : nullptr;
    std::vector<size_t> changed;
    if (is(x, Assign, Clear)) changed.push_back(0);
    if (fn) {
      for (size_t i = 0; i < fn->params.size(); ++i)
        if (fn->writable.has(fn->params[i]->name) || (fn->external && fn->external->at(i).ends_with("write")))
          changed.push_back(i);
      if (!fn->external) {
        Set<> borrowed, parts;
        const bool direct = pointwise(program, *fn);
        for (size_t i : changed) {
          auto place = location(args[i]);
          if ((!direct || isPart(args[i])) && !place.empty()) borrowed.add(place[0]);
          if (isPart(args[i])) parts.add(place.at(0));
        }
        auto& written = globalsWritten.at(x->name);
        for (size_t i = 0; i < fn->params.size(); ++i) {
          Node p = fn->params[i], a = args[i];
          if (!p->type->resource() || fn->writable.has(p->name)) continue;
          // A pair of parts uses Apart. For a parent and a part, keep the input independently.
          auto kept = [&](string_view name) { return borrowed.has(name) && !(isPart(a) && parts.has(name)); };
          if ((fn->stage == "cpu" && a->op == Select) || std::ranges::any_of(walk(a), [&](Node v) {
                return v->type->resource() && (kept(v->name) || written.has(v->name));
              }))
            args[i] = shared(a);
        }
      }
    }
    if (x->op == Store) args[0] = writing(args[0]);
    for (size_t i : changed) args[i] = writing(args[i]);
    x = replace(x, {.args = args, .body = each(x->body, change)});
    return fn || is(x, Assign, Clear) ? placed(program, x, changed, fn && fn->external) : x;
  };
  for (auto& [_, fn] : program.functions) {
    if (fn.stage != "cpu") continue;
    allocated = {};
    for (Node n : walk(fn.body))
      if (n->op == Let && is(n->args[1], Allocate, Build)) allocated.add(n->args[0]->name);
    fn.body = unshared(program, each(fn.body, [&](Node s) { return rewrite(rewrite, s); }));
  }
}

namespace {
// Returns true if every load reads the element that its own store writes. The load then runs after the lane has claimed
// the element.
bool guardedUpdates(Nodes stores, Nodes loads) {
  size_t found = 0;
  for (Node s : stores)
    for (Node n : walk(s->args.back())) found += n->op == Load && same(n->args, s->args.first(2));
  return found == loads.size();
}

// Returns the statements that reserve this element for the lane, and an expression for the previous writer. If not
// `sparse`, the expression itself reserves the element. The writer is lane+1, or zero if there was none.
std::pair<std::vector<Node>, Node> reserveWriter(Program& program, Node owner, Node index, bool sparse) {
  if (!sparse) return {{}, make(Reserve, I32, {owner, index})};
  // One immutable key per lane. A slot stores lane+1, so a collision can
  // compare the actual key without publishing a second word. Either every
  // valid key fits directly or there are at least twice as many slots as lanes.
  Node keys = index->args[0], size = make(Length, I32, {owner});
  Node slot = program.temporary("vgSlot", {}, I32), old = program.temporary("vgWriter", {}, I32);
  Node zero = number(0), one = number(1);
  Node first = make(Select, I32, {make(Less, BOOL, {index, size}), index, make(Mod, I32, {index, size}, "natural")});
  Node reserve = make(Reserve, I32, {owner, slot});
  Node other = make(Load, I32, {keys, make(Sub, I32, {old, one})});
  Node taken = make(NotEqual, BOOL, {other, index});
  Node retry = make(Select, BOOL, {make(Equal, BOOL, {old, zero}), boolean(false), taken});
  Node next = make(Add, I32, {slot, one});
  Node advance = make(Select, I32, {make(Equal, BOOL, {next, size}), zero, next});
  return {{make(Let, {slot, first}), make(Let, {old, reserve}),
           make(While, {retry}, {}, {make(Assign, {slot, advance}), make(Assign, {old, reserve})})}, old};
}
}

std::optional<bool> covers(const Program& program, string_view name, Node count, Node a,
                           const std::vector<int>& order) {
  // Never read back a count just for this.
  if (is(count, Indirect, DeviceLength)) return count->op == Indirect && count->name == a->name;
  auto fixed = program.fixed(name);
  auto live = program.live(name);
  auto known = [&](Node side) -> std::optional<int64_t> {
    if (side->op == Literal) return int64_t(constant(side).number);
    if (side->op == Length && has(program.functions.at(name).params, side->args[0]) && !live.has(side->args[0]->name))
      return program.room(name, side->args[0]).number;
    auto array = is(side, Length, Axis) ? fixed.find(side->args[0]->name) : nullptr;
    if (!array) return {};
    auto sides = program.shapes.find(side->args[0]->name);
    if (side->op == Axis) return sides ? std::optional(sides->at(side->name[0] - '0')) : std::nullopt;
    return array->second.number;
  };
  auto total = [&](Nodes list) {
    std::optional<int64_t> result = 1;
    for (Node side : list) result = result && known(side) ? std::optional(*result * *known(side)) : std::nullopt;
    return result;
  };
  auto counts = axes(count), sides = axes(shape(a));
  if (counts.size() != sides.size()) {  // A map visits all elements of a multidimensional array in one dimension.
    auto n = total(counts), size = total(sides);
    return n && size ? std::optional(*n == *size) : std::nullopt;
  }
  std::optional<bool> result = true;
  for (size_t k = 0; k < counts.size(); ++k) {
    Node side = counts[order.empty() ? k : order[k]];
    if (same(side, sides[k])) continue;
    auto n = known(side), size = known(sides[k]);
    if (!n || !size) result.reset();
    else if (*n != *size) return false;
  }
  return result;
}

std::pair<Node, Access> versionLoop(Program& program, Batch& batch, Node loop, const Access& access,
                                    Table<Type>& scope) {
  Node lane = loop->args[0], count = loop->args[1];
  if (count->op == Literal && constant(count).number <= 1 && access.samples.empty()) return {loop, access};
  auto nodes = walk(loop->body);
  Table<std::vector<Node>, Node> stored;
  Table<Set<>, Node> reads;
  Set<Node> steady;
  for (Node x : nodes) {
    if (is(x, Store, Merge)) stored[x->args[0]].push_back(x);
    if (x->op == Call) reads[x] = capturedReads(program, x);
    if (x->op == Load)
      if (auto mode = access.uses.find(x->args[0]->name); mode && *mode == "read") steady.add(x->args[0]);
  }
  Table<Node, Node> outputs, owners;
  std::vector<Node> prefix;
  Node last = loop->body.empty() ? Node() : loop->body.back();
  while (last && last->op == If && !last->body.empty()) last = last->body.back();
  // Two properties matter for each array. If the stores cannot be proved disjoint, an owner array accepts the first
  // writer of an element and reports the second. If a lane may read an element that another lane stores, the stores go
  // to a new version, which replaces the array after the launch. The batch records both arrays for later passes.
  for (auto& [a, stores] : stored) {
    const bool direct = std::ranges::all_of(stores, [&](Node n) {
      return affine(n->args[1], lane) == std::pair<int64_t, int64_t>(1, 0);
    });
    std::vector<Node> loads, readers;
    for (Node n : nodes)
      if (n->op == Load && same(n->args[0], a)) loads.push_back(n);
    for (auto& [call, names] : reads)
      if (names.has(a->name)) readers.push_back(call);
    const bool captured = access.samples.has(a->name) || !readers.empty();
    // The library guarantees that a compaction writes every kept element to a different index.
    const bool separate = direct || loop->name == "compact" || disjoint(loop, a, steady, false);
    const bool inplace = !captured && (loads.empty() || guardedUpdates(stores, loads) ||
                                       (separate && disjoint(loop, a, steady, true)));
    if (!direct && stores[0]->op == Store) {
      // A single final store cannot be read back in the same lane.
      const bool readback = !inplace && !(stores.size() == 1 && stores[0].at == last.at);
      const bool checked = stores.size() == 1 && access.conflicts.has({a->name, a->name});
      if (readback || (!checked && !separate)) {
        Node owner = owners[a] = program.temporary(text("vgWriter_", a->name), {});
        scope[owner->name] = owner->type;
        batch.owners[owner->name] = a->name;
        Node key = stores[0]->args[1];
        if (inplace && stores.size() == 1 && key->op == Load && same(key->args[1], lane) && !stored.has(key->args[0]) &&
            same(count, make(Length, I32, {key->args[0]})) && !contain(loop->body, For, While))
          batch.sparseKeys[owner->name] = key->args[0]->name;
      }
    }
    if (inplace) continue;
    Node output = outputs[a] = program.temporary(text("vgNext_", a->name), {}, a->type);
    scope[output->name] = a->type;
    const auto whole = overwrites(loop, a, readers);
    const auto full = direct || whole ? covers(program, batch.function, count, a, whole.value_or(std::vector<int>()))
                                      : false;
    if (full != false && !whole) {
      // A conditional store or a store to one field can leave old data in the element, so the lane copies the element
      // first. A loop with guarded accesses may have more lanes than the array has elements.
      Node seed = make(Store, {output, lane, make(Load, a->type->element, {a, lane})});
      if (!full) {
        // Vulkan length binding ran before version lowering.
        auto packets = program.packets(batch.function);
        auto packet = packets.find(a);
        auto lanes = axes(lane), sides = axes(packet ? make(DeviceLength, I32, {*packet}) : shape(a));
        for (size_t k = 0; k < std::min(lanes.size(), sides.size()); ++k)
          seed = make(If, {make(Less, BOOL, {lanes[k], sides[k]})}, {}, {seed});
      }
      prefix.push_back(seed);
    }
    batch.versions[output->name] = {a->name, full ? std::optional(!*full) : std::nullopt};
  }

  if (outputs.empty() && owners.empty()) return {loop, access};
  // In a lane, subsequent reads must see its own writes. An owner query
  // distinguishes these from writes by other lanes at a computed subscript.
  Set<Node> seen;
  auto transform = [&](auto& transform, Node n) -> Node {
    auto change = [&](Node x) { return transform(transform, x); };
    if (auto [yes, no] = branches(n); n->op == If && !no.empty()) {
      Node test = change(n->args[0]);
      auto before = seen;
      auto then = each(yes, change);
      auto after = std::exchange(seen, before);  // Each arm starts with what is stored before both.
      auto other = each(no, change);
      seen.add(after);
      then.push_back(replace(n->body.back(), {.body = other}));
      return replace(n, {.args = {{test}}, .body = then});
    }
    if (is(n, For, While))
      // Even the condition may observe stores from a previous pass.
      for (Node x : walk(n))
        if (x->op == Store) seen.add(x->args[0]);
    if (n->op == Call) {
      auto names = capturedReads(program, n);
      if (std::ranges::any_of(seen, [&](Node a) { return outputs.has(a) && names.has(a->name); })) {
        // A helper that reads a captured array must also see this lane's writes.
        auto& fn = program.functions.at(n->name);
        if (fn.body.size() != 1 || fn.body[0]->op != Return)
          fail("E0103", "Read after a parallel store in a helper: pass the element as a value", n->site);
        Table<Node, Node> values;
        std::vector<Node> before;
        for (size_t i = 0; i < fn.params.size(); ++i) {
          Node p = fn.params[i], arg = change(n->args[i]);
          if (!arg->args.empty()) {
            Node var = program.temporary("vgArg", {}, p->type);
            before.push_back(make(Let, {var, arg}));
            arg = var;
          }
          values[p] = arg;
        }
        Node value = change(substitute(fn.body[0]->args[0], values));
        return before.empty() ? value : make(Sequence, n->type, {value}, {}, before);
      }
    }
    n = rebuilt(n, change);
    if (!is(n, Load, Store, Merge)) return n;
    Node a = n->args[0], index = n->args[1];
    auto output = outputs.find(a), owner = owners.find(a);
    if (n->op == Load) {
      if (!output || !seen.has(a)) return n;
      Node mine;
      if (owner) {
        mine = make(Owned, BOOL, {*owner, index});
      } else if (same(index, lane)) {
        return replace(n, {.args = {{*output, index}}});
      } else {
        auto lanes = axes(lane), at = axes(index);
        for (size_t k = 0; k < std::min(lanes.size(), at.size()); ++k) {
          Node equal = make(Equal, BOOL, {lanes[k], at[k]});
          mine = mine ? make(Select, BOOL, {mine, equal, boolean(false)}) : equal;
        }
      }
      return make(Select, n->type, {mine, replace(n, {.args = {{*output, index}}}), n});
    }
    seen.add(a);
    if (output) n = replace(n, {.args = Nodes{*output} + n->args.skip(1)});
    if (!owner) return n;
    auto site = n->site ? n->site : loop->site;
    auto ticket = text(program.sites.size());
    program.sites.push_back(site ? keep(site->show()) : "parallel store");
    auto [probe, old] = reserveWriter(program, *owner, index, batch.sparseKeys.has((*owner)->name));
    std::vector<Node> args{old, index};
    if (program.target == "vulkan") args.insert(args.begin(), faultBuffer(program));
    n = make(If, {make(Claim, BOOL, args, ticket, {}, site)}, {}, {n});
    if (probe.empty()) return n;
    probe.push_back(n);
    return make(Block, {}, {}, probe);
  };

  auto body = each(loop->body, [&](Node s) { return transform(transform, s); });
  loop = replace(loop, {.body = prefix + body});
  auto result = inspect(loop, program.functions);
  result.conflicts = access.conflicts;
  for (auto& [a, _] : stored)
    if (auto order = access.writesEach.find(a->name))
      result.writesEach[outputs.has(a) ? outputs.at(a)->name : a->name] = *order;
  for (Node s : prefix)
    if (s->op == Store) result.writesEach[s->args[0]->name];
  return {loop, result};
}
}
