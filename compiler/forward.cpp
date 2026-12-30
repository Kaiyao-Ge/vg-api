#include "forward.hpp"

#include "access.hpp"
#include "streams.hpp"

namespace vg {
namespace {
// Where the value of a scalar comes from: a local or parameter of a function, its result without a variable, or a kind
// of storage.
struct Source {
  string_view function;
  Node var = {};
  string_view kind = {};

  bool operator==(const Source& other) const {
    return function == other.function && kind == other.kind && same(var, other.var);
  }
};

// Turn every range whose count only the device knows into an indirect dispatch. If the count is always the live length
// of an array, its packet already holds the dispatch command. Any other count is checked and published by a separate
// launch. A range over several axes is an error.
std::vector<Node> launches(Program& program, Nodes steps, const Table<Node, Node>& bindings) {
  std::vector<Node> result;
  for (Node step : steps) {
    Node loop = bindings.empty() ? step : substitute(step, bindings);
    if (loop->op == Parallel && loop->name != "map") {
      Node count = loop->args[1], packet;
      if (count->op == Word && count->name == "domain") {
        packet = count->args[0];
      } else if (!contains(count, Word, Load, DeviceLength)) {
        result.push_back(loop);
        continue;
      } else if (count->op == Range) {
        fail("E0102", "vulkan: a range over several axes requires lengths known before the launch", count->site);
      } else {
        Node checked = make(CheckedCount, I32, {faultBuffer(program), count}, {}, {}, loop->site), check;
        std::tie(packet, check) = publishCount(program, checked);
        result.push_back(check);
      }
      loop = replace(loop, {.args = {{loop->args[0], make(Indirect, I32, {packet, packet})}}});
    }
    result.push_back(loop);
  }
  return result;
}
}

void forwardValues(Program& program) {
  const auto functions = program.functions;
  const auto results = scalarOutputs(program);
  string_view name;  // The function that is being read or rewritten.
  Table<Set<>> live;
  for (auto& [key, _] : functions) live[key] = program.live(key);
  auto dynamic = [&](Node source) { return source->op != Var || live.at(name).has(source->name); };

  // Arithmetic and predicates stop forwarding, even when their inputs
  // came from the GPU. A conditional evaluates only its chosen arm.
  auto sources = [&](auto& sources, Node node) -> Set<Source> {
    auto one = [](Source source) { return Set<Source>{{source}}; };
    if (node->op == Sequence) return sources(sources, node->args[0]);
    if (node->op == Select) {
      auto result = sources(sources, node->args[1]);
      result.add(sources(sources, node->args[2]));
      return result;
    }
    if (node->op == Var) return one({name, node});
    if (node->op == Call && functions.has(node->name)) return one({node->name});
    if (node->op == Load) {
      if (results.has(node->args[0])) return one({{}, {}, "scalar"});
      auto result = one({{}, {}, "element"});
      result.add(sources(sources, node->args[1]));
      return result;
    }
    return one({{}, {}, node->op == Length && dynamic(node->args[0]) ? "packet" : "host"});
  };

  // Follow scalars backwards from the launches that need them, and their origins forwards. A scalar with both a launch
  // and an origin on the device is deferred: every variable on its way becomes an array of one element.
  Table<Set<Source>, Source> links;
  Set<Source> references;
  for (auto& [key, fn] : functions) {
    if (fn.stage != "cpu") continue;
    name = key;
    auto link = [&](Source to, Node arg) {
      if (among(arg->type, I32, F32)) links[to].add(sources(sources, arg));
    };
    for (Node n : walk(fn.body)) {
      if (is(n, Let, Assign) && n->args[0]->op == Var) {
        link({name, n->args[0]}, n->args[1]);
      } else if (n->op == Return && !n->args.empty()) {
        link({name}, n->args[0]);
      } else if (n->op == Call && functions.has(n->name)) {
        auto& callee = functions.at(n->name);
        for (size_t i = 0; i < callee.params.size(); ++i) {
          Node p = callee.params[i], a = n->args[i];
          if (among(a->type, I32, F32) && callee.writable.has(p->name))
            references.add({name, a}), references.add({n->name, p});
          link({n->name, p}, a);
        }
      }
    }
  }

  Set<Source> needed;
  Table<Set<>, Source> kinds;
  for (auto& [key, found] : links) {
    if (functions.at(key.function).entry()) needed.add(key);
    auto& own = kinds[key];
    for (auto& s : found)
      if (!s.kind.empty()) own.add(s.kind);
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (auto& [to, found] : links)
      for (auto& key : found) {
        if (!links.has(key)) continue;
        for (auto kind : kinds.at(key)) changed |= kinds.at(to).add(kind);
        if (needed.has(to)) changed |= needed.add(key);
      }
  }
  Set<Source> deferred;
  for (auto& [key, origins] : kinds)
    // C++ calls use the declared scalar ABI even if VG also calls this entry.
    // Writable CPU fields use the same scalar reference ABI at both ends.
    if (std::ranges::any_of(origins, [](auto kind) { return kind != "host"; }) && needed.has(key) &&
        !program.exports.has(key.function) && !functions.at(key.function).external && !references.has(key))
      deferred.add(key);
  // The host allocates temporaries and multiplies several extents before it can launch a loop.
  for (auto& [key, fn] : functions) {
    if (!fn.entry()) continue;
    auto early = program.entering.get(key);
    for (Node loop : fn.body)
      if (loop->args.size() > 1 && loop->args[1]->op == Range) early.push_back(loop->args[1]);
    for (Node n : walk(early)) deferred.erase({key, n});
  }

  Table<Set<>> written;
  Set<> resizes;
  for (auto& [key, fn] : functions) {
    if (!fn.entry()) continue;
    auto& own = written[key];
    for (Node s : fn.body)
      for (auto& [k, mode] : program.effects(s))
        if (writes(mode)) own.add(k);
    for (auto& [_, p] : program.packets(key))
      if (own.has(p->name)) resizes.add(key);
  }

  auto array = [](Node var) { return replace(var, {.type = arrayOf(var->type)}); };
  struct Gather {
    Type kind;
    bool onGpu;
    const Site* site;
    string_view name;
  };
  std::vector<Gather> gathers;

  auto rewrite = [&](auto& rewrite, Node node, bool handle = false, bool save = false) -> Node {
    auto plain = [&](Node n) { return rewrite(rewrite, n); };
    auto element = [&](Node source, Node index, const Site* site) {
      // A fixed array permits a checked 4-byte transfer. A live extent
      // must be checked at the capture point, before any subsequent write.
      const Type kind = source->type;
      const bool onGpu = std::ranges::any_of(sources(sources, index), [&](auto& s) {
        return deferred.has(s) || among(s.kind, "scalar", "packet", "element");
      });
      if (index->op == Index || (!dynamic(source) && !onGpu))
        return make(Snapshot, kind, {source, plain(index)}, {}, {}, site);
      auto known = std::ranges::find_if(gathers, [&](auto& g) {
        return g.kind == kind && g.onGpu == onGpu && (g.site == site || (g.site && site && *g.site == *site));
      });
      string_view gather = known == gathers.end() ? "" : known->name;
      if (gather.empty()) {
        gather = program.temporary("vgGather", {})->name;
        Node data = program.temporary("vgInput", {}, kind);
        Node at = program.temporary("vgAt", {}, onGpu ? INTEGERS : I32);
        Node to = program.temporary("vgOutput", {}, kind);
        Node packet = program.temporary("vgExtent", {});
        program.entering[gather] = {make(Let, {packet, make(Packet, packet->type, {data})})};
        Node i = onGpu ? make(Word, I32, {at}) : at, length = make(DeviceLength, I32, {packet});
        Node valid = make(Valid, BOOL, {faultBuffer(program), i, length}, {}, {}, site);
        Node store = make(Store, {to, number(0), make(Load, kind->element, {data, i})});
        auto& fn = program.functions[gather];
        fn.stage = "gpu", fn.params = {data, at, to}, fn.body = {single({make(If, {valid}, {}, {store})})};
        gathers.push_back({kind, onGpu, site, gather});
      }
      Node value = program.temporary("vgElement", {}, kind);
      Node fresh = make(Let, {value, make(Allocate, kind, {number(1)})});
      Node call = make(Call, {source, rewrite(rewrite, index, onGpu), value}, gather);
      return make(Sequence, kind, {value}, {}, {fresh, call});
    };

    if (node->op == Sequence) {
      Node result = rewrite(rewrite, node->args[0], handle, save);
      return replace(node, {.type = result->type, .args = {{result}}, .body = each(node->body, plain)});
    }
    if (handle) {
      const Type kind = arrayOf(node->type);
      if (node->op == Select)
        return make(Select, kind, {plain(node->args[0]), rewrite(rewrite, node->args[1], true, true),
                                   rewrite(rewrite, node->args[2], true, true)});
      if (node->op == Load) {
        Node source = node->args[0];
        if (!results.has(source)) return element(source, node->args[1], node->site);
        return save && program.arrays.has(source->name) ? make(Snapshot, kind, {source}) : source;
      }
      if (node->op == Length && dynamic(node->args[0])) {
        Node packet = make(Packet, kind, node->args);
        return save ? make(Snapshot, kind, {packet}) : packet;
      }
      if (std::ranges::none_of(sources(sources, node), [&](auto& s) { return deferred.has(s); }))
        return make(Pack, kind, {plain(node)});
    }
    if (node->op == Var && deferred.has({name, node}))
      return handle ? array(node) : make(Word, node->type, {array(node)});
    if (node->op == Call && functions.has(node->name)) {
      auto& callee = functions.at(node->name);
      std::vector<Node> args;
      for (size_t i = 0; i < callee.params.size(); ++i) {
        Node a = node->args[i];
        const bool freeze = callee.stage == "cpu" || (a->op == Length && resizes.has(node->name)) ||
                            (a->op == Load && written.at(node->name).has(a->args[0]->name));
        args.push_back(rewrite(rewrite, a, deferred.has({node->name, callee.params[i]}), freeze));
      }
      Node call = replace(node, {.args = args});
      if (!deferred.has({node->name})) return call;
      return handle ? array(call) : make(Word, node->type, {array(call)});
    }
    if (is(node, Let, Assign) && deferred.has({name, node->args[0]}))
      return replace(node, {.args = {{array(node->args[0]), rewrite(rewrite, node->args[1], true, true)}}});
    if (node->op == Return && deferred.has({name}))
      return replace(node, {.args = {{rewrite(rewrite, node->args[0], true, true)}}});
    return replace(node, {.args = each(node->args, plain), .body = each(node->body, plain)});
  };

  for (auto& [key, fn] : functions) {
    name = key;
    Function changed = fn;
    Table<Node, Node> bindings;
    for (Node& p : changed.params) {
      Source own{name, p};
      if (!deferred.has(own)) continue;
      auto& origins = kinds.at(own);
      Node packed = array(p);
      // The bits now live in a device buffer. A host pointer is neither
      // the scalar value nor evidence that it stayed the same.
      if (auto result = program.results.find(name); result && result->scalars.has(p->name)) {
        result->scalars.erase(p->name);
        result->inputs.add(p->name);
      }
      bindings[p] = make(Word, p->type, {packed}, origins.size() == 1 && origins.has("packet") ? "domain" : "");
      p = packed;
    }
    if (fn.stage == "cpu") {
      if (deferred.has({name})) changed.result = arrayOf(fn.result);
      changed.body = each(fn.body, [&](Node s) { return rewrite(rewrite, s); });
    } else if (fn.entry()) {
      changed.body = launches(program, fn.body, bindings);
    } else {
      continue;
    }
    program.functions[name] = changed;
  }
}
}
