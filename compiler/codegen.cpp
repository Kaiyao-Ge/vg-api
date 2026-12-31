#include "codegen.hpp"

#include "access.hpp"
#include "collectives.hpp"
#include "files.hpp"
#include "flow.hpp"
#include "regions.hpp"
#include "spirv.hpp"
#include "streams.hpp"

namespace vg {
static bool contains(const Program& program, auto test) {
  return std::ranges::any_of(program.functions, [&](auto& fn) {
    return std::ranges::any_of(walk(fn.second.body), test);
  });
}
bool graphics(const Program& program) {
  return contains(program, [](Node n) { return is(n, Coverage, Present); });
}
bool interactive(const Program& program) {
  return contains(program, [](Node n) { return n->op == Builtin && n->name == "nextFrame"; });
}

bool complete(Node loop) {
  return among(loop->name, "map", "serial") || is(loop, Reduce, Scan) || loop->args.size() > 2;
}

LaunchSize launchSize(const Program& program, const Batch& batch, Node loop) {
  Node count = loop->args[1];
  // The host knows the capacity. The shader reads the actual length,
  // so groups with no live elements still store the identity.
  if (count->op == DeviceLength) return {{}, GROUP_SIZE * GROUP_SIZE};
  // Every result has room for the capacity, and other accesses are checked one by one.
  if (count->op == Indirect) return {};
  if (complete(loop)) {
    if (loop->name == "serial") return {{}, 1};
    if (loop->op != Reduce) return {};
    auto fixed = program.fixed(batch.function);
    auto groups = fixed.find(loop->body.back()->args[0]->name);
    return {{}, (groups ? groups->second.number.value() : 1) * GROUP_SIZE};
  }
  LaunchSize result;
  for (auto name : dispatchArrays(program, batch, loop)) {
    name = batch.origin(name);
    result.limits.push_back({name, std::ranges::any_of(program.functions.at(batch.function).params, [&](Node p) {
                               return p->name == name && p->type->array();
                             })});
  }
  return result;
}

// Images only read come from a sampler. The others are storage images.
static bool fetched(const std::tuple<string_view, Type, string_view>& array) {
  return std::get<Type>(array)->image() && std::get<2>(array) == "read";
}
static bool stored(const std::tuple<string_view, Type, string_view>& array) {
  return std::get<Type>(array)->image() && std::get<2>(array) != "read";
}
static bool plain(const std::tuple<string_view, Type, string_view>& array) { return !std::get<Type>(array)->image(); }

// A depth that the same draw tests is found by name. Cubes are found by slot.
static std::vector<string_view> named(const Batch& batch, const Access& access) {
  std::vector<string_view> result;
  for (auto& [name, _] : access.samples)
    if (batch.resources.has(name)) result.push_back(name);
  for (size_t i = 0; i < batch.arrays.size(); ++i)
    if (access.cubes.has(std::get<0>(batch.arrays[i]))) result.push_back(text("#", i));
  return result;
}

// A smooth draw first loads its samples from the pixels of its targets.
static std::vector<Node> loaded(Node loop) {
  return loop->op == Coverage && loop->args[3]->op == Smooth ? attachments(loop) : std::vector<Node>();
}

// Neighbouring pixels are close in memory along both axes, neighbouring array elements only along rows.
static bool tiled(const Batch& batch, bool sampled) {
  Node loop = batch.loops[0], count = loop->args[1];
  return loop->op == Parallel && !complete(loop) && count->op == Range && count->args.size() == 2 &&
         (sampled || !std::ranges::all_of(batch.arrays, plain));
}

// The bindings of each batch: storage buffers, then sampled images, then storage images.
struct Places {
  std::vector<std::vector<Binding>> rows = {};
  int slots = 0, images = 0, samplers = 0, stores = 0;
};
static Places places(const Program& program, int base) {
  Places result;
  for (auto& batch : program.plan) {
    size_t names = 0;
    for (auto& access : batch.accesses) names = std::max(names, named(batch, access).size());
    result.slots = std::max(result.slots, int(std::ranges::count_if(batch.arrays, plain)));
    result.samplers = std::max(result.samplers, int(std::ranges::count_if(batch.arrays, fetched) + names +
                                                    loaded(batch.loops[0]).size()));
    result.stores = std::max(result.stores, int(std::ranges::count_if(batch.arrays, stored)));
  }
  result.images = std::max(base + result.slots, 1);  // The runtime always has one storage buffer.
  for (auto& batch : program.plan) {
    int buffer = base, sampled = result.images, image = result.images + result.samplers;
    auto& rows = result.rows.emplace_back();
    for (auto& array : batch.arrays) {
      auto& [name, type, mode] = array;
      rows.push_back({name, type, mode, plain(array) ? buffer++ : fetched(array) ? sampled++ : image++});
    }
  }
  return result;
}

std::vector<Node> drawnTargets(const Batch& batch) {
  Node loop = batch.loops[0];
  auto result = attachments(loop);
  for (size_t i = result.size(); i--;)
    if (loop->args[3 + i]->op == In) result.erase(result.begin() + i);
  return result;
}

// One row of plan.txt: how colors blend, then the mesh, the targets and the images sampled.
static std::string drawRow(Node loop, const Table<int>& reads) {
  std::vector<std::string> names;
  auto targets = attachments(loop);
  for (size_t i = 0; i < targets.size(); ++i) {
    Node use = loop->args[3 + i];
    names.push_back(join(use.at == targets[i].at ? "" : join(name(use->op), ":"), targets[i]->name));
  }
  const size_t count = colors(loop).size();
  std::string blend = loop->args[2]->args.size() > 1 ? "discard" : "depth";
  if (count) {
    auto nodes = walk(loop->body);
    auto emit = std::ranges::find_if(nodes, [](Node n) { return n->op == Emit; });
    blend = (*emit)->name.empty() ? "color" : show((*emit)->name);
    auto first = listed(std::span(names).first(count), ",");
    names.erase(names.begin(), names.begin() + count);
    if (names.empty()) names = {"-"};
    names.insert(names.begin(), first);
  }
  names.insert(names.begin(), {blend, show(loop->args[1]->name)});
  for (auto& [read, _] : reads) names.push_back(show(read));
  return listed(names, " ");
}

static std::string shaderCode(const Program& program, const Batch& batch, Node loop, const Places& places,
                              Interface interface, const Access& access, const Layouts& abi, int index,
                              std::map<std::string, std::string>& files, std::map<std::string, int>& kernels) {
  int first = places.images + int(std::ranges::count_if(batch.arrays, fetched));
  for (auto name : named(batch, access)) interface.images[name] = first++;
  const bool begins = loop.at == batch.loops[0].at;
  loop = substitute(loop, batch.lengths);
  if (loop->op != Coverage) {
    const bool tile = tiled(batch, !interface.images.empty());
    // All compute pipelines in one plan have the same layout, entry point and no external specialization.
    // SPIR-V retains the bindings, offsets, workgroup size, diagnostic sites and constants.
    auto shader = computeShader(program, interface, loop, access, abi, tile);
    shader.key.push_back(loop->op == Vertices ? 'v' : 'k');  // The plan distinguishes vertex and array steps.
    auto [firstUse, added] = kernels.emplace(std::move(shader.key), index);
    if (added) files[join(index, ".comp.spv")] = std::move(shader.bytes);
    auto row = loop->op == Vertices ? join("compute ", loop->args[1]->name)
                                    : join("kernel ", batch.function.empty() ? "<static>" : batch.function);
    if (tile) row += join(" /", TILE[0], "x", TILE[1]);
    for (auto& [name, _] : interface.images) row += join(" ", name);
    if (!added) row += join(" =", firstUse->second);
    return row;
  }
  auto row = drawRow(loop, interface.images);
  Node exported = loop->args[2];
  auto nodes = walk(exported);
  if (auto found = std::ranges::find_if(nodes, [](Node n) { return n->op == Instance; }); found != nodes.end()) {
    auto slot = std::ranges::find_if(batch.arrays, [&](auto& a) { return std::get<0>(a) == (*found)->args[0]->name; });
    row += join(" @", slot - batch.arrays.begin());
  }
  if (!exported->name.empty()) row += join(" !", exported->name);
  files[join(index, ".vert.spv")] = vertexShader(program, interface, loop, abi);
  if (exported->args.size() > 1) files[join(index, ".frag.spv")] = fragmentShader(program, interface, loop, abi);
  if (!loaded(loop).empty() && begins)
    std::tie(files[join(index, ".load.vert.spv")], files[join(index, ".load.frag.spv")]) =
        loadShaders(program, loop, first, abi);
  return row;
}

Table<Node> hiddenAxes(const Program& program, Nodes loops) {
  std::vector<Node> bodies(loops.begin(), loops.end());
  for (auto& [_, fn] : helpers(program, loops)) bodies.insert(bodies.end(), fn.body.begin(), fn.body.end());
  Set<> used;
  for (Node n : walk(bodies))
    if (n->op == Global) used.add(n->name);
  Table<Node> result;
  for (auto& [name, length] : program.axes)
    if (used.has(name)) result[name] = length;
  return result;
}

std::vector<string_view> usedMeshes(const Program& program) {
  Set<> used;
  for (auto& [_, fn] : program.functions)
    for (Node n : walk(fn.body))
      if (n->op == MeshRef && std::ranges::none_of(fn.params, [&](Node p) { return same(p, n); })) used.add(n->name);
  std::vector<string_view> result;
  for (auto& [name, _] : program.meshes)
    if (used.has(name)) result.push_back(name);
  return result;
}

Set<> controlArrays(const Program& program) {
  Set<> result;
  for (auto& [_, fn] : program.functions)
    for (Node n : walk(fn.body))
      if (n->op == Publish)
        for (Node a : n->args.drop(1)) result.add(a->name);
  return result;
}

Launches::Launches(const Program& program) : types(layouts(program.records)) {
  auto [data, offsets] = globalsData(program, types);
  size = int(data.size());
  for (auto& [name, value] : program.values)
    globals[name] = {offsets.at(name).first, offsets.at(name).second, value->type};
  Table<int> ends;
  const auto windows = changeWindows(program);
  auto projected = follow(program.source, program.exports).projected;
  for (auto& [name, fn] : program.functions) {
    if (!fn.entry()) continue;
    std::vector<Node> loops, params = fn.params;
    for (auto& batch : program.plan)
      if (batch.function == name)
        for (Node loop : batch.loops) loops.push_back(substitute(loop, batch.lengths));
    hidden[name] = hiddenAxes(program, loops);
    for (auto& [axis, _] : hidden[name]) params.push_back(var(I32, axis));
    auto& places = entries[name] = globals;
    int end = int(data.size());
    for (Node p : params) {
      if (p->type->resource()) continue;
      auto& layout = types.at(p->type);
      end = layout.align(end);
      places[p->name] = {end, layout.size, p->type};
      end += layout.size;
    }
    // A descriptor always covers its parent. Subarrays need no device alignment or per-layer variants.
    auto& partsAt = parts[name];
    if (!projected.empty()) {
      for (Node p : fn.params)
        if (p->type->array() && (projected.has({name, p->name}) || name == program.turner))
          partsAt[p->name] = end, end += 8;
      for (auto& [level, to] : program.levels)
        if (partsAt.has(to->name)) partsAt[level] = end, end += 8;
    }
    if (auto halo = windows.find(name)) {
      changes[name] = {end, halo->first, halo->second};
      end += 8;
    }
    ends[name] = end;
    size = std::max(size, end);
  }
  // One extra word identifies this launch, even if the same inlined access runs repeatedly before the next observation.
  // A launch that only reads the record cannot fail.
  for (auto& batch : program.plan) {
    auto& ticket = tickets.emplace_back();
    if (program.fault && std::ranges::any_of(batch.arrays, [&](auto& a) {
          return std::get<0>(a) == program.fault->name && std::get<2>(a) != "read";
        }))
      ticket = ends.at(batch.function), size = std::max(size, *ticket + 4);
  }
}

// The triangles of a mesh, from the source or from a file beside it.
static std::string meshData(Program& program, string_view name, const Layouts& abi, const Options& options) {
  auto& mesh = program.meshes.at(name);
  std::string data;
  if (mesh.path.empty()) {
    for (Node row : mesh.vertices) data += pack(row, abi);
    return data;
  }
  const auto file = fromUtf8(mesh.path);
  auto path = options.source.parent_path() / file;
  if (!is_regular_file(path) && program.exports.empty()) path = options.samples / file.filename();
  data = contents(path);
  program.files.add(keep(utf8(path)));
  if (data.empty() || data.size() % (3 * abi.at(mesh.vertex).size))
    throw Error(join("Mesh ", name, ": expected complete triangles of ", mesh.vertex));
  return data;
}

void assets(Program& program, const Launches& layout, const Options& options,
            std::map<std::string, std::string>& files) {
  auto& abi = layout.types;
  const bool draws = std::ranges::any_of(program.plan, [](auto& b) { return is(b.loops[0], Vertices, Coverage); });
  const Places places = vg::places(program, draws);
  std::vector<std::string> plan{join("workgroup ", GROUP_SIZE)};
  auto& blob = files["meshes.bin"];
  for (auto name : usedMeshes(program)) {
    auto data = meshData(program, name, abi, options);
    const auto count = data.size() / abi.at(program.meshes.at(name).vertex).size;
    plan.push_back(join("mesh ", name, " ", count, " ", data.size()));
    blob += data;
  }
  if (places.slots) plan.push_back(join("arrays ", places.slots));
  if (std::ranges::any_of(program.plan, [](auto& b) {
        return !std::ranges::all_of(b.arrays, plain) || !loaded(b.loops[0]).empty();
      }))
    plan.push_back(join("images ", places.samplers, " ", places.stores));
  std::map<std::string, int> kernels;
  for (int index = 0, i = 0; auto& batch : program.plan) {
    Interface interface{places.rows[i], layout.size <= PUSH_BYTES ? PUSH : BUFFER};
    for (auto& [name, entry] : layout.entries.at(batch.function))
      interface.fields.push_back({text("v_", name), entry.type, entry.at});
    for (auto& [name, at] : layout.parts.at(batch.function)) {
      interface.fields.push_back({text("v_", name, ".base"), I32, at});
      interface.fields.push_back({text("v_", name, ".count"), I32, at + 4});
    }
    if (auto halo = layout.changes.find(batch.function)) {
      interface.fields.push_back({"vgFirst", I32, halo->at});
      interface.fields.push_back({"vgCount", I32, halo->at + 4});
    }
    if (auto ticket = layout.tickets[i]) interface.fields.push_back({"vgTicket", I32, *ticket});
    for (size_t k = 0; k < batch.loops.size(); ++k)
      plan.push_back(shaderCode(program, batch, batch.loops[k], places, interface, batch.accesses[k], abi,
                                index++, files, kernels));
    ++i;
  }
  for (auto& batch : program.plan) plan.push_back(batch.row());
  for (auto& row : plan) files["plan.txt"] += row + "\n";
  auto data = globalsData(program, abi).first;
  data.resize(layout.size);
  files["globals.bin"] = data;
}
}
