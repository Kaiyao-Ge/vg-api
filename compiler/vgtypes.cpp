#include "vgtypes.hpp"

namespace vg {
string_view replaced(string_view name) {
  if (name == "texture") return "sample(img,uv) or img[y,x]";
  if (name == "textureLod") return "sample(img,uv,level)";
  if (name == "textureSize") return "img.length(0) and img.length(1)";
  if (name == "texelFetch") return "img[y,x]";
  if (name == "gl_FragCoord") return "f.pixel";
  return {};
}

string_view surface(Type kind, string_view form) {
  if (kind == DEPTH) return "Surface::Depth32";
  if (form == "f32") return "Surface::Float";
  if (form == "unorm8") return "Surface::Unorm8";
  if (form == "srgb8") return "Surface::Srgb8";
  return "Surface::Half";
}

Type runtimeFunction(string_view name) {
  return name == "nextFrame" ? BOOL : among(name, "seconds", "deltaTime") ? F32 : nullptr;
}

// Returns the set of component names (xyzw, rgba or stpq) that a swizzle uses. Returns an empty view if no set has all
// its letters within the first `size` components.
static string_view letters(string_view field, int size) {
  for (string_view group : {"xyzw", "rgba", "stpq"})
    if (field.find_first_not_of(group.substr(0, size)) == field.npos) return group;
  return {};
}

std::vector<int> components(string_view field) {
  auto group = letters(field, 4);
  std::vector<int> result;
  for (char c : field) result.push_back(int(group.find(c)));
  return result;
}

Node member(Node base, string_view field, const Records& records, const Fail& fail) {
  Type result = nullptr;
  if (int size = width(base->type)) {
    if (letters(field, size).empty() || field.empty() || field.size() > 4)
      fail(join("Invalid swizzle ", field, " for ", base->type));
    if (base->op == Member && width(base->args[0]->type)) {  // p.yx.x is p.y
      std::string own;
      for (int c : components(field)) own += base->name[c];
      base = base->args[0], field = keep(own);
    }
    result = field.size() == 1 ? F32 : vector(int(field.size()));
  } else if (constexpr string_view columns = "xyzw0123"; base->type == MAT4 && field.size() == 1 &&
             columns.find(field) != columns.npos) {
    result = VEC4, field = text(columns.find(field) % 4);  // The name of a column is always its number.
  } else {
    auto record = records.find(base->type->name);
    auto found = record ? record->find(field) : nullptr;
    if (base->type->array() || !found)
      fail(join("Unknown field ", field, " on ", base->type,
                field == "pixel" ? ", only the fragment loop knows it. Pass f.pixel as an argument" : ""));
    result = *found;
  }
  return make(Member, result, {base}, field);
}

// A store keeps its record fields and vector components in one path.
Node storeTarget(Node store, const Records& records) {
  Node target = make(Load, store->args[0]->type->element, store->args.first(2));
  for (auto field : split(store->name, '.')) target = member(target, field, records, {});
  return target;
}

// The types of the parts of a vector, matrix or record.
static std::vector<Type> parts(Type kind, const Records& records) {
  std::vector<Type> result(kind == MAT4 ? 4 : width(kind), kind == MAT4 ? VEC4 : F32);
  if (auto fields = records.find(kind->name))
    for (auto& [_, type] : *fields) result.push_back(type);
  return result;
}

Node filled(Type kind, const Records& records) {
  std::vector<Node> args;
  for (Type part : parts(kind, records)) args.push_back(filled(part, records));
  return args.empty() ? literal(kind, "0") : make(Construct, kind, args);
}

Node filled(Type kind, const Records& records, const Value& value) {
  auto types = parts(kind, records);
  if (types.empty()) return literal(kind, show(kind, value.number));
  std::vector<Node> args;
  for (size_t i = 0; i < types.size(); ++i) args.push_back(filled(types[i], records, value.parts.at(i)));
  return make(Construct, kind, args);
}

bool whole(Node node) {
  return node->type == I32 && (node->op == Neg ? node->args[0] : node)->op == Literal;
}

Node constructor(Type kind, Nodes args, const Fail& fail) {
  auto all = [&](auto fits) { return std::ranges::all_of(args, [&](Node a) { return fits(a->type); }); };
  if (among(kind, I32, F32)) {
    if (args.size() != 1 || !all([](Type t) { return among(t, I32, F32, BOOL); }))
      fail(join("Invalid ", kind, " cast"));
    return make(Cast, kind, args);
  }
  if (kind == MAT4) {
    if (args.size() != 4 || !all([](Type t) { return t == VEC4; })) fail("mat4 expects four columns of vec4");
    return make(Construct, kind, args);
  }
  auto size = [](Type t) { return among(t, I32, F32) ? 1 : t == IVEC2 ? 2 : width(t); };
  int sum = 0;
  for (Node a : args) sum += size(a->type);
  if (args.empty() || !all(size) || (sum != size(kind) && !(args.size() == 1 && sum == 1)))
    fail(join("Invalid constructor for ", kind));
  return make(Construct, kind, args);
}
}
