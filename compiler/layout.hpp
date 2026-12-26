#pragma once
// Shared std430 layouts for records, array elements, Mesh data and value arguments.
#include "ir.hpp"

namespace vg {
using Records = Table<Table<Type>>;
constexpr int PUSH_BYTES = 128;  // Every device has this many bytes of push constants. runtime/pipelines.hpp agrees.

inline int width(Type kind) { return kind == VEC2 ? 2 : kind == VEC3 ? 3 : kind == VEC4 ? 4 : 0; }
inline Type vector(int width) { return width == 2 ? VEC2 : width == 3 ? VEC3 : width == 4 ? VEC4 : nullptr; }

struct Layout {
  int size, alignment;
  std::vector<int> offsets = {};

  int align(int offset) const { return (offset + alignment - 1) / alignment * alignment; }
};
using Layouts = Table<Layout, Type>;
Layouts layouts(const Records& records);

// A constant. Vectors, matrices and records have parts. A number holds every value of its type exactly.
struct Value {
  double number = 0;
  std::vector<Value> parts = {};

  bool operator==(const Value&) const = default;
};
std::string show(Type kind, double number);
// The number that a literal spells.
double parsed(string_view literal);
bool computes(Code op);  // Can a constant expression do it?

// Why a constant expression has no value.
struct NoValue {
  std::string reason;
  const Site* site = nullptr;
};
// The first part that keeps this from being a constant expression, or no node.
Node varying(Node node, const Records& records = {});
Value constant(Node node, const Records& records = {});
// One operation at run time: 32 bits for every result, and an error where the language defines none.
double step(Type kind, double value);

std::string pack(Node node, const Layouts& abi);
// The first values of all globals, and where each of them lies with its size.
std::pair<std::string, Table<std::pair<int, int>>> globalsData(const Program& program, const Layouts& abi);
// The components that a swizzle reads.
std::vector<int> components(string_view field);
}
