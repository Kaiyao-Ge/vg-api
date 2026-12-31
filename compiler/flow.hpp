#pragma once
// Where the arrays of a program come from. The analysis covers every assignment and call, and ignores their order.
#include "ir.hpp"

namespace vg {
// The version of each element input of a stream operation and of its result: the number of the step that wrote it,
// counted from one, or zero at entry. A step can be missing.
struct Edge {
  std::vector<std::pair<Node, int>> inputs;
  std::pair<Node, int> output;
};
std::vector<Edge> streamEdges(Nodes steps);

// A variable of a function, or a global one. The result of a function has no name. An array that only an expression
// makes stands for itself.
struct Variable {
  std::optional<string_view> function, name;
  Node expr = {};

  bool operator==(const Variable& other) const {
    return function == other.function && name == other.name && same(expr, other.expr);
  }
};
using Edges = Table<Set<Variable>, Variable>;

struct Flow {
  Set<Variable> own;  // The parameters and local variables of functions.
  Set<Variable> projected;  // A parameter may denote a fixed-shape part, including through forwarding.
  Edges borrowed;     // writable parameter -> the variables it may stand for
  Edges sources;      // variable -> the variables whose value it may get
  Table<Set<std::optional<int64_t>>, Variable> sizes;  // The lengths of its allocations, nullopt if known at run time.
  Edges limits;       // variable -> the variables whose length its allocations take

  Variable variable(std::optional<string_view> function, string_view name) const;
  // The variable with this name, and if it is a writable parameter, all variables that it may refer to.
  std::vector<Variable> variables(std::optional<string_view> function, string_view name) const;
};
// These variables and every other one that the edges lead to.
template<class K> std::vector<K> reach(const Table<Set<K>, K>& edges, std::vector<K> found) {
  for (size_t i = 0; i < found.size(); ++i)
    for (auto& key : edges.get(found[i]))
      if (std::ranges::none_of(found, [&](auto& x) { return equal(x, key); })) found.push_back(key);
  return found;
}
// Connect the arrays of all functions. Only CPU functions assign one array variable to another. GPU entries write
// elements, so only their parameters are connected.
Flow follow(const Table<Function>& functions, const Set<>& exports);
}
