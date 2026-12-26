#pragma once
// Check user subscripts and derive access guarantees on the final loops.
#include <functional>

#include "ir.hpp"

namespace vg {
// Only these accesses require the whole launch domain to fit.
std::vector<Node> directAccesses(Node loop);
// Live extents are checked per access or supply the dispatch count.
std::vector<string_view> dispatchArrays(const Program& program, const Batch& batch, Node loop);
// Coefficients of k*i+b for the small index language we can prove.
std::optional<std::pair<int64_t, int64_t>> affine(Node expr, Node index);
// Does each lane store its whole element of the array on every path? Then nothing needs the old one after the first
// store. A read where only some paths have stored would need it. The readers are calls that read the array.
bool overwrites(Node loop, Node array, Nodes readers = {});
// Drop every check that host comparisons can cover. Return the loop and those comparisons.
std::pair<Node, std::vector<Node>> unchecked(Node loop);
// Prove a conflicting pair of lanes, then defer only identity/size to binding.
void checkParallel(const Program& program, Node loop, Access& access, string_view name);
Node faultBuffer(Program& program);
// Leave a checked count in a packet. Return the packet and the launch that writes it.
std::pair<Node, Node> publishCount(Program& program, Node count);
// The integer that only the step of this loop changes, and the literal that it adds.
std::pair<Node, int64_t> counter(Node loop);
struct CountedRange {
  Node index, bound;
  int64_t start;
};
// At body entry, 0 <= start <= index < bound. Callers must check bound invariance.
std::optional<CountedRange> countedRange(Node loop);
// After a failed check its zeros may keep a loop running for ever, or for far too many rounds.
//
// A loop that counts between values which no check can spoil needs no test: they come from the host, which gives the
// scalar `params` of an entry. Any other counted loop does not start, and all others also stop between rounds.
Node stopLoops(Node root, Node fault, const Set<Node>& params = {});

// An integer as terms with coefficients that are not zero. The constant belongs to the empty term.
template<class K> using Sum = std::vector<std::pair<K, int64_t>>;
using Form = Sum<Node>;
template<class K> int64_t coefficient(const Sum<K>& sum, const K& term) {
  for (auto& [t, k] : sum)
    if (equal(t, term)) return k;
  return 0;
}
// a + scale * b, if both exist and no coefficient is too large.
template<class K> std::optional<Sum<K>> combine(const std::optional<Sum<K>>& a, const std::optional<Sum<K>>& b,
                                                int64_t scale) {
  if (!a || !b) return {};
  auto total = *a;
  for (auto& [term, k] : *b) {
    auto known = std::ranges::find_if(total, [&](auto& x) { return equal(x.first, term); });
    if (known == total.end()) known = total.insert(known, {term, 0});
    int64_t part;
    if (__builtin_mul_overflow(k, scale, &part) || __builtin_add_overflow(known->second, part, &known->second) ||
        known->second == INT64_MIN)
      return {};
  }
  std::erase_if(total, [](auto& x) { return !x.second; });
  return total;
}
// All layers of an image have the same sides, so a side does not depend on the layer it names.
Node anyLayer(Node size);
// Integers as sums of terms that cannot change while they are in scope.
struct Linear {
  std::function<std::optional<int64_t>(Node length)> constant;
  Set<Node> steady;  // Nothing writes these arrays.
  Table<int, Node> writes = {};
  Table<Node, Node> lets = {};  // No value if sibling scopes reuse the name.

  Node resolve(Node x) const;
  std::optional<Form> term(Node x) const;
  std::optional<Form> operator()(Node expr) const;
};
Linear linearForms(Node root, std::function<std::optional<int64_t>(Node)> constant = {}, const Set<Node>& steady = {});

void checkAccess(Program& program, bool reference);
void checkDraws(const Program& program);
// Only a fragment has neighbours. Find the calls elsewhere that reach such an instruction.
void checkDerivatives(const Program& program);
}
