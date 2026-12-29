#pragma once
// Check user subscripts and derive access guarantees on the final loops.
#include <functional>
#include <unordered_map>

#include "ir.hpp"

namespace vg {
// Arrays that these statements access unconditionally at the launch index. The host checks their lengths even if the
// access also has a per-element check. Ask about the original loop: an inlined helper has a different error site.
Set<Node> directArrays(Node loop, Nodes statements);
// Returns true if these parts of a loop, or the functions that they call, contain a check that can fail: of a subscript,
// of the images of `cube`, or whether a depth image has one sample per pixel. The host makes the checks for direct
// accesses.
bool mayFail(const Program& program, Nodes nodes);
// The arrays that must be at least as long as the launch, because of their direct accesses. Arrays with a live length
// are left out: each access has its own check, or the length is the dispatch count.
std::vector<string_view> dispatchArrays(const Program& program, const Batch& batch, Node loop);
// The coefficients (k, b) of an affine index k*i+b. Follows only literals, negation, addition and subtraction.
// Returns std::nullopt if the index cannot be proved to have this form. The caller then treats it as any other index.
std::optional<std::pair<int64_t, int64_t>> affine(Node expr, Node index);
// If every lane stores a whole element of its own on every path, and no read needs the old element after a store on
// only some paths, returns the axis of the loop that indexes each axis of the array. `readers` are calls that read the
// array. The caller must check separately that the lanes cover the array. Without a value, the launch preserves the old
// contents.
std::optional<std::vector<int>> overwrites(Node loop, Node array, Nodes readers = {});
// Drop every check that host comparisons can cover. Return the loop and those comparisons.
// A check without such a comparison stays. If a comparison fails, the original loop runs with every check.
// The comparisons start at this argument of a check. On Vulkan, `adapt` puts the fault buffer in front of the others.
std::pair<Node, std::vector<Node>> unchecked(Node loop, size_t first = 3);
// Reports an error if two lanes certainly store into the same element, or if a constant range exceeds the length of an
// array. If the count is only known at launch, records in `access` the smallest count that conflicts, and the host
// checks it before the launch. Other overlaps are not reported here: versionLoop tracks the writers at run time if the
// stores may overlap.
void checkParallel(const Program& program, Node loop, Access& access, string_view name);
Node faultBuffer(Program& program);
// Returns a new dispatch packet and the launch that writes this checked count into it.
std::pair<Node, Node> publishCount(Program& program, Node count);
// The variable of a for loop and the constant that its step adds. The constant is zero if the step has another form or
// if the body may change the variable. The caller must then not assume that the loop ends.
std::pair<Node, int64_t> counter(Node loop);
struct CountedRange {
  Node index, bound;
  int64_t start;
};
// At body entry, 0 <= start <= index < bound. Callers must check bound invariance.
// Returns std::nullopt if the loop does not match this pattern. The caller then assumes no limits for the index.
std::optional<CountedRange> countedRange(Node loop);
// Stop loops after a failed check. The check replaces a value by zero, which may keep a loop running forever, or for
// far too many iterations.
//
// A counted loop needs no test if its start and one of its unchanging bounds depend only on literals, lengths, global
// values and `params`, the scalar parameters of an entry. Any other counted loop with an unchanging bound does not
// start after a failed check. All other loops test for a failed check before every iteration.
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
  Table<Node, Node> lets = {};  // An empty node for loop counters, and if sibling scopes give the name other values.
  mutable std::unordered_map<const Op*, std::optional<Form>> forms = {};  // Later definitions can use one many times.

  Node resolve(Node x) const;
  // `term` keeps the expression as a single term. The call operator splits it into terms, but keeps a sum or product
  // as one term if it is not linear or a coefficient overflows. Both return std::nullopt if a part may change while it
  // is in scope, and the call operator also for any type other than int. A proof that needs the integer then fails.
  std::optional<Form> term(Node x) const;
  std::optional<Form> operator()(Node expr) const;

private:
  std::optional<Form> split(Node x) const;
};
Linear linearForms(Node root, std::function<std::optional<int64_t>(Node)> constant = {}, const Set<Node>& steady = {});

// Adds a bounds check to every access that is neither proved nor covered by the host's check of the launch count. An
// access that is certainly out of bounds is a compile error. With `reference`, only covered accesses have no check.
void checkAccess(Program& program, bool reference);
void checkDraws(const Program& program);
// Derivatives compare neighbouring fragments of a draw. Reports an error if a call outside a fragment reaches a
// derivative instruction.
void checkDerivatives(const Program& program);
}
