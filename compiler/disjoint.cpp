#include "disjoint.hpp"

#include <map>
#include <numeric>
#include <ranges>
#include <unordered_map>

#include "access.hpp"
#include "shapes.hpp"
#include "streams.hpp"

namespace vg {
namespace {
// Every integer is a sum of products here. A factor is the number that `disjoint` gives to a term.
using Factors = std::vector<int>;
using Products = Sum<Factors>;
using Maybe = std::optional<Products>;
using Loops = std::vector<CountedRange>;

const Products ONE{{{}, 1}};

// These give equal results for equal operands.
bool pure(Code op) {
  return among(op, Add, Sub, Mul, Div, Mod, BitAnd, BitOr, BitXor, Not, BitNot, ShiftLeft, ShiftRight, Less, LessEqual,
               Greater, GreaterEqual, Equal, NotEqual, Neg, Index, Select, Load, Length, Axis, Member, Cast,
               Construct, Builtin);
}

// Remove the bounds checks from an expression. Two loads with equal subscripts still give equal values, because both
// give zero if the element does not exist.
Node bare(Node node) {
  if (node->op == Select && node->args[0]->op == Valid) return bare(node->args[1]);
  return rebuilt(node, bare);
}

// Visit every node with the counted loops around it. The limits of a loop index only hold inside the body.
void enclosed(Node node, const Loops& loops, auto& visit) {
  visit(node, loops);
  for (Node x : node->args) enclosed(x, loops, visit);
  auto inner = loops;
  if (node->op == For)
    if (auto range = countedRange(node)) inner.push_back(*range);
  for (Node x : node->body) enclosed(x, inner, visit);
}

// Factors of one product, and terms of a product of two sums. Both can double with every definition. A row-major
// subscript with four axes has products of four factors.
constexpr size_t mostFactors = 8, mostTerms = 64;

Maybe times(const Maybe& a, const Maybe& b) {
  if (!a || !b || a->size() * b->size() > mostTerms) return {};
  Maybe total = Products{};
  for (auto& [x, j] : *a)
    for (auto& [y, k] : *b) {
      Factors both = x;
      both.insert(both.end(), y.begin(), y.end());
      if (both.size() > mostFactors) return {};
      std::ranges::sort(both);
      total = combine<Factors>(total, Products{{both, j}}, k);
    }
  return total;
}

Factors without(Factors factors, int x) {
  factors.erase(std::ranges::find(factors, x));
  return factors;
}

// What is known about the factors.
struct Limits {
  std::map<int, int64_t> least = {};
  std::map<int, Products> most = {};

  // Record 0 <= start <= x < n. If n is a single factor, it is at least start + 1. The limit is ignored if n contains x
  // or a factor with a higher number.
  void counted(int x, const Maybe& n, int64_t start = 0) {
    if (!n) return;
    for (auto& [t, _] : *n)
      if (std::ranges::any_of(t, [&](int y) { return y >= x; })) return;
    auto last = combine<Factors>(n, ONE, -1);
    if (!last) return;
    least[x] = start, most[x] = *last;
    if (n->size() == 1 && n->front().second == 1 && n->front().first.size() == 1) {
      int64_t& known = least[n->front().first[0]];
      known = std::max(known, start + 1);
    }
  }

  bool known(const Factors& t) const {
    return std::ranges::all_of(t, [&](int x) { return least.contains(x); });
  }

  // Returns true if the form is proved to be above zero. In every product that is subtracted, factors are replaced by
  // their upper limits, the innermost first.
  bool positive(Maybe form) const {
    if (!form) return false;
    auto limited = [&](int x) { return most.contains(x); };
    while (true) {
      auto part = std::ranges::find_if(*form, [&](auto& x) {
        return x.second < 0 && known(x.first) && std::ranges::any_of(x.first, limited);
      });
      if (part == form->end()) break;
      auto [t, k] = *part;
      const int x = *std::ranges::find_if(t | std::views::reverse, limited);
      form->erase(part);
      form = combine<Factors>(form, times(Products{{without(t, x), k}}, most.at(x)), 1);
      if (!form) return false;
    }
    int64_t sum = 0;
    for (auto& [t, k] : *form) {
      if (!t.empty() && (k < 0 || !known(t))) return false;
      int64_t product = k;
      for (int x : t)
        if (__builtin_mul_overflow(product, least.at(x), &product)) return false;
      if (__builtin_add_overflow(sum, product, &sum)) return false;
    }
    return sum > 0;
  }

  // Equations that follow from form == 0. If w*a + b is zero and b is between -w and w, both a and b are zero.
  // Returns {form} if it cannot be split, and {ONE}, which is never zero, if form == 0 has no solution.
  std::vector<Products> split(const Products& form) const {
    if (positive(form) || positive(combine<Factors>(Products{}, form, -1))) return {ONE};
    Table<Products, int> strides;
    for (auto& [t, k] : form)
      for (int x : t)
        if (auto& row = strides[x]; !coefficient(row, without(t, x))) row.push_back({without(t, x), k});
    auto equals = [](const Products& a, const Products& b) {
      auto difference = combine<Factors>(a, b, -1);
      return difference && difference->empty();
    };
    for (auto& [_, stride] : strides)
      for (int sign : {1, -1}) {
        auto w = combine<Factors>(Products{}, stride, sign), opposite = combine<Factors>(Products{}, stride, -sign);
        if (!w || !opposite) continue;
        Products a;
        for (auto& [x, s] : strides)
          if (equals(s, *w)) a.push_back({{x}, 1});
          else if (equals(s, *opposite)) a.push_back({{x}, -1});
        auto b = combine<Factors>(form, times(w, a), -1);
        if (!b || std::ranges::any_of(*b, [&](auto& part) {
              return std::ranges::any_of(part.first, [&](int x) { return coefficient(a, {x}); });
            }))
          continue;
        if (!positive(combine(w, b, -1)) || !positive(combine(w, b, 1))) continue;
        std::vector<Products> result{a};
        if (!b->empty())
          for (auto& rest : split(*b)) result.push_back(rest);
        return result;
      }
    return {form};
  }
};

// Returns false if it is proved that all differences are zero in every integer solution of rows == 0, or that there is
// no solution. Returns true if this cannot be proved.
// This is Gaussian elimination in which every product is a separate unknown. That can only add solutions, so the proof
// stays valid. A row has no solution if its coefficients share a divisor that does not divide its constant.
bool solvable(const std::vector<Products>& rows, const std::vector<Products>& differences) {
  std::vector<std::pair<Factors, Products>> solved;
  auto remainder = [&](Maybe row) {
    for (auto& [pivot, known] : solved)
      if (auto k = row ? coefficient(*row, pivot) : 0)
        row = combine<Factors>(combine<Factors>(Products{}, row, coefficient(known, pivot)), known, -k);
    return row;
  };
  for (auto& next : rows) {
    auto row = remainder(next);
    if (!row) return true;  // A coefficient overflowed, so nothing is proved.
    int64_t step = 0, rest = 0;
    for (auto& [t, k] : *row)
      if (t.empty()) rest = k;
      else step = std::gcd(step, k);
    if (step ? rest % step != 0 : rest != 0) return false;
    if (!step) continue;
    for (auto& [_, k] : *row) k /= step;
    solved.push_back({std::ranges::find_if(*row, [](auto& x) { return !x.first.empty(); })->first, *row});
  }
  return std::ranges::any_of(differences, [&](auto& next) {
    auto row = remainder(next);
    return !row || !row->empty();
  });
}

// A term in the subscripts of the two iterations 0 and 1. The side is -1 if both have the same value for it, otherwise
// the iteration that it belongs to.
struct Factor {
  Node term;
  int side;

  bool operator==(const Factor& other) const { return side == other.side && same(term, other.term); }
};
}

bool disjoint(Node loop, Node array, const Set<Node>& steady, bool loads) {
  loop = bare(loop);
  auto lanes = axes(loop->args[0]), counts = axes(loop->args[1]);
  auto linear = linearForms(loop, {}, steady);
  std::vector<std::pair<Node, Loops>> places;
  auto visit = [&](Node n, const Loops& loops) {
    if (is(n, Load, Store, Merge) && same(n->args[0], array)) places.push_back({n, loops});
  };
  for (Node s : loop->body) enclosed(s, {}, visit);

  // Returns true if the value is proved to be the same in all iterations.
  std::unordered_map<const Op*, bool> shared;
  auto common = [&](auto& common, Node x) -> bool {
    x = linear.resolve(x);
    if (auto known = shared.find(x.at); known != shared.end()) return known->second;
    const bool result = x->args.empty()
        ? is(x, Literal, Global) || (x->op == Var && !linear.lets.has(x) && !has(lanes, x))
        : pure(x->op) && (x->op != Load || steady.has(x->args[0])) &&
              std::ranges::all_of(x->args, [&](Node a) { return common(common, a); });
    return shared[x.at] = result;
  };

  // Returns true if two different iterations may touch the same element through the accesses a and b.
  // Each iteration has its own unknowns, except for common values. Equal subscripts give one equation per axis. If the
  // equations force the lanes to be equal, only one iteration touches the element.
  auto meet = [&](const auto& a, const auto& b) {
    Table<int, Factor> numbers;
    Limits limits;
    auto factor = [&](Node term, int side) {
      Factor key{term, common(common, term) ? -1 : side};
      numbers.add(key, int(numbers.size()));
      const int i = numbers.at(key);
      if (is(term, Length, Axis)) limits.least.emplace(i, 0);
      return i;
    };
    std::map<std::pair<const Op*, int>, Maybe> numbered;
    auto number = [&](auto& number, Node x, int side) -> Maybe {
      if (auto known = numbered.find({x.at, side}); known != numbered.end()) return known->second;
      auto form = linear(x);
      if (!form) return {};
      Maybe total = Products{};
      for (auto& [t, k] : *form) {
        Maybe part = ONE;
        if (t && t->op == Mul) {
          part = number(number, t->args[0], side);
          part = times(part, number(number, t->args[1], side));
        }
        // A product that is too long is one unknown.
        if (t && (t->op != Mul || !part)) part = Products{{{factor(t, side)}, 1}};
        total = combine(total, part, k);
      }
      return numbered[{x.at, side}] = total;
    };

    std::vector<Maybe> indices[2];
    for (int side : {0, 1}) {
      auto& [node, loops] = side ? b : a;
      auto counted = [&](Node i, Node n, int64_t start) {
        auto limit = number(number, n, side);
        limits.counted(factor(i, side), limit, start);
      };
      for (size_t k = 0; k < std::min(lanes.size(), counts.size()); ++k) counted(lanes[k], counts[k], 0);
      for (auto& [i, n, start] : loops) counted(i, n, start);
      for (Node x : axes(node->args[1])) indices[side].push_back(number(number, x, side));
    }
    std::vector<Products> rows, differences;
    for (size_t k = 0; k < std::min(indices[0].size(), indices[1].size()); ++k)
      if (auto form = combine(indices[0][k], indices[1][k], -1))
        for (auto& row : limits.split(*form)) rows.push_back(row);
    for (Node i : lanes) {
      const int first = factor(i, 0), second = factor(i, 1);
      differences.push_back({{{first}, 1}, {{second}, -1}});
    }
    return solvable(rows, differences);
  };

  for (auto& a : places) {
    if (a.first->op == Load) continue;
    for (auto& b : places)
      if ((loads || b.first->op != Load) && meet(a, b)) return false;
  }
  return true;
}
}
