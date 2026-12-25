#pragma once
#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// A subscript or an extent. The last axis is contiguous.
struct Index {
  std::array<int, 3> at{};
  int rank = 1;

  Index(int i = 0) : at{i} {}
  Index(int y, int x) : at{y, x}, rank(2) {}
  Index(int z, int y, int x) : at{z, y, x}, rank(3) {}

  int least() const { return *std::min_element(at.begin(), at.begin() + rank); }
  // The first axis outside an extent, or its rank.
  int outside(const Index& n) const {
    int k = 0;
    while (k < n.rank && at[k] >= 0 && at[k] < n.at[k]) ++k;
    return k;
  }
  int flat(const Index& n) const {
    int i = at[0];
    for (int k=1; k<n.rank; ++k) i = i*n.at[k] + at[k];
    return i;
  }
  std::string axes() const {
    auto text = std::to_string(at[0]);
    for (int k=1; k<rank; ++k) text += ", " + std::to_string(at[k]);
    return text;
  }
  std::string show() const { return rank > 1 ? "[" + axes() + "]" : axes(); }
};

// Only launches with checked accesses need a ticket. The device reports one
// complete witness. Source text and the (bounded) call history stay on the CPU.
struct Diagnostics {
  struct Trace {
    std::array<const char*, 6> callers{};
    size_t depth{};
    size_t frame{};
    Index range{};

    std::string iteration(int i) const {
      auto lane = range;
      for (int k=range.rank-1; k>0; --k) {
        lane.at[k] = i % range.at[k];
        i /= range.at[k];
      }
      lane.at[0] = i;
      return range.rank > 1 ? "(" + lane.axes() + ")" : lane.axes();
    }
  } current{};
  std::vector<Trace> pending{};
  std::span<const char* const> sites{};

  void enter(const char* caller) {
    if (current.depth < current.callers.size())
      current.callers[current.depth] = caller;
    else {
      for (size_t i=1; i<current.callers.size(); ++i) current.callers[i-1] = current.callers[i];
      current.callers.back() = caller;
    }
    ++current.depth;
  }
  template<class F> decltype(auto) call(const char* caller, F body) {
    const auto saved = current.callers;
    enter(caller);
    struct Restore {
      Trace& trace;
      const decltype(Trace::callers)& saved;
      ~Restore() { trace.callers = saved; --trace.depth; }
    } restore{current, saved};
    return body();
  }

  [[noreturn]] static void fail(const Trace& trace, std::string message, const char* origin,
                                int iteration = -1, int row = -1) {
    if (origin) message += std::string("\n  ") + origin;
    if (trace.frame) message += "\n  frame " + std::to_string(trace.frame);
    if (row >= 0)
      message += "\n  pixel (" + std::to_string(iteration) + ", " + std::to_string(row) + ")";
    else if (iteration >= 0)
      message += std::string(row == -2 ? "\n  vertex " : "\n  iteration ") + trace.iteration(iteration);
    for (size_t i=trace.callers.size(); i>0; --i)
      if (auto caller = trace.callers[i-1])
        message += std::string("\n  called from ") + caller;
    if (trace.depth > trace.callers.size()) message += "\n  ...";
    throw std::runtime_error(message);
  }

  [[noreturn]] void bounds(Index i, Index n, const char* site, int iteration = -1,
                           int row = -1, const Trace* trace = nullptr) const {
    std::string text = trace ? "GPU array index out of bounds" : "Array index out of bounds";
    fail(trace ? *trace : current, "VG E0201  " + text + " (index " + i.show()
         + (n.rank > 1 ? ", shape " + n.show() + ", axis " + std::to_string(i.outside(n))
                       : ", length " + n.show()) + ")", site, iteration, row);
  }

  [[noreturn]] void report(const std::array<int, 16>& packet) const {
    const auto [kind, limit, site, i0, n0, iteration, ticket, row, i1, i2, n1, n2, rank, a, b, c] = packet;
    Index i(i0, i1, i2), n(n0, n1, n2);
    i.rank = n.rank = std::max(rank, 1);
    const auto& trace = pending.at(size_t(ticket));
    auto origin = sites[size_t(site)];
    if (kind == 1) bounds(i, n, origin, iteration, row, &trace);
    if (kind == 3) collision(i, n0, origin, iteration, &trace);
    if (kind == 4) fail(trace, "VG E0202  Expected equal array lengths (" + std::to_string(i0)
                        + " vs " + std::to_string(n0) + ")", origin);
    fail(trace, "VG E0202  GPU range out of bounds (count " + std::to_string(i0)
         + ", limit " + std::to_string(limit) + ")", origin);
  }
  [[noreturn]] void collision(Index i, int previous, const char* site, int lane,
                              const Trace* trace = nullptr) const {
    const auto& at = trace ? *trace : current;
    fail(at, "VG E0203  parallel write conflict at index " + i.show()
         + " with iteration " + at.iteration(previous), site, lane);
  }
};
