#pragma once
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Only launches with checked accesses need a ticket. The device reports one
// complete witness. Source text and the (bounded) call history stay on the CPU.
struct Diagnostics {
  struct Trace {
    std::array<const char*, 6> callers{};
    size_t depth{};
    size_t frame{};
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
      message += std::string(row == -2 ? "\n  vertex " : "\n  iteration ") + std::to_string(iteration);
    for (size_t i=trace.callers.size(); i>0; --i)
      if (auto caller = trace.callers[i-1])
        message += std::string("\n  called from ") + caller;
    if (trace.depth > trace.callers.size()) message += "\n  ...";
    throw std::runtime_error(message);
  }

  [[noreturn]] void bounds(int i, int n, const char* site, int iteration = -1,
                           int row = -1, const Trace* trace = nullptr) const {
    std::string text = trace ? "GPU array index out of bounds" : "Array index out of bounds";
    fail(trace ? *trace : current, "VG E0201  " + text + " (index " + std::to_string(i)
         + ", length " + std::to_string(n) + ")", site, iteration, row);
  }

  [[noreturn]] void report(const std::array<int, 8>& packet) const {
    const auto [kind, limit, site, i, n, iteration, ticket, row] = packet;
    const auto& trace = pending.at(size_t(ticket));
    auto origin = sites[size_t(site)];
    if (kind == 1) bounds(i, n, origin, iteration, row, &trace);
    if (kind == 3) collision(i, n, origin, iteration, &trace);
    fail(trace, "VG E0202  GPU range out of bounds (count " + std::to_string(i)
         + ", limit " + std::to_string(limit) + ")", origin);
  }
  [[noreturn]] void collision(int i, int previous, const char* site, int lane,
                              const Trace* trace = nullptr) const {
    fail(trace ? *trace : current, "VG E0203  parallel write conflict at index " + std::to_string(i)
         + " with iteration " + std::to_string(previous), site, lane);
  }
};
