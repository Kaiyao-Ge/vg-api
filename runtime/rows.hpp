#pragma once
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <thread>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace vg {
// One team per Program. The caller owns the context until all slices have returned.
class RowTeam {
public:
  using Kernel = void (*)(void*, int, int);
  using Step = void (*)(void*, int, int, int);

private:
  static constexpr int capacity = 6;
  // Generated x64 arithmetic uses SSE/AVX. Copy MXCSR directly, including
  // FTZ and DAZ, which the C floating-point environment need not preserve.
#if defined(_M_X64) || defined(__x86_64__)
  static constexpr bool parallel = true;
  static unsigned mode() { return _mm_getcsr(); }
  static void apply(unsigned value) { _mm_setcsr(value); }
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
  static constexpr bool parallel = true;
  static uint64_t mode() {
    uint64_t value;
    asm volatile("mrs %0, fpcr" : "=r"(value));
    return value;
  }
  static void apply(uint64_t value) { asm volatile("msr fpcr, %0" : : "r"(value)); }
#else
  static constexpr bool parallel = false;
  static unsigned mode() { return 0; }
  static void apply(unsigned) {}
#endif
  struct Worker {
    std::thread thread;
    std::atomic<int> ready{0};
    Kernel kernel{};
    void* context{};
    int begin{}, end{};
    decltype(mode()) control{};

    // The two handoffs publish the slice and then its writes. Only the caller
    // sets ready, and only this worker clears it. A null kernel requests exit.
    void loop() {
      for (;;) {
        ready.wait(0, std::memory_order_acquire);
        if (!kernel) return;
        apply(control);
        kernel(context, begin, end);
        ready.store(0, std::memory_order_release);
        ready.notify_one();
      }
    }
    void wake() {
      ready.store(1, std::memory_order_release);
      ready.notify_one();
    }
    ~Worker() {
      if (!thread.joinable()) return;
      kernel = nullptr;
      wake();
      thread.join();
    }
  } workers[capacity - 1];

  std::atomic_flag busy{};
  int started = 1, limit = 0;

  int prepare(int count) {
    if (!limit) {
      const char* setting = std::getenv("VG_THREADS");
      limit = setting && std::string_view(setting) == "1" ? 1 :
              int(std::clamp(std::thread::hardware_concurrency(), 1u, unsigned(capacity)));
    }
    while (started < std::min(count, limit)) {
      Worker& worker = workers[started - 1];
      try {
        worker.thread = std::thread(&Worker::loop, &worker);
      } catch (...) {
        // No work has been published yet. Repartition over the threads we got.
        limit = started;
        break;
      }
      ++started;
    }
    return std::min(count, started);
  }

  struct Series {
    int steps;
    void* context;
    Step step;
    std::optional<std::barrier<>> barrier{};

    // Each step can read a neighboring slice from the previous step. The handoff publishes the initial
    // input and the final join publishes the result, so only the boundaries between steps need a barrier.
    static void execute(void* ctx, int begin, int end) {
      auto& s = *static_cast<Series*>(ctx);
      for (int i = 0; i < s.steps; ++i) {
        if (i && s.barrier) s.barrier->arrive_and_wait();
        s.step(s.context, begin, end, i);
      }
    }
  };

  // Generated kernels cannot throw, diagnose, allocate or enter host code.
  int dispatch(int rows, int cols, int cost, void* context, Kernel kernel, Series* series) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    // A reduction iteration does less work than a whole stencil point.
    // Pay for the initial handoff first, then limit workers by slice size.
    constexpr int grain = 64 * 1024;
    const int threshold = (cost > 1 ? 448 : 224) * 1024;
    // Cap before multiplying by cost so even three INT_MAX extents fit.
    int64_t points = std::min<int64_t>(int64_t(rows) * cols, std::max(threshold, capacity * grain));
    int64_t work = points * std::max(cost, 1);
    int wanted = work < threshold ? 1 : int(std::min<int64_t>(rows, work / grain));
    // A serial slice owns no team state. Only a dispatch borrowing workers
    // needs to exclude concurrent or nested use of those workers.
    if (!parallel || wanted < 2 || busy.test_and_set(std::memory_order_acquire)) {
      kernel(context, 0, rows);
      return 1;
    }
    int count = prepare(wanted);
    if (series && count > 1) {
      try {
        series->barrier.emplace(count);
      } catch (...) {
        count = 1;
      }
    }
    auto cut = [=](int i) { return int(int64_t(rows) * i / count); };
    auto control = count > 1 ? mode() : 0;
    for (int i = 1; i < count; ++i) {
      Worker& w = workers[i - 1];
      w.kernel = kernel;
      w.context = context;
      w.begin = cut(i);
      w.end = cut(i + 1);
      w.control = control;
      w.wake();
    }
    kernel(context, 0, cut(1));
    for (int i = 1; i < count; ++i) workers[i - 1].ready.wait(1, std::memory_order_acquire);
    busy.clear(std::memory_order_release);
    return count;
  }

public:
  // Host arithmetic can depend on rounding, exception masks and denormal handling.
  // Sticky exception flags are results of earlier operations, not control bits.
  static std::optional<uint64_t> controls() {
    if (!parallel) return {};
#if defined(_M_X64) || defined(__x86_64__)
    return mode() & ~0x3fu;
#else
    return mode();
#endif
  }

  int run(int rows, int cols, int cost, void* context, Kernel kernel) noexcept {
    return dispatch(rows, cols, cost, context, kernel, nullptr);
  }
  int repeat(int rows, int cols, int steps, void* context, Step step) noexcept {
    if (steps <= 0) return 0;
    // Estimate per step. More steps also mean more joins.
    Series series{steps, context, step};
    return dispatch(rows, cols, 1, &series, Series::execute, &series);
  }
};
}  // namespace vg
