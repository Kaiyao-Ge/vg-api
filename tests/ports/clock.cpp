#include "vg_native.h"
#include <chrono>

// The end call receives an observed result to include queue completion.
// Each sample is shorter than the signed microsecond clock's range.
extern "C" int32_t vg_ext_tick(vg_context*, float, int32_t* elapsed) {
    using Clock = std::chrono::steady_clock;
    static thread_local auto start = Clock::now();
    auto now = Clock::now();
    *elapsed = static_cast<int32_t>(std::chrono::duration_cast<std::chrono::microseconds>(now-start).count());
    start = now;
    return 0;
}
