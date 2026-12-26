#include "vg_native.h"
#include <chrono>

// The call at the end of a measurement receives a result of the measured work, so the time includes its completion.
// Every measurement must be short enough for its microseconds to fit into int32_t.
extern "C" int32_t vg_ext_tick(vg_context*, float, int32_t* elapsed) {
    using Clock = std::chrono::steady_clock;
    static thread_local auto start = Clock::now();
    auto now = Clock::now();
    *elapsed = static_cast<int32_t>(std::chrono::duration_cast<std::chrono::microseconds>(now-start).count());
    start = now;
    return 0;
}
