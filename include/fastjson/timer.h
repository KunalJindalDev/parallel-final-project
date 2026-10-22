// timer.h - wall-clock helpers and per-stage accumulators.
#pragma once
#include <time.h>
#include <cstdint>

namespace fastjson {

inline double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}

// Accumulated per-chunk stage times (seconds). With OpenMP these are summed
// over threads, i.e. CPU-seconds, not wall time; the harness reports both.
struct StageTimes {
    double split = 0, stage1 = 0, stage2 = 0;
    StageTimes& operator+=(const StageTimes& o) { split += o.split; stage1 += o.stage1; stage2 += o.stage2; return *this; }
};

} // namespace fastjson
