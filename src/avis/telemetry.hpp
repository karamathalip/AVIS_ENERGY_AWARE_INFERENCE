#pragma once

// This header declares the background GPU-telemetry poller: a class that
// spawns a detached thread which repeatedly queries NVML for power, thermal,
// clock and memory statistics, integrates energy consumption over time, and
// runs the thermal-emergency watchdog — all without ever taking a lock that
// the main inference thread could contend on.

#include <atomic>   // lock-free single-writer/multi-reader telemetry slots
#include <chrono>   // std::chrono::milliseconds for the poll period
#include <cstdint>  // uint64_t for the energy accumulator / sample counter
#include <memory>   // std::shared_ptr for the State block and NVML/governor deps

#include "gpu_control.hpp"  // NvmlSession, ClockGovernor

namespace avis {

// Point-in-time view of the GPU assembled from the atomic slots.
// Values are independent relaxed loads: each field is internally consistent,
// the set as a whole is "within one poll period" consistent — exactly what a
// scheduling policy needs, with zero locking on the reader side.
struct TelemetrySnapshot {
    double   power_w        = 0.0;  // instantaneous board power draw, in watts
    unsigned temp_c         = 0;    // GPU core temperature, in Celsius
    unsigned sm_clock_mhz   = 0;    // current Streaming Multiprocessor clock, MHz
    unsigned mem_clock_mhz  = 0;    // current VRAM/memory clock, MHz
    unsigned vram_used_mb   = 0;    // VRAM currently allocated, megabytes
    unsigned vram_total_mb  = 0;    // total VRAM capacity, megabytes
    unsigned gpu_util_pct   = 0;    // percentage of the last sampling period the GPU was busy
    uint64_t energy_nj      = 0;    // monotonic since telemetry start
    uint64_t sample_count   = 0;    // how many successful poll iterations have run
};

// Background NVML poller.
//
// Concurrency contract:
//  - The poll thread is the ONLY writer of every atomic slot; the inference
//    thread only reads. Single-writer atomics need no CAS loops and no locks,
//    so the hot llama_decode loop is never blocked by telemetry.
//  - Energy is integrated on the poll thread (power x dt) into a monotonic
//    nanojoule counter; callers measure a phase by diffing energy_nj().
//  - The thread runs DETACHED. Lifetime safety comes from shared ownership:
//    the thread holds a shared_ptr to its State (which in turn co-owns the
//    NvmlSession and ClockGovernor), so nothing it touches can be destroyed
//    while it runs. stop() flips a flag and waits on an `exited` latch so
//    normal shutdown is still deterministic.
//  - Thermal emergency (temp >= limit) is handled HERE, on the poll thread,
//    by calling ClockGovernor::emergency_throttle() — the inference loop does
//    not need to notice for the hardware to be protected.
class PowerTelemetry {
public:
    // session:  shared ownership of the NVML session to poll — kept alive by
    //           the background thread for as long as it runs.
    // governor: shared ownership of the clock governor this telemetry's
    //           thermal watchdog will call emergency_throttle()/
    //           clear_thermal_override() on. May be nullptr (e.g. no clock
    //           permission at all) — the watchdog logic simply skips itself
    //           in that case, but power/temp/clock/vram telemetry still runs.
    // poll_period: how often (wall-clock) the background thread queries
    //           NVML. Default 10 ms = 100 Hz; chosen as a balance between
    //           energy-integration accuracy and NVML call overhead — see the
    //           design document for the reasoning.
    PowerTelemetry(std::shared_ptr<NvmlSession> session,
                   std::shared_ptr<ClockGovernor> governor,   // may be nullptr
                   std::chrono::milliseconds poll_period = std::chrono::milliseconds(10));
    // Calls stop() — ensures the background thread is signaled to exit and
    // (bounded) waited-for before this object's State is dropped, even if
    // the caller forgot to call stop() explicitly.
    ~PowerTelemetry();

    // Deleted for the same reason as the other RAII types in this codebase:
    // there is exactly one logical "telemetry session" per PowerTelemetry
    // instance, and copying it would create two objects both thinking they
    // own the stop/start lifecycle of one background thread.
    PowerTelemetry(const PowerTelemetry&) = delete;
    PowerTelemetry& operator=(const PowerTelemetry&) = delete;

    // Spawns the detached background polling thread. Calling start() more
    // than once is a harmless no-op (guarded by the started_ flag) — only
    // the first call actually spawns a thread.
    void start();
    // signals the detached thread and waits (bounded) for exit
    void stop();

    // Assembles and returns a TelemetrySnapshot from the current atomic
    // slot values. Safe to call from any thread at any time; cheap (a
    // handful of relaxed atomic loads, no locking, no NVML call).
    TelemetrySnapshot snapshot() const;
    // Returns just the energy counter (nanojoules accumulated since
    // start()). Callers measure the energy consumed by a phase of work by
    // reading this value before and after the phase and subtracting.
    uint64_t energy_nj() const;

private:
    // Forward-declared here, fully defined in telemetry.cpp. This is the
    // Pimpl (pointer to implementation) idiom applied to just the mutable
    // shared state: it lets the background thread's lambda capture a
    // shared_ptr<State> without this header needing to expose every atomic
    // field to every translation unit that includes telemetry.hpp.
    struct State;
    std::shared_ptr<State> st_;         // the shared, atomically-updated telemetry state
    std::chrono::milliseconds poll_period_;  // configured sampling interval
    bool started_ = false;              // guards start()/stop() against double-invocation
};

}  // namespace avis
