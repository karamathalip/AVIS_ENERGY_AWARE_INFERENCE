#include "telemetry.hpp"

#include <cstdio>   // (transitively available; NVML error strings are not printed here)
#include <thread>   // std::thread for the detached poller, sleep_for for pacing

namespace avis {

// The full definition of PowerTelemetry::State, only visible inside this
// .cpp file (telemetry.hpp only forward-declares it). This is the block of
// data that is shared between PowerTelemetry (the "handle" object living on
// the inference thread's stack/heap) and the detached background thread —
// both hold a shared_ptr<State>, which is exactly what keeps this data alive
// as long as EITHER side still needs it.
struct PowerTelemetry::State {
    std::shared_ptr<NvmlSession>   session;   // keeps NVML alive for the thread
    std::shared_ptr<ClockGovernor> governor;  // thermal emergency target (optional)

    // stop: set to true by PowerTelemetry::stop() to ask the background
    //       thread to exit its polling loop.
    // exited: set to true BY the background thread right before it returns
    //       (and the lambda ends, implicitly destroying the thread's copy of
    //       the shared_ptr<State>). stop() polls this flag to know when the
    //       thread has actually finished, rather than just assuming it has
    //       after setting `stop`.
    std::atomic<bool> stop{false};
    std::atomic<bool> exited{false};

    // Single-writer (poll thread) / multi-reader slots.
    // Every one of these is written ONLY by the background polling thread
    // (see the thread body in start() below) and read only via
    // snapshot()/energy_nj() from other threads. Because there is exactly
    // one writer, plain relaxed atomic store/load is sufficient — there is
    // no read-modify-write race to protect against on these fields (energy_nj
    // and sample_count are the exception: they use fetch_add, but that's
    // also only ever called from this same single writer thread, so even
    // that "read-modify-write" is not actually racing with anything).
    std::atomic<unsigned> power_mw{0};       // last successfully read power draw, milliwatts
    std::atomic<unsigned> temp_c{0};         // last successfully read GPU temperature, Celsius
    std::atomic<unsigned> sm_clock_mhz{0};   // last successfully read SM clock, MHz
    std::atomic<unsigned> mem_clock_mhz{0};  // last successfully read memory clock, MHz
    std::atomic<unsigned> vram_used_mb{0};   // last successfully read VRAM usage, MB
    std::atomic<unsigned> vram_total_mb{0};  // last successfully read VRAM capacity, MB
    std::atomic<unsigned> gpu_util_pct{0};   // last successfully read SM utilization, percent
    std::atomic<uint64_t> energy_nj{0};      // running total of energy consumed, nanojoules
    std::atomic<uint64_t> sample_count{0};   // total number of completed poll iterations
};

PowerTelemetry::PowerTelemetry(std::shared_ptr<NvmlSession> session,
                               std::shared_ptr<ClockGovernor> governor,
                               std::chrono::milliseconds poll_period)
    // Allocate the shared State block up front (make_shared does one
    // allocation for both the control block and the object). poll_period_
    // is just stored for start() to read later.
    : st_(std::make_shared<State>()), poll_period_(poll_period) {
    // std::move avoids bumping and then immediately dropping a shared_ptr
    // refcount — session/governor are moved into the State's own shared_ptr
    // members rather than copied.
    st_->session  = std::move(session);
    st_->governor = std::move(governor);
}

PowerTelemetry::~PowerTelemetry() {
    // Ensures the background thread is asked to stop and (bounded) waited
    // for, even if the owner of this PowerTelemetry object forgot to call
    // stop() explicitly before letting it go out of scope.
    stop();
}

void PowerTelemetry::start() {
    if (started_) {
        // Idempotent: calling start() twice (e.g. by accident) does not
        // spawn a second polling thread.
        return;
    }
    started_ = true;

    // The lambda copies the shared_ptr: the detached thread co-owns State,
    // the NVML session and the governor for as long as it runs. This local
    // copy `st` (and `period`) is what the lambda below captures BY VALUE
    // (the `[st, period]` capture list) — meaning the thread gets its own
    // shared_ptr, independent of this PowerTelemetry object's own st_
    // member. That's precisely what makes std::thread(...).detach() safe:
    // even after this PowerTelemetry object (and its st_ member) is
    // destroyed, the detached thread's own copy of the shared_ptr keeps the
    // State (and, transitively, the NvmlSession and ClockGovernor) alive.
    std::shared_ptr<State> st = st_;
    std::chrono::milliseconds period = poll_period_;

    std::thread([st, period]() {
        using clock = std::chrono::steady_clock;
        // Cache the raw NVML device handle once outside the loop — cheap to
        // re-fetch, but no reason to do so every iteration.
        nvmlDevice_t dev = st->session->device();
        auto last = clock::now();  // timestamp of the previous iteration, for dt calculation

        // Main polling loop: runs until PowerTelemetry::stop() sets
        // st->stop to true. Checked with memory_order_relaxed because there
        // is no other memory that needs to be "in sync" with this flag —
        // we just need to eventually observe the true value, and the
        // bounded-wait polling loop in stop() (see below) tolerates the
        // small delay this can introduce.
        while (!st->stop.load(std::memory_order_relaxed)) {
            unsigned power_mw = 0, temp = 0, sm = 0, mem = 0;
            nvmlUtilization_t util{};   // { unsigned gpu; unsigned memory; } from NVML
            nvmlMemory_t memory{};      // { unsigned long long total, free, used; } from NVML

            // Failed reads keep the previous published value; a stale sample
            // is more useful to the policy than a zero spike. Each NVML call
            // below follows the same pattern: read into a local, and only
            // st->store(...) it into the shared atomic slot if the call
            // succeeded. If it failed, the atomic slot simply keeps
            // whatever value it held from the previous successful read.
            if (nvmlDeviceGetPowerUsage(dev, &power_mw) == NVML_SUCCESS) {
                st->power_mw.store(power_mw, std::memory_order_relaxed);
            }
            // temp_ok is remembered explicitly (rather than re-deriving it
            // later) because it gates the thermal-watchdog logic further
            // down: a failed temperature read must not be allowed to
            // spuriously trip OR clear the thermal emergency (see the
            // comment at the bottom of this loop).
            const bool temp_ok =
                nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS;
            if (temp_ok) {
                st->temp_c.store(temp, std::memory_order_relaxed);
            }
            if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &sm) == NVML_SUCCESS) {
                st->sm_clock_mhz.store(sm, std::memory_order_relaxed);
            }
            if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &mem) == NVML_SUCCESS) {
                st->mem_clock_mhz.store(mem, std::memory_order_relaxed);
            }
            if (nvmlDeviceGetUtilizationRates(dev, &util) == NVML_SUCCESS) {
                st->gpu_util_pct.store(util.gpu, std::memory_order_relaxed);
            }
            if (nvmlDeviceGetMemoryInfo(dev, &memory) == NVML_SUCCESS) {
                // NVML reports bytes; convert to whole megabytes for the
                // publicly-exposed TelemetrySnapshot fields.
                st->vram_used_mb.store(
                    static_cast<unsigned>(memory.used / (1024 * 1024)),
                    std::memory_order_relaxed);
                st->vram_total_mb.store(
                    static_cast<unsigned>(memory.total / (1024 * 1024)),
                    std::memory_order_relaxed);
            }

            // Left-rectangle energy integration:
            // mW * us = nJ, so a uint64 counter holds ~580 GPU-years headroom.
            // "Left-rectangle" means we treat the power reading just taken
            // (power_mw) as constant over the time interval SINCE the
            // previous iteration (dt_us) — a standard, simple numerical
            // integration scheme that's accurate as long as the poll period
            // is short relative to how fast power actually changes.
            auto now = clock::now();
            uint64_t dt_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - last).count());
            last = now;  // update for next iteration's dt calculation
            // fetch_add atomically adds this iteration's energy contribution
            // to the running total. Even though this is only ever called
            // from this one thread (so a plain += would technically also be
            // "safe" from a data-race standpoint since nothing else writes
            // this field), using the atomic's fetch_add keeps the type
            // consistent with how readers access it (via .load()) and
            // costs nothing extra on a single-writer field.
            st->energy_nj.fetch_add(static_cast<uint64_t>(power_mw) * dt_us,
                                    std::memory_order_relaxed);
            st->sample_count.fetch_add(1, std::memory_order_relaxed);

            // Thermal supervision runs here so the hardware is protected even
            // if the inference thread is wedged inside a long llama_decode.
            // Gated on temp_ok: a failed read (temp == 0) must neither trip
            // nor clear the override — without this guard, a single
            // transient NVML read failure could make `temp` read as its
            // default-initialized 0, which is below thermal_rearm_c() and
            // would incorrectly clear an active emergency override, or (less
            // dangerously but still wrong) simply fail to trip a genuine
            // over-temperature condition on that particular iteration.
            if (st->governor && temp_ok) {
                if (temp >= st->governor->thermal_limit_c()) {
                    // Over the trip threshold — engage (or re-confirm) the
                    // emergency throttle. emergency_throttle() itself is
                    // idempotent (see gpu_control.cpp), so calling it every
                    // iteration while still hot is harmless.
                    st->governor->emergency_throttle(temp);
                } else if (st->governor->thermal_active() &&
                           temp <= st->governor->thermal_rearm_c()) {
                    // Currently throttled AND has cooled down to/below the
                    // (lower, hysteresis-providing) rearm threshold — release
                    // the override so the policy can resume controlling
                    // clocks normally.
                    st->governor->clear_thermal_override(temp);
                }
                // Implicit else: temperature is between thermal_rearm_c()
                // and thermal_limit_c() (or was never above the limit) —
                // nothing to do, leave the current state as-is.
            }

            // Sleep until the next poll tick. This is the ONLY blocking
            // operation in the loop, and it happens entirely on this
            // detached thread — it never blocks the inference thread.
            std::this_thread::sleep_for(period);
        }
        // Loop exited because st->stop became true. Publish `exited = true`
        // with RELEASE ordering so that everything this thread wrote before
        // this point (all those relaxed stores above) is guaranteed to be
        // visible to another thread that subsequently observes exited==true
        // via an ACQUIRE load (see stop() below) — this is the one place in
        // this file where the ordering between threads actually matters, so
        // it uses acquire/release instead of purely relaxed ordering.
        st->exited.store(true, std::memory_order_release);
    }).detach();
    // .detach() means this std::thread object no longer owns/tracks the
    // underlying OS thread — it will keep running independently and clean
    // itself up when its function returns. We deliberately do NOT keep the
    // std::thread object around to .join() later (that's what stop()'s
    // polling wait on `exited` is for instead), because a joinable
    // std::thread whose destructor runs while still joinable would call
    // std::terminate — detaching sidesteps that entirely.
}

void PowerTelemetry::stop() {
    if (!started_) {
        // Never started (or already stopped) — nothing to do.
        return;
    }
    started_ = false;
    st_->stop.store(true, std::memory_order_relaxed);

    // Bounded wait for the detached thread so NVML shutdown and clock reset
    // happen in a known order on normal exit. If the thread is stuck inside
    // an NVML call it still cannot use freed memory — it owns its State.
    // The 2-second cap exists so a misbehaving/hung NVML call in the
    // background thread cannot make process shutdown hang forever; after
    // the deadline, we proceed with teardown regardless. Because the
    // background thread's shared_ptr<State> keeps the State object (and its
    // NvmlSession/ClockGovernor) alive independently, this is safe even if
    // the thread is technically still running past the deadline — it simply
    // cannot corrupt anything this process has already moved on to freeing.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!st_->exited.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        // Short sleep between checks — this is a polling wait, not a
        // condition variable, because the alternative (adding a mutex +
        // condvar just for this one shutdown handshake) would add
        // synchronization machinery to a class whose entire design point is
        // avoiding locks on the hot path; a 1ms poll loop bounded at 2
        // seconds is a pragmatic trade-off for a rare, non-perf-critical
        // shutdown path.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

TelemetrySnapshot PowerTelemetry::snapshot() const {
    // Assemble a consistent-enough point-in-time view by loading each atomic
    // slot independently. Because every field is written by the single
    // background thread and this function only reads, there's no risk of
    // torn writes — the only imprecision is that different fields might
    // reflect slightly different poll iterations if the writer thread
    // updates one field and this reader reads a different field in between
    // (a window of at most one poll_period_, ~10ms by default) — acceptable
    // for a scheduling policy that itself only re-evaluates every N tokens.
    TelemetrySnapshot s;
    s.power_w       = st_->power_mw.load(std::memory_order_relaxed) / 1000.0;  // mW -> W
    s.temp_c        = st_->temp_c.load(std::memory_order_relaxed);
    s.sm_clock_mhz  = st_->sm_clock_mhz.load(std::memory_order_relaxed);
    s.mem_clock_mhz = st_->mem_clock_mhz.load(std::memory_order_relaxed);
    s.vram_used_mb  = st_->vram_used_mb.load(std::memory_order_relaxed);
    s.vram_total_mb = st_->vram_total_mb.load(std::memory_order_relaxed);
    s.gpu_util_pct  = st_->gpu_util_pct.load(std::memory_order_relaxed);
    s.energy_nj     = st_->energy_nj.load(std::memory_order_relaxed);
    s.sample_count  = st_->sample_count.load(std::memory_order_relaxed);
    return s;
}

uint64_t PowerTelemetry::energy_nj() const {
    // A lighter-weight accessor than snapshot() for callers (like
    // InferencePipeline) that only need the energy counter to compute a
    // phase's energy consumption via before/after subtraction, without
    // paying for the other 8 atomic loads snapshot() does.
    return st_->energy_nj.load(std::memory_order_relaxed);
}

}  // namespace avis
