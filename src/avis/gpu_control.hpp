#pragma once

// This header declares the two classes that own everything related to
// talking to NVML (NVIDIA Management Library): the process-wide NVML
// session, and the GPU clock "governor" that locks/unlocks/adjusts the SM
// (Streaming Multiprocessor) clock frequency. Both are RAII types: their
// destructors undo whatever their constructors set up, so a crash, an
// exception, or a normal return all leave the GPU in a clean state.

#include <atomic>  // std::atomic for lock-free cross-thread flags
#include <memory>  // std::shared_ptr for shared NVML session ownership
#include <mutex>   // std::mutex to serialize NVML "set clock" calls
#include <string>  // used indirectly via std::string in the .cpp (error messages)

#include <nvml.h>  // nvmlDevice_t, nvmlReturn_t, and all NVML C API declarations

namespace avis {

// RAII wrapper around nvmlInit()/nvmlShutdown().
//
// Held via shared_ptr by every component that touches NVML (governor,
// telemetry thread) so shutdown only happens after the last user is gone.
// This is what makes the *detached* telemetry thread safe: it co-owns the
// session, so nvmlShutdown() can never run underneath it.
class NvmlSession {
public:
    // Calls nvmlInit() and fetches the handle for GPU index 0. Throws
    // std::runtime_error if either step fails — e.g. no NVIDIA driver
    // installed, no supported GPU present. Callers (main.cpp) wrap
    // construction in a try/catch and degrade to "no energy awareness" mode
    // on failure, rather than crashing the whole program.
    NvmlSession();
    // Calls nvmlShutdown(). Runs automatically whenever the last shared_ptr
    // to this object is destroyed — see the class comment above for why
    // that ordering matters with a detached background thread in the mix.
    ~NvmlSession();

    // Copying would create two independent "owners" of one process-wide NVML
    // session, which makes no sense (nvmlInit/nvmlShutdown are refcounted by
    // NVML internally, but our class doesn't want two C++ objects racing to
    // decide when to shut it down). Deleted explicitly so any accidental
    // copy is a compile error rather than a runtime surprise.
    NvmlSession(const NvmlSession&) = delete;
    NvmlSession& operator=(const NvmlSession&) = delete;

    // Read-only accessor for the underlying NVML device handle, used by
    // every other class (ClockGovernor, PowerTelemetry) that needs to make
    // NVML calls against "the GPU".
    nvmlDevice_t device() const { return device_; }

private:
    // Value-initialized ({}) so it's zeroed before the constructor body
    // assigns it via nvmlDeviceGetHandleByIndex — avoids ever reading an
    // uninitialized handle on an early-throw path.
    nvmlDevice_t device_{};
};

// Owns the GPU SM clock lock for the lifetime of the object (RAII).
//
// - Destructor always resets locked clocks, so a normal exit or an exception
//   unwinding through main() releases the hardware.
// - Construction probes for permission with a non-destructive reset call:
//   on NVML_ERROR_NO_PERMISSION the governor logs a warning and degrades to
//   a permanent no-op — inference proceeds unoptimized instead of crashing.
// - Thread-safe: the pipeline thread applies policy decisions while the
//   telemetry thread may assert a thermal emergency. All NVML set calls are
//   serialized by mutex_, and the thermal override flag is checked inside
//   the lock so a policy raise can never slip past an emergency throttle.
class ClockGovernor {
public:
    // session: shared ownership of the NVML session this governor will issue
    //          clock-lock calls against.
    // thermal_limit_c: temperature (Celsius) at which emergency_throttle()
    //          engages and forces clocks down to base_mhz_. Default 85 °C is
    //          a conservative margin below typical GPU throttle points
    //          (usually ~90-95 °C on consumer/workstation cards).
    // thermal_rearm_c: temperature the GPU must cool back down to before
    //          clear_thermal_override() re-enables normal policy control.
    //          Set below thermal_limit_c to create hysteresis and prevent
    //          the override from flapping on/off right at the boundary.
    ClockGovernor(std::shared_ptr<NvmlSession> session,
                  unsigned thermal_limit_c   = 85,
                  unsigned thermal_rearm_c   = 75);
    // Calls release() — see below — guaranteeing the clock lock is dropped
    // no matter how this object's lifetime ends (normal scope exit, an
    // exception propagating past it, etc).
    ~ClockGovernor();

    // Same reasoning as NvmlSession: one governor is the single owner of
    // "the current clock lock state"; copying would let two objects issue
    // conflicting NVML calls and independently think they own the release.
    ClockGovernor(const ClockGovernor&) = delete;
    ClockGovernor& operator=(const ClockGovernor&) = delete;

    // Apply a policy decision: lock the SM clock to [min_mhz, max_mhz].
    // `reason` is a short human-readable string logged alongside the change
    // (e.g. "prefill:compute-bound") purely for observability — it has no
    // effect on behavior.
    //
    // Returns false (and does nothing to the hardware) if:
    //   - the governor is disabled (construction found no permission, or a
    //     previous call discovered permission was revoked mid-run), or
    //   - a thermal emergency override is currently active — the policy is
    //     not allowed to fight the thermal watchdog.
    // Returns true if the window was already the currently-applied one (a
    // no-op re-application, deduped to avoid a redundant NVML call) or was
    // successfully applied now. Values are silently clamped to the device's
    // supported SM clock range before being sent to NVML.
    bool set_clock_range(unsigned min_mhz, unsigned max_mhz, const char* reason);

    // Called by the telemetry thread's watchdog when temperature crosses
    // thermal_limit_c. Immediately (asynchronously, from that thread) drops
    // the SM clock to [0, base_mhz_] and sets the override flag, which
    // makes every subsequent set_clock_range() call from the inference
    // thread a no-op until clear_thermal_override() runs.
    void emergency_throttle(unsigned temp_c);
    // Called by the telemetry thread once temperature has fallen to or below
    // thermal_rearm_c, re-enabling normal policy-driven clock changes.
    void clear_thermal_override(unsigned temp_c);
    // Lock-free read of whether a thermal override is currently in effect —
    // safe to call from any thread without touching mutex_.
    bool thermal_active() const { return thermal_override_.load(std::memory_order_relaxed); }

    // Drops the SM clock lock entirely (nvmlDeviceResetGpuLockedClocks),
    // returning control to the driver's default DVFS behavior. Idempotent:
    // calling it when no lock is held is a harmless no-op. Called both by
    // the destructor and explicitly by main.cpp during orderly shutdown (so
    // the reset happens deterministically before the process exits, not
    // whenever the shared_ptr refcount happens to reach zero).
    void release();

    // enabled(): false if construction found no clock-lock permission, or a
    //   later set_clock_range() call discovered permission was revoked.
    //   Every other class treats this as "energy-awareness features for
    //   clocks are unavailable, but inference itself must still work".
    bool     enabled()       const { return enabled_.load(std::memory_order_relaxed); }
    // The device's maximum supported SM clock, queried once at construction
    // via nvmlDeviceGetMaxClockInfo. Used to clamp policy requests so we
    // never ask NVML for an out-of-range frequency.
    unsigned device_max_mhz() const { return device_max_mhz_; }
    // The "safe idle" SM clock used as the floor during a thermal emergency
    // — see the constructor in gpu_control.cpp for how this is derived.
    unsigned base_mhz()      const { return base_mhz_; }
    // Accessors so PowerTelemetry's watchdog logic (in telemetry.cpp) can
    // read the configured thresholds without duplicating the constants.
    unsigned thermal_limit_c() const { return thermal_limit_c_; }
    unsigned thermal_rearm_c() const { return thermal_rearm_c_; }

    // Registers process-wide SIGINT/SIGTERM handlers that call
    // governor->release() before re-raising the signal with the default
    // disposition. This is a static method (not a member function called on
    // an instance) because POSIX signal handlers are plain C function
    // pointers with no way to carry an object pointer — the actual instance
    // is stashed in a file-scope atomic<ClockGovernor*> in the .cpp instead.
    //
    // Best-effort clock reset on SIGINT/SIGTERM. NVML is not async-signal-
    // safe, but leaving SM clocks locked after Ctrl-C is worse in practice;
    // the handler resets clocks and re-raises the signal.
    static void install_signal_reset(ClockGovernor* governor);

private:
    std::shared_ptr<NvmlSession> session_;   // keeps NVML alive as long as this governor exists
    std::mutex mutex_;                       // serializes NVML set/reset calls
    std::atomic<bool> enabled_{false};       // true once permission is confirmed
    std::atomic<bool> locked_{false};        // true while an NVML clock lock is currently held
    std::atomic<bool> thermal_override_{false}; // true while the thermal watchdog has taken over
    // Last applied window (guarded by mutex_): identical re-applications are
    // deduped so a policy that returns a stable window costs no NVML calls.
    // Reset to 0/0 whenever the lock is released or an emergency fires, so
    // the next real set_clock_range() call is never incorrectly deduped
    // against a stale value.
    unsigned last_min_mhz_ = 0;
    unsigned last_max_mhz_ = 0;
    unsigned device_max_mhz_ = 0;  // queried once at construction; 0 if the query failed
    unsigned base_mhz_       = 0;  // thermal-emergency floor; derived at construction
    const unsigned thermal_limit_c_;  // trip threshold, fixed for this governor's lifetime
    const unsigned thermal_rearm_c_;  // recovery threshold, fixed for this governor's lifetime
};

}  // namespace avis
