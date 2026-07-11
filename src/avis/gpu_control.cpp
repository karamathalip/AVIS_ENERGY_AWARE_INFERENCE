#include "gpu_control.hpp"

#include <algorithm>  // std::min for clamping requested clocks
#include <csignal>    // std::signal, std::raise for the Ctrl-C safety net
#include <cstdio>     // std::fprintf for all diagnostic/warning output
#include <stdexcept>  // std::runtime_error thrown by NvmlSession's constructor

namespace avis {

// ---------------------------------------------------------------- NvmlSession

NvmlSession::NvmlSession() {
    // nvmlInit() sets up NVML's internal state; it is safe to call multiple
    // times across a process (refcounted internally by the driver), but we
    // only ever construct one NvmlSession per process here.
    nvmlReturn_t rc = nvmlInit();
    if (rc != NVML_SUCCESS) {
        // nvmlErrorString converts the enum into a human-readable message;
        // concatenated into the exception so main.cpp's catch block can log
        // exactly what went wrong (e.g. "driver not loaded").
        throw std::runtime_error(std::string("nvmlInit failed: ") + nvmlErrorString(rc));
    }
    // Index 0 = "the first GPU visible to this process". Multi-GPU support
    // (selecting a specific index) is a documented future extension, not
    // implemented here — see the design doc's roadmap.
    rc = nvmlDeviceGetHandleByIndex(0, &device_);
    if (rc != NVML_SUCCESS) {
        // We already successfully called nvmlInit() above, so if getting the
        // device handle fails we must undo that init before throwing —
        // otherwise NVML's internal refcount would be left incremented with
        // no corresponding NvmlSession object alive to call nvmlShutdown().
        nvmlShutdown();
        throw std::runtime_error(std::string("nvmlDeviceGetHandleByIndex(0) failed: ") +
                                 nvmlErrorString(rc));
    }
}

NvmlSession::~NvmlSession() {
    // Mirror-image of the constructor: unconditionally shut NVML down. Safe
    // to call even if nothing else in the process uses NVML anymore.
    nvmlShutdown();
}

// -------------------------------------------------------------- ClockGovernor

ClockGovernor::ClockGovernor(std::shared_ptr<NvmlSession> session,
                             unsigned thermal_limit_c,
                             unsigned thermal_rearm_c)
    : session_(std::move(session)),        // take shared ownership of the NVML session
      thermal_limit_c_(thermal_limit_c),   // fixed for this governor's lifetime
      thermal_rearm_c_(thermal_rearm_c) {
    nvmlDevice_t dev = session_->device();

    // Query the hardware ceiling once up front so set_clock_range() can
    // clamp any policy request against it without a fresh NVML call every
    // time (device_max_mhz_ never changes while the process runs).
    unsigned max_mhz = 0;
    if (nvmlDeviceGetMaxClockInfo(dev, NVML_CLOCK_SM, &max_mhz) == NVML_SUCCESS) {
        device_max_mhz_ = max_mhz;
    }
    // If this call fails, device_max_mhz_ stays 0, which set_clock_range()
    // treats as "no clamp available" (see the `if (device_max_mhz_ > 0)`
    // guard there) rather than incorrectly clamping everything to zero.

    // Idle/base SM clock used as the thermal-emergency floor. Prefer the
    // default application clock; fall back to a conservative fraction of max.
    unsigned base = 0;
    if (nvmlDeviceGetDefaultApplicationsClock(dev, NVML_CLOCK_GRAPHICS, &base) == NVML_SUCCESS &&
        base > 0) {
        // This is the clock the driver would normally settle at without any
        // application-requested override — a safe, vendor-chosen idle point.
        base_mhz_ = base;
    } else if (device_max_mhz_ > 0) {
        // No default-clock info available, but we do know the max — half of
        // max is a reasonably conservative fallback floor.
        base_mhz_ = device_max_mhz_ / 2;
    } else {
        // Neither query succeeded (unusual, e.g. very old driver/GPU) — fall
        // back to a hardcoded, universally-safe low clock.
        base_mhz_ = 900;
    }

    // Permission probe: ResetGpuLockedClocks needs the same privilege as
    // SetGpuLockedClocks but changes nothing when no lock is held. This lets
    // us discover up front whether we have clock-control permission WITHOUT
    // actually touching the GPU's clocks (a "reset" when nothing is locked
    // is a safe no-op on the hardware side, but NVML still enforces the
    // permission check for it).
    nvmlReturn_t rc = nvmlDeviceResetGpuLockedClocks(dev);
    if (rc == NVML_SUCCESS) {
        enabled_.store(true, std::memory_order_relaxed);
    } else if (rc == NVML_ERROR_NO_PERMISSION) {
        // The expected, common case on a machine without root/CAP_SYS_ADMIN:
        // log one clear, actionable warning and leave enabled_ == false, so
        // every set_clock_range() call becomes a no-op from here on.
        std::fprintf(stderr,
                     "[avis][governor] WARNING: no permission to lock GPU clocks "
                     "(run with sudo or grant CAP_SYS_ADMIN). "
                     "Falling back to unoptimized inference.\n");
    } else {
        // Some other NVML failure (unsupported GPU, driver issue, etc) —
        // same graceful degradation, different message so it's distinguishable
        // in logs from a plain permission problem.
        std::fprintf(stderr, "[avis][governor] WARNING: clock control unavailable: %s. "
                             "Falling back to unoptimized inference.\n",
                     nvmlErrorString(rc));
    }
}

ClockGovernor::~ClockGovernor() {
    // Delegate to release() so the "drop the lock" logic exists in exactly
    // one place, whether triggered by scope exit, an exception, or an
    // explicit call from main.cpp during shutdown.
    release();
}

bool ClockGovernor::set_clock_range(unsigned min_mhz, unsigned max_mhz, const char* reason) {
    if (!enabled_.load(std::memory_order_relaxed)) {
        // No permission (or permission was lost earlier) — every call after
        // that point is a guaranteed no-op, checked here before we even
        // consider taking the mutex.
        return false;
    }

    if (device_max_mhz_ > 0) {
        // Clamp the requested window into [something sane, device_max_mhz_].
        // max_mhz is clamped first, then min_mhz is clamped to be no larger
        // than the (already-clamped) max_mhz — this guarantees min <= max
        // even if the caller passed a malformed window where min > max.
        max_mhz = std::min(max_mhz, device_max_mhz_);
        min_mhz = std::min(min_mhz, max_mhz);
    }

    // Every actual NVML "set" call, plus all the state this function reads
    // and writes (locked_, last_min/max_mhz_), happens under this lock. This
    // is the ONLY synchronization point between the inference thread (which
    // calls this function) and the telemetry thread (which calls
    // emergency_throttle/clear_thermal_override below) for clock state.
    std::lock_guard<std::mutex> lock(mutex_);
    // Checked under the lock: an emergency_throttle() that won the lock first
    // must not be overwritten by a queued policy decision. If we checked this
    // flag BEFORE acquiring the lock, there would be a window where
    // emergency_throttle() sets the flag and locks clocks to base AFTER we
    // read the flag as false but BEFORE we call nvmlDeviceSetGpuLockedClocks
    // — the policy's clock request would silently overwrite the emergency
    // throttle. Checking inside the lock closes that race entirely.
    if (thermal_override_.load(std::memory_order_relaxed)) {
        return false;
    }
    if (locked_.load(std::memory_order_relaxed) &&
        min_mhz == last_min_mhz_ && max_mhz == last_max_mhz_) {
        // The policy asked for exactly the window that's already applied —
        // skip the NVML call entirely. This matters most for the sweep mode
        // (FixedClockPolicy), whose window never changes across an entire
        // run, and it also skips redundant syscalls when the adaptive
        // policy's re-plan interval produces the same decision twice in a
        // row.
        return true;  // identical window already applied
    }

    nvmlReturn_t rc = nvmlDeviceSetGpuLockedClocks(session_->device(), min_mhz, max_mhz);
    if (rc == NVML_ERROR_NO_PERMISSION) {
        // Permission can theoretically be revoked mid-process (e.g. a
        // privileged helper that granted CAP_SYS_ADMIN temporarily). If we
        // see this now, disable the governor permanently rather than
        // retrying on every future call.
        enabled_.store(false, std::memory_order_relaxed);
        std::fprintf(stderr, "[avis][governor] WARNING: lost clock permission, disabling.\n");
        return false;
    }
    if (rc != NVML_SUCCESS) {
        // Any other failure (e.g. an invalid/unsupported clock combination) —
        // log it and report failure, but do NOT disable the governor; a
        // different window might succeed on the next call.
        std::fprintf(stderr, "[avis][governor] set_clock_range(%u,%u) failed: %s\n",
                     min_mhz, max_mhz, nvmlErrorString(rc));
        return false;
    }

    // Success — remember what we just applied so future identical requests
    // can be deduped (the dedup check above), and so release()/destructor
    // knows a lock is actually held and needs resetting.
    locked_.store(true, std::memory_order_relaxed);
    last_min_mhz_ = min_mhz;
    last_max_mhz_ = max_mhz;
    std::fprintf(stderr, "[avis][governor] SM clocks locked to [%u, %u] MHz (%s)\n",
                 min_mhz, max_mhz, reason ? reason : "policy");
    return true;
}

void ClockGovernor::emergency_throttle(unsigned temp_c) {
    if (!enabled_.load(std::memory_order_relaxed)) {
        // No clock-lock permission at all — there is nothing this function
        // can actuate, so it's a no-op. (The GPU's own hardware throttling
        // is the fallback safety net in this case, entirely outside AVIS.)
        return;
    }
    bool expected = false;
    // Atomically transition thermal_override_ from false to true. If it's
    // already true (another poll tick already tripped the emergency), this
    // compare_exchange_strong fails and we return early — this makes
    // repeated calls (the watchdog polls every ~10ms and may see the
    // over-temperature condition many times in a row) cheap: only the FIRST
    // one actually issues an NVML call.
    if (!thermal_override_.compare_exchange_strong(expected, true,
                                                   std::memory_order_relaxed)) {
        return;  // already throttled
    }

    // We won the CAS above, so we are responsible for actually applying the
    // throttle. Take the same mutex set_clock_range() uses, so this call and
    // any concurrent policy-driven set_clock_range() call are strictly
    // ordered relative to each other.
    std::lock_guard<std::mutex> lock(mutex_);
    // Lock to [0, base_mhz_]: a minimum of 0 lets the driver drop even
    // lower if it wants to (e.g. combined with its own thermal slowdown);
    // base_mhz_ is the ceiling, computed at construction (see above).
    nvmlReturn_t rc = nvmlDeviceSetGpuLockedClocks(session_->device(), 0, base_mhz_);
    locked_.store(true, std::memory_order_relaxed);
    // Invalidate the dedup cache so the first post-recovery policy window is
    // re-applied even if it equals the pre-emergency one. Without this reset,
    // if the policy's pre-emergency window happened to numerically equal
    // some later post-recovery decision, the dedup check in set_clock_range
    // would wrongly skip re-applying it (because last_min/max_mhz_ would
    // still reflect a pre-emergency value, not the emergency values we just
    // set).
    last_min_mhz_ = 0;
    last_max_mhz_ = 0;
    std::fprintf(stderr,
                 "[avis][thermal] EMERGENCY: GPU at %u C (limit %u C) — "
                 "SM clock dropped to base %u MHz (%s)\n",
                 temp_c, thermal_limit_c_, base_mhz_,
                 rc == NVML_SUCCESS ? "ok" : nvmlErrorString(rc));
}

void ClockGovernor::clear_thermal_override(unsigned temp_c) {
    bool expected = true;
    // Symmetric to emergency_throttle: only the call that successfully
    // transitions true->false actually logs the recovery message; if the
    // override was already cleared (or never set), this is a silent no-op.
    if (!thermal_override_.compare_exchange_strong(expected, false,
                                                   std::memory_order_relaxed)) {
        return;
    }
    // Note there's no NVML call here — clearing the override just stops
    // blocking set_clock_range() from making new requests. The GPU stays at
    // the emergency base clock until the next policy decision actually
    // raises it (which will happen naturally on the pipeline's next
    // control-point call).
    std::fprintf(stderr,
                 "[avis][thermal] recovered: GPU at %u C (<= %u C), "
                 "policy control re-armed\n",
                 temp_c, thermal_rearm_c_);
}

void ClockGovernor::release() {
    // exchange(false) atomically reads the current value of locked_ AND
    // sets it to false in one operation. If it was already false (no lock
    // currently held — either never locked, or already released), we skip
    // the NVML call entirely. This makes release() safe to call multiple
    // times (destructor + explicit main.cpp call) without issuing redundant
    // NVML resets.
    if (!enabled_.load(std::memory_order_relaxed) ||
        !locked_.exchange(false, std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    nvmlReturn_t rc = nvmlDeviceResetGpuLockedClocks(session_->device());
    // Clear the dedup cache too, so if this governor is ever locked again
    // later in the same process (not currently done, but defensive), the
    // next set_clock_range() call won't incorrectly think a stale window is
    // still applied.
    last_min_mhz_ = 0;
    last_max_mhz_ = 0;
    std::fprintf(stderr, "[avis][governor] SM clock lock released (%s)\n",
                 rc == NVML_SUCCESS ? "ok" : nvmlErrorString(rc));
}

// ------------------------------------------------------- signal-based cleanup

namespace {
// File-scope (anonymous namespace = internal linkage) pointer to the single
// governor instance a signal handler should reset. A plain std::atomic
// (rather than a mutex-protected variable) is used because this is read and
// written from a signal handler context, where taking a mutex is unsafe
// (the signal could interrupt code that already holds the mutex, causing
// deadlock). Atomic load/store/exchange on a pointer is async-signal-safe.
std::atomic<ClockGovernor*> g_signal_governor{nullptr};

// Installed as the handler for SIGINT and SIGTERM below. Runs when the user
// presses Ctrl-C or something sends SIGTERM (e.g. `kill`, a process
// supervisor stopping the service).
void signal_reset_handler(int sig) {
    // NVML is not async-signal-safe; this is a deliberate best-effort
    // trade-off so Ctrl-C does not leave the GPU stuck at a locked clock.
    // In the general case, calling arbitrary library code (like NVML's
    // release(), which takes a mutex and does I/O via fprintf) from a signal
    // handler is undefined behavior if that code isn't signal-safe. We
    // accept this risk deliberately: the alternative (doing nothing) leaves
    // the GPU's SM clock locked after the process dies, which persists until
    // something else resets it — a worse outcome for the machine than a
    // small chance of a signal-handler-related hang during shutdown.
    //
    // exchange(nullptr) atomically reads the current governor pointer and
    // clears the slot, so if signals arrive in rapid succession (or from
    // multiple threads), only the first one actually calls release().
    if (ClockGovernor* g = g_signal_governor.exchange(nullptr)) {
        g->release();
    }
    // Restore the default handler for this signal, then re-raise it so the
    // process actually terminates with the expected signal semantics (exit
    // code, core dump behavior, etc.) instead of silently swallowing SIGINT
    // and continuing to run.
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
}  // namespace

void ClockGovernor::install_signal_reset(ClockGovernor* governor) {
    // Publish the governor pointer for the handler to find, then register
    // the handler for both signals. Order matters: the pointer must be
    // stored before the handlers are installed, so there's no window where
    // a signal could arrive and find a null pointer (main.cpp always calls
    // this once, early, before generation starts, so in practice this
    // ordering is not actually racy — but it costs nothing to get it right).
    g_signal_governor.store(governor);
    std::signal(SIGINT, signal_reset_handler);
    std::signal(SIGTERM, signal_reset_handler);
}

}  // namespace avis
