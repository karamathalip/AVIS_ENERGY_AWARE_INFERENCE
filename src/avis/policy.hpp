#pragma once

// This header defines the ML/rule-based "policy" abstraction: the piece of
// AVIS that decides WHAT SM clock window to request, given a snapshot of
// runtime features and a latency target. It is deliberately the ONLY part of
// the codebase concerned with that decision — everything else (telemetry,
// governor, pipeline) is plumbing that feeds this interface or acts on its
// output. This separation is what lets a future learned model replace
// RuleBasedPolicy without touching any other file.

#include <cstdint>  // uint64_t / uint32_t for feature fields
#include <string>   // std::string for the human-readable "reason" field

namespace avis {

// Which half of one generation we're currently in. Prefill = processing the
// input prompt (one big batched forward pass); Decode = generating output
// tokens one at a time. These two phases have opposite hardware bottlenecks
// (compute-bound vs memory-bandwidth-bound), which is the whole reason a
// phase-aware policy exists at all — see the project's design doc, section 5.
enum class Phase { Prefill, Decode };

// Human-readable name for a Phase, used only in log messages and CSV rows —
// never in any control-flow decision (comparisons always use the enum
// directly, never phase_name's output).
inline const char* phase_name(Phase p) {
    return p == Phase::Prefill ? "prefill" : "decode";
}

// Live features sampled by the pipeline right before each policy query.
// Assembled on the inference thread from (a) its own bookkeeping and
// (b) relaxed atomic reads of the telemetry slots — never blocks.
struct RuntimeFeatures {
    Phase    phase = Phase::Prefill;  // which phase this feature snapshot describes

    // Model / memory footprint — these describe "how big is the thing we're
    // running", which correlates with how much VRAM bandwidth each decode
    // step will consume (bigger model = more bytes streamed per token = the
    // memory-bound "knee" frequency shifts).
    uint64_t model_bytes    = 0;   // llama_model_size()
    unsigned vram_used_mb   = 0;   // from telemetry: current VRAM occupied
    unsigned vram_total_mb  = 0;   // from telemetry: total VRAM capacity

    // Workload shape — describes "how much work is there to do right now".
    uint32_t prompt_tokens  = 0;   // number of tokens in the input prompt (prefill work size)
    uint32_t kv_used_cells  = 0;   // n_past: positions occupied in the KV cache
    uint32_t kv_capacity    = 0;   // n_ctx
    // Fraction of the KV cache currently in use, in [0, 1]. Guarded against
    // division by zero (returns 0.0 if kv_capacity is 0, which should never
    // happen in practice but is defensive against a misconfigured caller —
    // see test_kv_utilization_zero_capacity in tests/test_policy.cpp).
    double   kv_utilization() const {
        return kv_capacity ? static_cast<double>(kv_used_cells) / kv_capacity : 0.0;
    }

    // Live GPU state — a fresh snapshot of hardware telemetry at the moment
    // this feature struct was assembled (see InferencePipeline::extract_features).
    unsigned gpu_temp_c     = 0;    // current GPU core temperature, Celsius
    double   power_w        = 0.0; // current board power draw, watts
    unsigned sm_clock_mhz   = 0;   // current (measured, not requested) SM clock, MHz

    // Feedback signal: exponential moving average of observed decode latency
    // (0 during prefill / before the first token). This is the runtime
    // "ground truth" the decode-phase policy uses to close the loop: it
    // doesn't need to know the exact memory-bandwidth ceiling in advance, it
    // just needs to know whether it's currently meeting the SLO or not.
    double   ema_ms_per_token = 0.0;
};

// The user/operator-configured service-level objective the policy must
// respect. The policy is free to choose ANY clock window that satisfies
// this, but should prefer the most energy-efficient one that still does.
struct LatencyTarget {
    double ttft_ms      = 2000.0;  // time-to-first-token budget (prefill)
    double ms_per_token = 50.0;    // inter-token budget (decode)
};

// The policy's output: an SM clock window handed to the ClockGovernor.
struct PredictedClock {
    unsigned    min_mhz = 0;   // lower bound of the requested NVML clock lock
    unsigned    max_mhz = 0;   // upper bound of the requested NVML clock lock
    // Free-form explanation of why this window was chosen (e.g.
    // "decode:memory-bound+latency-boost+thermal-derate"), purely for
    // logging/debugging — has zero effect on behavior. Built up
    // incrementally as a "+"-joined list of the rules that fired.
    std::string reason;
};

// Extension point for the learned policy. A trained model (regressor over
// RuntimeFeatures -> optimal frequency) drops in as another implementation;
// the pipeline only ever talks to this interface.
class PolicyEngine {
public:
    // Virtual destructor is mandatory here: InferencePipeline holds
    // policies via std::shared_ptr<PolicyEngine>, so deleting through the
    // base-class pointer must correctly run the derived class's destructor.
    virtual ~PolicyEngine() = default;

    // Pure virtual — every concrete policy must implement this. Contract:
    // must be a fast (no blocking, no I/O, no heap allocation beyond the
    // returned PredictedClock's std::string), pure-ish function of its
    // arguments (RuleBasedPolicy is allowed one exception: it keeps a small
    // persistent bias as internal state across calls — that's the "feedback
    // loop" and is documented on the class itself).
    virtual PredictedClock get_optimal_clock(const RuntimeFeatures& f,
                                             const LatencyTarget&   l) = 0;
};

// Mock rule-based predictor encoding the measured phase behavior:
//  - Prefill is compute-bound: run high (~1200-1400 MHz class, scaled to the
//    device) so shorter runtime amortizes static power.
//  - Decode is memory-bandwidth-bound: start low and only step the clock up
//    when the observed ms/token EMA violates the latency target; step back
//    down when comfortably under budget. Frequency above the bandwidth
//    ceiling burns watts without buying latency.
class RuleBasedPolicy : public PolicyEngine {
public:
    // All the tunable constants this policy uses, grouped into one struct so
    // they can be overridden at construction time (e.g. for a different GPU
    // whose supported clock range differs) without editing the class body.
    struct Config {
        // Absolute windows; clamp_to_device_max in the pipeline still applies.
        unsigned prefill_min_mhz = 1200;   // prefill window lower bound, MHz
        unsigned prefill_max_mhz = 1400;   // prefill window upper bound, MHz
        unsigned decode_min_mhz  = 800;    // decode baseline lower bound, MHz
        unsigned decode_max_mhz  = 1100;   // decode baseline upper bound, MHz
        unsigned decode_ceiling_mhz = 1600;  // never chase latency past this
        unsigned step_mhz        = 100;      // feedback step size
        double   headroom_ratio  = 0.80;     // step down below 80% of budget
        unsigned derate_temp_c   = 80;       // pre-emergency soft derate
        unsigned derate_mhz      = 200;      // how much to shave off when derating
    };

    // Default-constructs with the Config defaults above — this is the
    // "out-of-the-box" policy used unless the caller supplies a custom
    // tuning.
    RuleBasedPolicy() = default;
    // `explicit` prevents an unintended implicit conversion from a bare
    // Config value to a RuleBasedPolicy anywhere a RuleBasedPolicy is
    // expected (e.g. accidentally passing a Config where a
    // shared_ptr<PolicyEngine> was expected via some future overload) —
    // requires the caller to spell out RuleBasedPolicy(cfg) explicitly.
    explicit RuleBasedPolicy(Config cfg) : cfg_(cfg) {}

    // See policy.cpp for the full decision logic; declared here, defined
    // out-of-line because it's non-trivial (the .hpp/.cpp split keeps this
    // header lightweight for anything that only needs the type, not the
    // logic).
    PredictedClock get_optimal_clock(const RuntimeFeatures& f,
                                     const LatencyTarget&   l) override;

private:
    Config   cfg_;                  // this instance's tuning constants
    unsigned decode_bias_mhz_ = 0;  // persistent feedback offset across queries
    // ^ This is the ONLY piece of mutable state carried between calls to
    // get_optimal_clock() for this policy. It implements the bounded
    // integrator described in the design doc's optimization-objective
    // section: it grows when the observed latency misses the SLO, shrinks
    // when there's comfortable headroom, and is clamped so it can never push
    // the requested clock above decode_ceiling_mhz.
};

// Constant-window policy for dataset sweeps (--lock min:max): every control
// point returns the same window, so metrics record the true applied clocks
// per phase. The governor dedupes identical windows, so re-application costs
// nothing after the first call.
class FixedClockPolicy final : public PolicyEngine {
public:
    // Simply remembers the two bounds passed in; no other setup needed.
    FixedClockPolicy(unsigned min_mhz, unsigned max_mhz)
        : min_mhz_(min_mhz), max_mhz_(max_mhz) {}

    // Ignores both arguments entirely (hence the unnamed parameters) — this
    // policy's whole point is to be workload- and feature-agnostic, always
    // returning the exact window the operator asked for via --lock, so that
    // scripts/sweep.sh can attribute measured energy/latency to a known,
    // controlled clock setting rather than whatever an adaptive policy might
    // have chosen.
    PredictedClock get_optimal_clock(const RuntimeFeatures&,
                                     const LatencyTarget&) override {
        return {min_mhz_, max_mhz_, "static-sweep"};
    }

private:
    unsigned min_mhz_;  // fixed lower bound for every query, for this policy's lifetime
    unsigned max_mhz_;  // fixed upper bound for every query, for this policy's lifetime
};

}  // namespace avis
