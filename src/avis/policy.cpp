#include "policy.hpp"

#include <algorithm>  // std::min for window clamping

namespace avis {

// The core decision function of the mock policy. Called once before prefill,
// once before the decode loop starts, and then again every
// policy_interval_tokens (see pipeline.cpp) throughout decode. `f` is a
// fresh snapshot of runtime features (see RuntimeFeatures in policy.hpp);
// `l` is the caller's fixed latency SLO for the whole run.
PredictedClock RuleBasedPolicy::get_optimal_clock(const RuntimeFeatures& f,
                                                  const LatencyTarget&   l) {
    PredictedClock out;  // min_mhz/max_mhz default to 0, reason defaults to empty string

    if (f.phase == Phase::Prefill) {
        // Compute-bound: race-to-idle. Finish fast, amortize static power.
        // Prefill is a single large batched matrix-multiply pass over the
        // whole prompt — there's no feedback loop needed here (unlike
        // decode) because prefill happens exactly once per generation and
        // we don't get a chance to observe its latency and correct
        // mid-flight; we simply always request the high compute window.
        out.min_mhz = cfg_.prefill_min_mhz;
        out.max_mhz = cfg_.prefill_max_mhz;
        out.reason  = "prefill:compute-bound";

        // Very long prompts stress the die for longer; soft-derate when the
        // GPU is already near the thermal limit so the emergency path is a
        // last resort, not the steady state. This is a PROACTIVE derate,
        // distinct from ClockGovernor's REACTIVE emergency_throttle(): this
        // one triggers earlier (at derate_temp_c, default 80°C, well below
        // the governor's thermal_limit_c of 85°C) so we gently back off
        // before the hard emergency override ever needs to engage.
        if (f.gpu_temp_c >= cfg_.derate_temp_c) {
            // Subtract derate_mhz from the max, but never let it drop below
            // prefill_min_mhz (the ternary guards against unsigned
            // underflow AND against producing a window that's unreasonably
            // low for compute-bound work).
            out.max_mhz = out.max_mhz > cfg_.derate_mhz ? out.max_mhz - cfg_.derate_mhz
                                                        : cfg_.prefill_min_mhz;
            // After lowering max_mhz, re-clamp min_mhz so the window stays
            // well-formed (min <= max) even if the derate pushed max below
            // the original min.
            out.min_mhz = std::min(out.min_mhz, out.max_mhz);
            out.reason += "+thermal-derate";  // append to the existing reason string
        }
        return out;  // early return: decode-phase logic below does not apply to prefill
    }

    // ------------------------------------------------------------- Decode
    // Memory-bound baseline, corrected by a latency feedback loop.
    // Unlike prefill, decode runs for potentially thousands of iterations,
    // and this function is called repeatedly (every policy_interval_tokens)
    // throughout — so it CAN observe how well the previous window performed
    // (via f.ema_ms_per_token) and adjust decode_bias_mhz_ accordingly. This
    // is a simple bounded integral controller: it only ever nudges the bias
    // by one `step_mhz` per call, in the direction the error term demands.
    if (f.ema_ms_per_token > 0.0) {
        // ema_ms_per_token is 0.0 only before the first decode token has
        // been generated (see pipeline.cpp) — skip the feedback adjustment
        // entirely until we have at least one real latency sample.
        if (f.ema_ms_per_token > l.ms_per_token) {
            // Missing the SLO: buy frequency one step at a time. Increase
            // the bias by step_mhz, but cap the total bias so that
            // decode_max_mhz + decode_bias_mhz_ can never exceed
            // decode_ceiling_mhz — this is what prevents the feedback loop
            // from ever chasing the clock all the way up to the device max
            // in response to, say, a single slow token caused by a page
            // fault or OS scheduling hiccup rather than a genuine
            // bandwidth-bound bottleneck.
            decode_bias_mhz_ = std::min(
                decode_bias_mhz_ + cfg_.step_mhz,
                cfg_.decode_ceiling_mhz - cfg_.decode_max_mhz);
        } else if (f.ema_ms_per_token < l.ms_per_token * cfg_.headroom_ratio &&
                   decode_bias_mhz_ >= cfg_.step_mhz) {
            // Comfortably under budget: give the watts back. Only step down
            // if there's at least one full step_mhz of bias currently
            // applied (the `>= cfg_.step_mhz` guard prevents unsigned
            // underflow of decode_bias_mhz_ below zero) AND we're
            // comfortably under budget (below headroom_ratio, default 80%,
            // of the target) rather than merely at or just under it — this
            // hysteresis prevents the bias from oscillating up and down
            // right at the SLO boundary.
            decode_bias_mhz_ -= cfg_.step_mhz;
        }
        // Implicit else: latency is between headroom_ratio*target and
        // target — "close enough", leave decode_bias_mhz_ unchanged this
        // call. This dead zone is what makes the controller stable rather
        // than constantly hunting.
    }

    // Apply the current bias (built up over possibly many previous calls)
    // to the configured baseline window.
    out.min_mhz = cfg_.decode_min_mhz + decode_bias_mhz_;
    out.max_mhz = cfg_.decode_max_mhz + decode_bias_mhz_;
    out.reason  = decode_bias_mhz_ ? "decode:memory-bound+latency-boost"
                                   : "decode:memory-bound";

    // Deep KV caches make attention reads dominate even harder; a mild bump
    // keeps the SMs from starving behind the longer memory streams. This is
    // a separate, one-shot adjustment (not accumulated like decode_bias_mhz_)
    // — it's re-evaluated fresh from f.kv_utilization() every call, so it
    // automatically tracks the KV cache's current depth rather than
    // persisting incorrectly once the cache shrinks again (which doesn't
    // happen in this single-sequence pipeline, but the design is correct
    // either way).
    if (f.kv_utilization() > 0.75) {
        out.max_mhz += cfg_.step_mhz;
        out.reason += "+deep-kv";
    }

    // Same proactive thermal derate as the prefill branch above, applied
    // here to the decode window instead.
    if (f.gpu_temp_c >= cfg_.derate_temp_c) {
        out.max_mhz = out.max_mhz > cfg_.derate_mhz ? out.max_mhz - cfg_.derate_mhz
                                                    : cfg_.decode_min_mhz;
        out.reason += "+thermal-derate";
    }

    // Final safety clamps, applied after all the additive adjustments above
    // (feedback bias + KV bump can together push max_mhz above the
    // configured ceiling; the thermal derate could in principle also produce
    // a temporarily malformed window) — these two lines guarantee the
    // returned window always satisfies 0 <= min_mhz <= max_mhz <=
    // decode_ceiling_mhz, regardless of which combination of rules fired
    // above.
    out.max_mhz = std::min(out.max_mhz, cfg_.decode_ceiling_mhz);
    out.min_mhz = std::min(out.min_mhz, out.max_mhz);
    return out;
}

}  // namespace avis
