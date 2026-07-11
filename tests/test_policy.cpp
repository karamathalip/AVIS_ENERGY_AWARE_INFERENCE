// Unit tests for the pure-logic modules (PolicyEngine, PhaseMetrics math).
// No GPU, NVML or llama.cpp required — build with -DAVIS_BUILD_TESTS=ON
// and run on any machine (including CI).
//
// This is a small, hand-rolled test harness (no GoogleTest/Catch2
// dependency): each test_* function below runs a scenario and calls
// expect()/expect_near() to record pass/fail, main() calls every test_* in
// sequence and reports a single pass/fail exit code at the end. This keeps
// the pure-logic modules (policy.cpp, metrics.hpp) testable without pulling
// in a testing framework or requiring any hardware.

#include <cmath>    // std::fabs for the tolerance comparison in expect_near
#include <cstdio>   // std::fprintf/std::puts for test output
#include <cstdlib>  // (available for future use; not currently called directly)
#include <string>   // implicitly needed via avis::PredictedClock's std::string member

#include "avis/metrics.hpp"  // PhaseMetrics — the metrics math under test
#include "avis/policy.hpp"   // RuleBasedPolicy, RuntimeFeatures, LatencyTarget — the policy under test

namespace {

// Global failure counter, incremented by expect()/expect_near() on any
// failed assertion. main() checks this at the end to decide the process
// exit code (0 = all passed, 1 = at least one failure) — this is how
// `ctest` (registered in CMakeLists.txt) determines pass/fail for this
// test binary.
int g_failures = 0;

// Boolean assertion helper: if `cond` is false, prints a FAIL line
// (including the human-readable description `what`) to stderr and
// increments g_failures. Execution continues to the next expect() call
// regardless — this harness reports ALL failures in a run rather than
// stopping at the first one, so a single test run surfaces every broken
// expectation at once.
void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "  FAIL: %s\n", what);
        ++g_failures;
    }
}

// Floating-point assertion helper: passes if |a - b| <= eps. Necessary
// because exact equality comparison on doubles (e.g. from division or
// accumulated arithmetic) is unreliable — eps is chosen per call site based
// on how much rounding error is plausible for that particular computation.
void expect_near(double a, double b, double eps, const char* what) {
    if (std::fabs(a - b) > eps) {
        std::fprintf(stderr, "  FAIL: %s (got %f, want %f)\n", what, a, b);
        ++g_failures;
    }
}

// Test-data builder: constructs a RuntimeFeatures describing a decode-phase
// snapshot with sensible defaults for everything the decode-phase policy
// logic doesn't care about in a given test, so each test_* function below
// only has to specify the one or two fields it's actually exercising.
//   ema_ms:   the simulated observed decode latency EMA (the feedback signal)
//   temp_c:   simulated GPU temperature (default 50 = comfortably below the
//             80°C derate threshold, so tests not about thermal behavior
//             aren't accidentally affected by it)
//   kv_used/kv_cap: simulated KV cache occupancy (defaults give a low
//             0.625% utilization, well under the 75% deep-KV bump threshold)
avis::RuntimeFeatures decode_features(double ema_ms, unsigned temp_c = 50,
                                      uint32_t kv_used = 100,
                                      uint32_t kv_cap = 16000) {
    avis::RuntimeFeatures f;
    f.phase           = avis::Phase::Decode;
    f.ema_ms_per_token = ema_ms;
    f.gpu_temp_c      = temp_c;
    f.kv_used_cells   = kv_used;
    f.kv_capacity     = kv_cap;
    return f;
}

// --------------------------------------------------------------------- tests

// Verifies the simplest case: a cool GPU during prefill gets the full
// compute-bound window with no derating applied.
void test_prefill_window() {
    std::puts("test_prefill_window");
    avis::RuleBasedPolicy policy;  // uses default Config: prefill window [1200, 1400]
    avis::RuntimeFeatures f;
    f.phase = avis::Phase::Prefill;
    f.gpu_temp_c = 50;  // well below derate_temp_c (80) — no thermal adjustment should fire

    // {} constructs a default LatencyTarget — irrelevant here since the
    // prefill branch of get_optimal_clock never reads the latency target at
    // all (see policy.cpp: the whole prefill branch returns early before any
    // `l.` field is touched).
    avis::PredictedClock d = policy.get_optimal_clock(f, {});
    expect(d.min_mhz == 1200 && d.max_mhz == 1400, "prefill uses high compute window");
}

// Verifies the proactive thermal derate: when the GPU is already hot during
// prefill (but not hot enough to trigger the governor's hard emergency
// override), the policy should shave derate_mhz (200) off the top of the
// prefill window rather than waiting for the emergency path to engage.
void test_prefill_thermal_derate() {
    std::puts("test_prefill_thermal_derate");
    avis::RuleBasedPolicy policy;
    avis::RuntimeFeatures f;
    f.phase = avis::Phase::Prefill;
    f.gpu_temp_c = 82;  // >= derate_temp_c (80)

    avis::PredictedClock d = policy.get_optimal_clock(f, {});
    // 1400 (default prefill_max_mhz) - 200 (default derate_mhz) = 1200.
    expect(d.max_mhz == 1200, "hot prefill derates max by 200 MHz");
    // Regression guard: min_mhz must be re-clamped down to at most max_mhz
    // after the derate, never left at its original (possibly now-larger)
    // value — this is exactly the `out.min_mhz = std::min(out.min_mhz,
    // out.max_mhz);` line in policy.cpp being exercised.
    expect(d.min_mhz <= d.max_mhz, "window stays well-formed");
}

// Verifies the decode phase's starting point before any feedback has
// accumulated: with no prior latency observation (ema_ms_per_token == 0.0),
// the policy should return exactly the configured memory-bound baseline
// window, with zero bias applied.
void test_decode_baseline() {
    std::puts("test_decode_baseline");
    avis::RuleBasedPolicy policy;
    avis::LatencyTarget target{2000.0, 50.0};  // ttft_ms=2000 (unused here), ms_per_token=50

    avis::PredictedClock d = policy.get_optimal_clock(decode_features(0.0), target);
    expect(d.min_mhz == 800 && d.max_mhz == 1100,
           "cold decode starts at the memory-bound baseline");
}

// Verifies the feedback loop's upward direction and its saturation ceiling:
// if the observed latency (80 ms/token) persistently and repeatedly exceeds
// the 50 ms/token target, the internal bias should grow by step_mhz (100)
// every single call — but never push max_mhz past decode_ceiling_mhz (1600),
// even after many more calls than would be needed to reach it in an
// unbounded integrator (10 calls * 100 MHz/call = 1000 MHz of bias
// requested, but decode_max_mhz(1100) + bias must cap at 1600, i.e. bias
// itself caps at 500).
void test_decode_feedback_steps_up_and_caps() {
    std::puts("test_decode_feedback_steps_up_and_caps");
    avis::RuleBasedPolicy policy;
    avis::LatencyTarget target{2000.0, 50.0};

    // Persistently missing the 50 ms/token target: bias must grow by one
    // step per query and saturate at the decode ceiling (1600 MHz).
    avis::PredictedClock d{};
    for (int i = 0; i < 10; ++i) {
        // Same RuleBasedPolicy instance is reused across all 10 calls
        // deliberately — decode_bias_mhz_ is per-instance persistent state,
        // and this loop is exactly what exercises its accumulation behavior
        // over repeated calls (simulating repeated re-planning calls during
        // one long decode phase).
        d = policy.get_optimal_clock(decode_features(80.0), target);
    }
    expect(d.max_mhz == 1600, "latency pressure saturates at the decode ceiling");
    expect(d.min_mhz <= d.max_mhz, "window stays well-formed at the ceiling");
}

// Verifies the feedback loop's downward direction, its hysteresis dead
// zone, and its floor: after building up some bias from missed latency
// targets, a subsequent run of comfortably-under-budget observations should
// release that bias one step_mhz at a time, and never push the bias below
// zero (i.e. never below the configured baseline window).
void test_decode_feedback_steps_back_down() {
    std::puts("test_decode_feedback_steps_back_down");
    avis::RuleBasedPolicy policy;
    avis::LatencyTarget target{2000.0, 50.0};

    // Two calls at 80 ms/token (missing the 50 ms target) build up +200 MHz
    // of bias (+100 per call) before we start testing the release path.
    policy.get_optimal_clock(decode_features(80.0), target);   // bias +100
    policy.get_optimal_clock(decode_features(80.0), target);   // bias +200
    // 30 ms/token is under 80% of the 50 ms budget -> give watts back.
    // headroom_ratio defaults to 0.80, so the threshold is 50*0.8 = 40
    // ms/token; 30 ms/token is comfortably below that, so this call
    // releases exactly one step_mhz (100) of the accumulated +200 bias,
    // leaving +100 applied: decode_max_mhz(1100) + 100 remaining bias = 1200.
    // The `1100 + 100` expression below spells out that arithmetic directly
    // rather than hardcoding the literal 1200, so the relationship to the
    // baseline stays visible at the call site.
    avis::PredictedClock d = policy.get_optimal_clock(decode_features(30.0), target);
    expect(d.max_mhz == 1100 + 100, "headroom releases one step of bias");
    // One more call at the same comfortable 30 ms/token releases the final
    // +100 step, bringing the bias back to exactly zero.
    d = policy.get_optimal_clock(decode_features(30.0), target);
    expect(d.max_mhz == 1100, "bias decays back to baseline");
    // A third call, with bias already at zero, must NOT underflow (bias is
    // an unsigned int in the implementation) — the `decode_bias_mhz_ >=
    // cfg_.step_mhz` guard in policy.cpp is what's being verified here.
    d = policy.get_optimal_clock(decode_features(30.0), target);
    expect(d.max_mhz == 1100, "bias never goes below baseline");
}

// Verifies the KV-cache-depth adjustment: when the KV cache is more than
// 75% full (13000/16000 = 81.25% here), the policy should add exactly one
// step_mhz (100) on top of the baseline decode window, independent of the
// latency feedback (ema_ms=0.0, so no feedback bias is in play — this
// isolates the KV-utilization rule from the feedback-loop rule).
void test_decode_deep_kv_bump() {
    std::puts("test_decode_deep_kv_bump");
    avis::RuleBasedPolicy policy;
    avis::LatencyTarget target{2000.0, 50.0};

    avis::PredictedClock d =
        policy.get_optimal_clock(decode_features(0.0, 50, 13000, 16000), target);
    // decode_max_mhz(1100) + step_mhz(100) = 1200, from the deep-KV rule
    // alone (no feedback bias, since ema_ms_per_token is 0.0 here).
    expect(d.max_mhz == 1200, "kv utilization > 0.75 bumps max by one step");
}

// Verifies the defensive divide-by-zero guard on RuntimeFeatures::
// kv_utilization(): if kv_capacity is (erroneously, or in some future
// misconfiguration) zero, the method must return 0.0 rather than performing
// an integer/floating-point division by zero.
void test_kv_utilization_zero_capacity() {
    std::puts("test_kv_utilization_zero_capacity");
    avis::RuntimeFeatures f;
    f.kv_used_cells = 10;
    f.kv_capacity   = 0;
    // 1e-12 tolerance: this should be an EXACT 0.0 from the ternary guard in
    // policy.hpp, but expect_near is used uniformly across all floating-
    // point checks in this file for consistency.
    expect_near(f.kv_utilization(), 0.0, 1e-12, "zero capacity does not divide by zero");
}

// Verifies every derived-metric formula on PhaseMetrics (metrics.hpp) with
// a hand-computed example, plus the zero-input guards on an otherwise
// default-constructed (all-zero) instance.
void test_phase_metrics_math() {
    std::puts("test_phase_metrics_math");
    avis::PhaseMetrics m;
    m.tokens     = 100;
    m.latency_ms = 2000.0;               // 2 seconds
    m.energy_nj  = 5'000'000'000ULL;     // 5,000,000,000 nJ = 5 J (single-quote digit separators for readability)

    // 5,000,000,000 nJ * 1e-9 = 5.0 J.
    expect_near(m.energy_j(), 5.0, 1e-9, "nJ -> J conversion");
    // 100 tokens / (2000 ms / 1000) = 100 / 2 s = 50 tokens/s.
    expect_near(m.tokens_per_s(), 50.0, 1e-9, "tokens per second");
    // 5 J / 100 tokens = 0.05 J/token.
    expect_near(m.joules_per_token(), 0.05, 1e-9, "joules per token");
    // EDP = energy_j * latency_s = 5 J * 2 s = 10 J*s.
    expect_near(m.edp(), 10.0, 1e-9, "EDP = J * s");

    // A default-constructed PhaseMetrics has tokens=0 and latency_ms=0.0 —
    // both formulas must return 0.0 rather than performing (or trapping on)
    // a division by zero.
    avis::PhaseMetrics empty;
    expect_near(empty.tokens_per_s(), 0.0, 1e-12, "zero latency is safe");
    expect_near(empty.joules_per_token(), 0.0, 1e-12, "zero tokens is safe");
}

}  // namespace

int main() {
    // Run every test in sequence. Each test_* function is independent (a
    // fresh RuleBasedPolicy/RuntimeFeatures per test, except where a test is
    // specifically about state accumulated across several calls to the SAME
    // policy instance, e.g. test_decode_feedback_steps_up_and_caps) — order
    // between different test_* functions does not matter.
    test_prefill_window();
    test_prefill_thermal_derate();
    test_decode_baseline();
    test_decode_feedback_steps_up_and_caps();
    test_decode_feedback_steps_back_down();
    test_decode_deep_kv_bump();
    test_kv_utilization_zero_capacity();
    test_phase_metrics_math();

    if (g_failures) {
        std::fprintf(stderr, "%d test expectation(s) FAILED\n", g_failures);
        return 1;  // non-zero exit code — `ctest` reports this test as failed
    }
    std::puts("All tests PASSED");
    return 0;
}
