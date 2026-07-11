#pragma once

// This header declares InferencePipeline, the class that actually drives
// llama.cpp (tokenized-prompt-in, generated-text-out) while weaving in every
// other AVIS component: it asks the PolicyEngine what clock to use, tells
// the ClockGovernor to apply it, reads live state from PowerTelemetry, and
// records the results via MetricsLogger. This is the "conductor" of the
// whole system — see gpu_control.hpp/telemetry.hpp/policy.hpp/metrics.hpp for
// the individual instruments it conducts.

#include <memory>  // std::shared_ptr for the (possibly-null) collaborator dependencies
#include <string>  // std::string for the generated text buffer and run label
#include <vector>  // std::vector<llama_token> for the tokenized prompt

#include "llama.h"  // llama_model, llama_context, llama_token, batch/sampler APIs

#include "gpu_control.hpp"  // ClockGovernor
#include "metrics.hpp"      // PhaseMetrics, MetricsLogger
#include "policy.hpp"       // PolicyEngine, RuntimeFeatures, LatencyTarget, PredictedClock
#include "telemetry.hpp"    // PowerTelemetry, TelemetrySnapshot

namespace avis {

// The three llama.cpp sampling knobs the user is prompted for in main.cpp.
// Kept as a small POD struct (rather than three loose parameters) so it can
// be threaded through PipelineConfig and constructed once per run.
struct SamplingParams {
    float temperature = 0.7f;  // sampling temperature: higher = more random output
    float top_p       = 0.9f;  // nucleus sampling cumulative probability cutoff
    int   top_k       = 40;    // only sample from the top-K most likely tokens
};

// Everything InferencePipeline needs to know to run ONE generation. Built
// once in main.cpp from CLI args + interactive input, then reused (with
// run_label/stream_output overwritten) for both the warmup and the measured
// run.
struct PipelineConfig {
    int            n_predict = 4096;  // hard cap on tokens generated during decode
    // Decode-phase policy cadence: re-extract features and re-query the
    // policy every N generated tokens. The NVML set call costs ~0.1-0.5 ms,
    // so at N=16 the control overhead stays well under 1% of token time.
    int            policy_interval_tokens = 16;
    LatencyTarget  target;              // the SLO this run's policy decisions must respect
    SamplingParams sampling;            // temperature/top_p/top_k for the sampler chain
    std::string    run_label = "avis";  // written into every CSV row this run produces
    bool           stream_output = true;  // print generated tokens to stdout as they're produced?
};

// Everything the caller (main.cpp) gets back after run() completes: the
// measured metrics for each phase (already logged to CSV by the time this is
// returned) plus the full generated text, in case the caller wants to do
// something with it beyond streaming it to stdout during generation.
struct RunResult {
    PhaseMetrics prefill;  // measurements for the prompt-processing phase
    PhaseMetrics decode;   // measurements for the token-generation phase
    std::string  text;     // the complete generated output text
};

// Orchestrates one generation:
//
//   [extract features] -> [policy: prefill clock] -> [governor] -> prefill
//   [extract features] -> [policy: decode clock ] -> [governor] -> token loop
//        ^ every policy_interval_tokens, re-extract + re-apply       |
//        +-----------------------------------------------------------+
//
// Runs entirely on the caller's thread. Interaction with the telemetry
// thread is limited to relaxed atomic reads (features, energy counter);
// interaction with the governor is a mutexed call at phase boundaries and
// every N tokens — never per token. Governor/telemetry/policy may be null
// (e.g. NVML unavailable): the pipeline then runs plain inference.
class InferencePipeline {
public:
    // model/context: raw, non-owning pointers — llama.cpp object lifetimes
    //   are managed entirely by the caller (main.cpp), which constructs a
    //   fresh InferencePipeline (and a fresh llama_context) per run.
    // governor/telemetry/policy: shared ownership, and each MAY be nullptr
    //   (see class comment above) — every method that uses them checks for
    //   null first and degrades to plain inference if so.
    // metrics: a REFERENCE (not shared_ptr) because exactly one
    //   MetricsLogger is constructed in main() and lives for the whole
    //   program; the pipeline never needs to extend its lifetime, just call
    //   into it.
    // config: taken by value and moved into cfg_ — the caller's copy is left
    //   in a moved-from state, which is fine since main.cpp doesn't reuse
    //   the same PipelineConfig object instance after passing it in (it
    //   rebuilds run_label/stream_output on the same `cfg` variable each
    //   call in main.cpp's run_once lambda, then passes it here again by
    //   value).
    InferencePipeline(llama_model* model,
                      llama_context* context,
                      std::shared_ptr<ClockGovernor> governor,
                      std::shared_ptr<PowerTelemetry> telemetry,
                      std::shared_ptr<PolicyEngine> policy,
                      MetricsLogger& metrics,
                      PipelineConfig config);

    // Tokenizes, prefills and decodes. Throws std::runtime_error on
    // unrecoverable llama.cpp failures.
    // (Tokenization actually already happened in main.cpp before this is
    // called — prompt_tokens arrives pre-tokenized; "tokenizes" in the
    // comment above refers to detokenizing generated tokens back to text
    // during decode.)
    RunResult run(const std::vector<llama_token>& prompt_tokens);

private:
    // Assembles one RuntimeFeatures snapshot: phase + this pipeline's own
    // bookkeeping (model size, KV usage) + (if telemetry_ is non-null) a
    // fresh telemetry snapshot. `const` because it doesn't mutate any
    // pipeline state, only reads it.
    RuntimeFeatures extract_features(Phase phase, uint32_t n_past,
                                     double ema_ms_per_token) const;
    // Queries the policy and applies the decision. Returns the applied
    // window (or {0,0} when clock control is unavailable).
    PredictedClock apply_policy(const RuntimeFeatures& f);

    llama_model*   model_;    // non-owning: caller keeps this alive for the pipeline's lifetime
    llama_context* context_;  // non-owning: same as above
    const llama_vocab* vocab_;  // non-owning: derived from model_, valid as long as model_ is

    std::shared_ptr<ClockGovernor>  governor_;   // may be null: no clock control available
    std::shared_ptr<PowerTelemetry> telemetry_;  // may be null: no GPU telemetry available
    std::shared_ptr<PolicyEngine>   policy_;     // may be null: no clock policy configured
    MetricsLogger&                  metrics_;    // never null: a reference to the one shared logger
    PipelineConfig                  cfg_;        // this run's configuration, owned by value

    uint64_t model_bytes_ = 0;  // cached llama_model_size(), computed once in the constructor
    uint32_t n_ctx_       = 0;  // cached llama_n_ctx(context_), computed once in the constructor
};

}  // namespace avis
