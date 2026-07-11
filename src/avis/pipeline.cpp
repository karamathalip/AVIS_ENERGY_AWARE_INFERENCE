#include "pipeline.hpp"

#include <chrono>     // std::chrono::steady_clock for latency measurement
#include <cstdio>     // std::printf/std::fwrite/std::fflush for streamed output
#include <stdexcept>  // std::runtime_error for all failure paths in this file

namespace avis {

// Anonymous namespace: helpers and RAII guard types with internal linkage,
// used only within this translation unit.
namespace {
// Short alias so every timing call site below reads `steady::now()` /
// `steady::time_point` instead of the fully-qualified
// std::chrono::steady_clock everywhere. steady_clock (not system_clock) is
// used deliberately: it is monotonic and unaffected by wall-clock
// adjustments (NTP sync, manual clock changes), which matters for measuring
// elapsed durations accurately.
using steady = std::chrono::steady_clock;

// Computes the elapsed time between two steady_clock timestamps, in
// fractional milliseconds. std::chrono::duration<double, std::milli> is a
// duration type whose "tick" is a millisecond, represented as a double, so
// .count() directly yields a millisecond value with sub-millisecond
// precision (unlike an integer-based duration, which would truncate).
double ms_between(steady::time_point a, steady::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// RAII for llama_batch so throw paths cannot leak it.
// llama_batch is a plain C struct with heap-allocated internal arrays
// (token/pos/n_seq_id/seq_id/logits) that llama_batch_init allocates and
// llama_batch_free releases. Without this wrapper, any exception thrown
// between llama_batch_init() and the matching llama_batch_free() call
// (e.g. from llama_decode() failing) would leak that memory. Wrapping it in
// a stack-allocated guard object means the destructor runs during stack
// unwinding regardless of how the enclosing scope is exited.
struct BatchGuard {
    llama_batch batch;  // the actual llama.cpp batch struct this guard owns
    // n_tokens: how many token slots to allocate. The trailing two
    // llama_batch_init arguments (0, 1) mean "no embeddings" and "1
    // sequence" respectively — this pipeline only ever runs a single
    // sequence (no batched multi-sequence generation).
    explicit BatchGuard(int32_t n_tokens) : batch(llama_batch_init(n_tokens, 0, 1)) {
        if (batch.token == nullptr) {
            // llama_batch_init signals allocation failure by leaving
            // batch.token null rather than throwing itself (it's a C API).
            throw std::runtime_error("llama_batch_init failed");
        }
    }
    // Runs automatically when a BatchGuard goes out of scope — whether by
    // normal return or by an exception unwinding through it.
    ~BatchGuard() { llama_batch_free(batch); }
    // Deleted: a llama_batch's internal arrays are singly-owned by whichever
    // BatchGuard called llama_batch_init; copying the struct would produce
    // two BatchGuards both believing they own (and will free) the same
    // underlying heap arrays, causing a double-free when both destructors run.
    BatchGuard(const BatchGuard&) = delete;
    BatchGuard& operator=(const BatchGuard&) = delete;
};

// Same RAII pattern as BatchGuard, but for the llama_sampler chain (the
// object that actually picks the next token given temperature/top_p/top_k
// settings and the model's output logits).
struct SamplerGuard {
    llama_sampler* chain;  // the constructed sampler chain this guard owns
    explicit SamplerGuard(const SamplingParams& p) {
        // A "sampler chain" applies a sequence of transformations to the
        // logits before drawing a token. The order here matters: top_k
        // first narrows the candidate set to the K most likely tokens, then
        // top_p further narrows by cumulative probability mass within that
        // set, then temperature rescales the remaining distribution's
        // sharpness, and finally "dist" performs the actual random draw
        // from what's left. This is the standard llama.cpp sampling recipe.
        chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
        // LLAMA_DEFAULT_SEED lets llama.cpp pick its own (effectively
        // random, time-based) seed rather than a fixed one — successive
        // runs will generally produce different token sequences even with
        // identical sampling parameters and the same prompt.
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    // Frees the entire chain (and every sampler stage added above) in one
    // call — llama_sampler_free on a chain recursively frees its members.
    ~SamplerGuard() { llama_sampler_free(chain); }
    SamplerGuard(const SamplerGuard&) = delete;
    SamplerGuard& operator=(const SamplerGuard&) = delete;
};
}  // namespace

InferencePipeline::InferencePipeline(llama_model* model,
                                     llama_context* context,
                                     std::shared_ptr<ClockGovernor> governor,
                                     std::shared_ptr<PowerTelemetry> telemetry,
                                     std::shared_ptr<PolicyEngine> policy,
                                     MetricsLogger& metrics,
                                     PipelineConfig config)
    : model_(model),
      context_(context),
      vocab_(llama_model_get_vocab(model)),   // derive vocab once; valid as long as model_ is
      governor_(std::move(governor)),         // std::move: take ownership of the shared_ptr, no refcount churn
      telemetry_(std::move(telemetry)),
      policy_(std::move(policy)),
      metrics_(metrics),                      // bind the reference member
      cfg_(std::move(config)) {               // move the (possibly large, string-containing) config in
    // Cache these two values once at construction rather than re-querying
    // llama.cpp on every extract_features() call — neither the model size
    // nor the context's configured capacity changes during a run.
    model_bytes_ = llama_model_size(model_);
    n_ctx_       = llama_n_ctx(context_);
}

RuntimeFeatures InferencePipeline::extract_features(Phase phase, uint32_t n_past,
                                                    double ema_ms_per_token) const {
    RuntimeFeatures f;
    f.phase            = phase;
    f.model_bytes      = model_bytes_;
    f.kv_used_cells    = n_past;       // pipeline-tracked: exact and thread-local
    f.kv_capacity      = n_ctx_;
    f.ema_ms_per_token = ema_ms_per_token;

    if (telemetry_) {
        // A single snapshot() call reads all the telemetry-derived fields
        // together, so they're at least mutually consistent as of one
        // instant, rather than calling multiple separate accessors that
        // could each observe a slightly different poll iteration.
        TelemetrySnapshot s = telemetry_->snapshot();  // relaxed atomic reads
        f.vram_used_mb  = s.vram_used_mb;
        f.vram_total_mb = s.vram_total_mb;
        f.gpu_temp_c    = s.temp_c;
        f.power_w       = s.power_w;
        f.sm_clock_mhz  = s.sm_clock_mhz;
    }
    // If telemetry_ is null, these fields simply keep their RuntimeFeatures
    // default values (0 / 0.0) — the policy's thermal-derate and other
    // telemetry-dependent rules naturally become inert (e.g. gpu_temp_c == 0
    // never reaches derate_temp_c), which is the correct degraded behavior.
    return f;
}

PredictedClock InferencePipeline::apply_policy(const RuntimeFeatures& f) {
    if (!policy_ || !governor_ || !governor_->enabled()) {
        // No policy configured, no governor at all, or the governor exists
        // but has no clock-lock permission — in every one of these cases
        // there is nothing meaningful to apply, so return a default-
        // constructed PredictedClock ({0, 0, ""}), which callers treat as
        // "no window was applied this call".
        return {};
    }
    PredictedClock d = policy_->get_optimal_clock(f, cfg_.target);
    if (!governor_->set_clock_range(d.min_mhz, d.max_mhz, d.reason.c_str())) {
        // The governor refused to apply it — either a thermal emergency
        // override is currently active, or permission was just lost. Either
        // way, report "nothing was applied" rather than the window the
        // policy WANTED but which did not actually take effect on the
        // hardware — this keeps result.applied_min/max_mhz in the metrics
        // truthful.
        return {};  // thermal override active or permission lost
    }
    return d;
}

RunResult InferencePipeline::run(const std::vector<llama_token>& prompt_tokens) {
    const uint32_t n_prompt = static_cast<uint32_t>(prompt_tokens.size());
    if (n_prompt == 0) {
        // An empty prompt has nothing to prefill and nothing to condition
        // generation on — reject it before touching llama.cpp or the GPU at
        // all.
        throw std::runtime_error("empty prompt");
    }
    if (n_prompt >= n_ctx_) {
        // The prompt alone would fill (or overflow) the entire context
        // window, leaving no room for the KV cache to grow during decode —
        // fail fast with a clear message rather than letting llama_decode
        // fail later with a more cryptic internal error.
        throw std::runtime_error("prompt does not fit in context window");
    }

    RunResult result;
    // Snapshot the energy counter before doing any work, so the prefill
    // phase's energy can later be computed as (counter after prefill) -
    // (counter now). 0 if there's no telemetry at all (GPU-less run).
    const uint64_t energy_start = telemetry_ ? telemetry_->energy_nj() : 0;

    // ------------------------------------------------------------- Prefill
    // Build the feature snapshot for the prefill phase: n_past is 0 (no
    // tokens processed yet) and ema_ms_per_token is 0.0 (no decode latency
    // exists yet — this field is only meaningful during decode).
    RuntimeFeatures f = extract_features(Phase::Prefill, 0, 0.0);
    f.prompt_tokens = n_prompt;
    // Ask the policy for a prefill clock window and apply it BEFORE running
    // the actual prefill decode call, so the GPU is already at the
    // requested frequency when the heavy compute-bound work begins.
    PredictedClock applied = apply_policy(f);

    // Allocate a batch sized for the whole prompt in one shot — prefill
    // processes every prompt token in a single llama_decode() call (as
    // opposed to decode, which processes one token per call).
    BatchGuard guard(static_cast<int32_t>(n_prompt));
    llama_batch& batch = guard.batch;  // reference for convenience; guard.batch remains the true owner
    batch.n_tokens = static_cast<int32_t>(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) {
        batch.token[i]     = prompt_tokens[i];       // the actual token ID at this position
        batch.pos[i]       = static_cast<llama_pos>(i);  // this token's position in the sequence
        batch.n_seq_id[i]  = 1;    // this token belongs to exactly 1 sequence
        batch.seq_id[i][0] = 0;    // ...specifically sequence ID 0 (the only sequence we use)
        batch.logits[i]    = false;  // don't bother computing output logits for this position...
    }
    // ...except the very last position, whose logits we DO need (to sample
    // the first generated token from). Computing logits for every position
    // would be wasted work — we only care what the model predicts comes
    // after the entire prompt.
    batch.logits[n_prompt - 1] = true;

    const auto t_prefill_start = steady::now();
    if (llama_decode(context_, batch) != 0) {
        // Non-zero return from llama_decode signals an internal llama.cpp
        // failure (e.g. out of KV cache space, a CUDA error) — this
        // exception unwinds through main.cpp's try/catch, and BatchGuard's
        // destructor still runs during that unwind, freeing the batch.
        throw std::runtime_error("llama_decode failed during prefill");
    }
    const auto t_prefill_end = steady::now();
    // Snapshot the energy counter again immediately after prefill completes,
    // so (energy_after_prefill - energy_start) is exactly the energy
    // consumed by this one llama_decode call.
    const uint64_t energy_after_prefill = telemetry_ ? telemetry_->energy_nj() : 0;

    // Populate the prefill PhaseMetrics with everything measured above.
    result.prefill.label           = cfg_.run_label;
    result.prefill.phase           = Phase::Prefill;
    result.prefill.tokens          = n_prompt;
    result.prefill.latency_ms      = ms_between(t_prefill_start, t_prefill_end);
    result.prefill.energy_nj       = energy_after_prefill - energy_start;
    result.prefill.applied_min_mhz = applied.min_mhz;
    result.prefill.applied_max_mhz = applied.max_mhz;
    if (telemetry_) {
        // Record the ACTUAL measured clock/temperature at the end of the
        // phase (not just what the policy requested) — this is what lets a
        // dataset-cleaning script later detect cells where the driver
        // didn't honor the requested lock (see scripts/validate_dataset.py).
        TelemetrySnapshot s = telemetry_->snapshot();
        result.prefill.sm_clock_mhz = s.sm_clock_mhz;
        result.prefill.gpu_temp_c   = s.temp_c;
    }
    metrics_.log(result.prefill);  // append this phase's row to the CSV immediately

    // -------------------------------------------------------------- Decode
    SamplerGuard sampler(cfg_.sampling);  // build the sampler chain once, reused for every generated token

    uint32_t n_past = n_prompt;   // KV cache position the NEXT token will be written to
    uint32_t n_generated = 0;     // how many tokens have been produced so far this phase
    double ema_ms = 0.0;          // exponential moving average of per-token latency; 0 = "no samples yet"
    unsigned last_temp = f.gpu_temp_c;  // fallback temperature if telemetry_ is null at phase end

    // Fresh feature snapshot for the start of decode (n_past has now
    // advanced past the prompt; ema_ms is still 0.0 since no tokens have
    // been generated yet).
    f = extract_features(Phase::Decode, n_past, ema_ms);
    f.prompt_tokens = n_prompt;
    applied = apply_policy(f);
    // Remember the very first decode window in case the loop below produces
    // zero tokens (e.g. immediate end-of-generation) — in that case
    // `applied` from inside the loop's re-planning block would never get a
    // chance to update, and we want the metrics to reflect at least this
    // initial decision rather than an all-zero window.
    const auto first_decode_window = applied;

    if (cfg_.stream_output) {
        // \033[35m = magenta (the "OUTPUT:" label), \033[33m = yellow
        // (the generated text itself, printed as tokens arrive below).
        std::printf("\n\033[35mOUTPUT:\033[0m \033[33m");
    }

    const auto t_decode_start = steady::now();
    auto t_last_token = t_decode_start;  // updated after every generated token, for per-token latency

    // Main decode loop: runs until either n_predict tokens have been
    // generated, the context window fills up (n_past reaches n_ctx_), or
    // the model emits an end-of-generation token (checked inside the loop
    // body below).
    for (int i = 0; i < cfg_.n_predict && n_past < n_ctx_; ++i) {
        // Sample the next token from the logits currently held by the
        // context (-1 means "use the logits from the last decoded
        // position", which after the previous iteration's llama_decode
        // call is exactly the newly generated token's prediction for what
        // comes next).
        llama_token tok = llama_sampler_sample(sampler.chain, context_, -1);
        // Inform the sampler chain that this token was chosen — some
        // sampler stages (e.g. repetition penalties, though not used in
        // this chain) need to track accepted tokens; harmless/necessary
        // bookkeeping even for the simple chain configured here.
        llama_sampler_accept(sampler.chain, tok);
        if (llama_vocab_is_eog(vocab_, tok)) {
            // "End of generation" token (e.g. EOS, or a model-specific stop
            // token) — the model has signaled it considers the response
            // complete. Stop generating; this token itself is NOT added to
            // the output text or fed back into the context.
            break;
        }

        // Convert the token ID back into its text representation. 256
        // bytes is comfortably larger than any single token's UTF-8
        // encoding in practice (llama.cpp tokens are sub-word pieces).
        char piece[256];
        int len = llama_token_to_piece(vocab_, tok, piece, sizeof(piece) - 1, 0, false);
        if (len > 0) {
            result.text.append(piece, static_cast<size_t>(len));
            if (cfg_.stream_output) {
                // Write raw bytes directly (not via std::cout) and flush
                // immediately so the user sees each token appear in
                // real time rather than buffered until a newline.
                std::fwrite(piece, 1, static_cast<size_t>(len), stdout);
                std::fflush(stdout);
            }
        }
        // len <= 0 (detokenization failure) is silently ignored here rather
        // than treated as fatal — a single undecodable token piece
        // shouldn't abort an otherwise-successful generation; the token is
        // simply not appended to the output text, but decoding continues.

        // Rebuild the batch for a SINGLE new token, at the current n_past
        // position — decode only ever processes one token per
        // llama_decode() call (unlike prefill's whole-prompt batch above).
        batch.n_tokens     = 1;
        batch.token[0]     = tok;
        batch.pos[0]       = static_cast<llama_pos>(n_past);
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = true;  // we always need this token's logits, to sample the next one

        if (llama_decode(context_, batch) != 0) {
            throw std::runtime_error("llama_decode failed during decode");
        }
        ++n_past;       // KV cache has grown by one position
        ++n_generated;  // one more token successfully produced

        // Measure how long THIS token took (from the end of the previous
        // token to now) and fold it into the exponential moving average
        // that the decode-phase policy uses as its feedback signal.
        const auto now = steady::now();
        const double tok_ms = ms_between(t_last_token, now);
        t_last_token = now;
        // EMA over ~10 tokens: reactive enough for the feedback loop,
        // smooth enough to ignore single-token jitter.
        // On the very first token (ema_ms == 0.0), initialize the EMA
        // directly to that token's latency rather than blending it against
        // a meaningless zero — otherwise the first several tokens would
        // report an artificially low EMA while the average "catches up"
        // from zero.
        ema_ms = (ema_ms == 0.0) ? tok_ms : 0.9 * ema_ms + 0.1 * tok_ms;

        // On-the-fly re-planning: features drift (KV growth, temperature,
        // measured latency), so periodically hand the policy a fresh view.
        // policy_interval_tokens <= 0 disables re-planning entirely (the
        // initial decode window from before the loop remains in effect for
        // the whole phase); otherwise, re-plan every N generated tokens
        // (checked via modulo on the running n_generated counter).
        if (cfg_.policy_interval_tokens > 0 &&
            n_generated % static_cast<uint32_t>(cfg_.policy_interval_tokens) == 0) {
            f = extract_features(Phase::Decode, n_past, ema_ms);
            f.prompt_tokens = n_prompt;
            last_temp = f.gpu_temp_c;  // remember in case telemetry_ becomes unavailable by phase end
            PredictedClock next = apply_policy(f);
            if (next.max_mhz != 0) {
                // Only overwrite `applied` if apply_policy actually applied
                // something (max_mhz == 0 signals "nothing was applied this
                // call" — see apply_policy's early-return paths above,
                // e.g. thermal override active). This way, `applied` always
                // reflects the last window that was ACTUALLY set on the
                // hardware, not merely the last one requested.
                applied = next;
            }
        }
    }

    const auto t_decode_end = steady::now();
    if (cfg_.stream_output) {
        std::printf("\033[0m\n");  // reset color, newline after the streamed output
    }

    // Populate the decode PhaseMetrics with everything measured during the
    // loop above.
    result.decode.label           = cfg_.run_label;
    result.decode.phase           = Phase::Decode;
    result.decode.tokens          = n_generated;
    result.decode.latency_ms      = ms_between(t_decode_start, t_decode_end);
    result.decode.energy_nj       =
        (telemetry_ ? telemetry_->energy_nj() : 0) - energy_after_prefill;
    // Fall back to first_decode_window if `applied` never got updated
    // (max_mhz == 0 the whole loop, e.g. zero decode tokens were generated
    // or the governor never actually applied anything) — see the comment
    // by first_decode_window's declaration above for why this fallback
    // exists.
    result.decode.applied_min_mhz =
        applied.max_mhz ? applied.min_mhz : first_decode_window.min_mhz;
    result.decode.applied_max_mhz =
        applied.max_mhz ? applied.max_mhz : first_decode_window.max_mhz;
    result.decode.gpu_temp_c      = last_temp;  // overwritten below if telemetry_ is available
    if (telemetry_) {
        TelemetrySnapshot s = telemetry_->snapshot();
        result.decode.sm_clock_mhz = s.sm_clock_mhz;
        result.decode.gpu_temp_c   = s.temp_c;
    }
    metrics_.log(result.decode);  // append this phase's row to the CSV

    return result;
    // guard (BatchGuard) and sampler (SamplerGuard) both go out of scope
    // here, in reverse declaration order, and free the batch and sampler
    // chain respectively — whether we reach this normal return or an
    // exception was thrown earlier in this function.
}

}  // namespace avis
