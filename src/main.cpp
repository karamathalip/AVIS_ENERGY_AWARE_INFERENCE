// =============================================================================
// AVIS Inference — energy-aware llama.cpp runtime.
// =============================================================================
//
// This file is the executable entry point. It does NOT contain any of the
// energy-awareness logic itself — that logic lives in src/avis/*. This file's
// only job is to:
//   1. Parse CLI flags into a CliOptions struct.
//   2. Ask the user (interactively, via stdin) for the prompt and sampling
//      parameters.
//   3. Construct the "energy stack" (NVML session -> clock governor ->
//      background telemetry thread), tolerating total absence of a GPU.
//   4. Construct the policy engine (either the adaptive rule-based one, or a
//      fixed-clock one if the user asked for a dataset sweep via --lock).
//   5. Load the model and tokenize the prompt using llama.cpp.
//   6. Run one (optional) warmup generation and one measured generation
//      through InferencePipeline.
//   7. Print the final report and tear everything down in a safe order.
//
// Wiring diagram (who owns / depends on whom):
//   NvmlSession (RAII NVML lifetime — nvmlInit/nvmlShutdown)
//     -> ClockGovernor  (RAII SM-clock lock, permission fallback, thermal override)
//     -> PowerTelemetry (detached lock-free poller, energy integration, thermal watchdog)
//   PolicyEngine (rule-based mock today, learned model tomorrow)
//   InferencePipeline (phase-aware prefill/decode with on-the-fly re-planning)
//   MetricsLogger (J/token, tok/s, EDP -> CSV)

// ----------------------------- Standard library -----------------------------
#include <cstdio>   // std::fprintf — used instead of iostream for stderr diagnostics
#include <iostream> // std::cin / std::cout for the interactive prompt
#include <memory>   // std::shared_ptr / std::unique_ptr for RAII ownership
#include <string>   // std::string for prompts, paths, labels
#include <vector>   // std::vector<llama_token> for the tokenized prompt buffer

// ------------------------------- llama.cpp -----------------------------------
#include "llama.h"  // llama_model, llama_context, tokenizer, backend init/free

// --------------------------------- AVIS ---------------------------------------
// Each header below is one module of the energy-aware runtime; see the
// corresponding .hpp/.cpp file for its own detailed commentary.
#include "avis/gpu_control.hpp"  // NvmlSession, ClockGovernor
#include "avis/metrics.hpp"      // PhaseMetrics, MetricsLogger
#include "avis/pipeline.hpp"     // InferencePipeline, PipelineConfig, RunResult
#include "avis/policy.hpp"       // PolicyEngine, RuleBasedPolicy, FixedClockPolicy
#include "avis/telemetry.hpp"    // PowerTelemetry, TelemetrySnapshot

// An anonymous namespace confines these helpers to this translation unit only
// (internal linkage) — nothing outside main.cpp can see or call them.
namespace {

// ANSI escape codes used to colorize terminal output. Declared `constexpr` so
// they are compile-time constants with no runtime cost.
constexpr const char* kRed   = "\033[31m";  // section banners
constexpr const char* kCyan  = "\033[36m";  // interactive prompts
constexpr const char* kReset = "\033[0m";   // resets terminal color to default

// llama.cpp calls this callback for every internal log line it wants to emit.
// We only forward ERROR-level (and above) messages to stderr; everything else
// (INFO/DEBUG/WARN chatter from loading a GGUF file, etc.) is silently
// dropped so the terminal stays readable. Registered via llama_log_set below.
void llama_log_silencer(enum ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "%s", text);
    }
}

// All command-line-configurable knobs, with sensible defaults baked in as
// member initializers. Populated by parse_args() below.
struct CliOptions {
    std::string model_path;                 // required positional arg: path to a .gguf file
    std::string csv_path       = "avis_metrics.csv"; // where MetricsLogger appends rows
    std::string label          = "avis";    // run label written into every CSV row
    double      ttft_ms        = 2000.0;    // time-to-first-token SLO (prefill budget)
    double      ms_per_token   = 50.0;      // per-token latency SLO (decode budget)
    int         n_predict      = 4096;      // max tokens to generate before stopping
    int         n_ctx          = 16000;     // llama.cpp context window size (tokens)
    bool        warmup         = true;      // run one throwaway generation first?

    // Dataset-generation mode: lock SM clocks to a fixed window for the whole
    // run and bypass the adaptive policy engine entirely (--lock min:max).
    // This is how scripts/sweep.sh produces training data: it calls this
    // binary once per (clock window, prompt, repeat) cell.
    bool        static_lock    = false;
    unsigned    lock_min_mhz   = 0;
    unsigned    lock_max_mhz   = 0;
};

// Prints a one-line usage summary to stderr. Called when argument parsing
// fails so the user immediately sees the correct invocation.
void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s <model.gguf> [--tpot <ms/token>] [--ttft <ms>] "
        "[--n-predict <n>] [--ctx <n>] [--csv <path>] [--label <name>] "
        "[--lock <min:max>] [--no-warmup]\n", argv0);
}

// Hand-rolled CLI parser (no external argument-parsing library is used —
// this is a small, fixed set of flags, so a manual loop is simpler and has
// zero extra dependencies).
//
// argv[0] is the program name (skipped); argv[1] is the mandatory model
// path; everything after that is an optional `--flag value` pair, scanned
// left to right. Returns false (and leaves opt partially filled) on any
// parse error, which main() turns into a usage message and exit code 1.
bool parse_args(int argc, char** argv, CliOptions& opt) {
    if (argc < 2) {
        // No model path supplied at all — nothing else to parse.
        return false;
    }
    opt.model_path = argv[1];

    // i starts at 2 because argv[0] = program name, argv[1] = model path,
    // both already consumed above.
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];

        // Small local helper: consumes and returns the NEXT argv entry as
        // this flag's value, or prints an error and returns nullptr if there
        // isn't one (e.g. "--tpot" was the last argument with no number
        // after it). Captures `i` and `argc` by reference so it can advance
        // the outer loop's index when it successfully consumes a value.
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];  // pre-increment: advance i, then read argv[i]
        };

        if (a == "--tpot") {
            // Target time-per-output-token in milliseconds (decode SLO).
            const char* v = next("--tpot"); if (!v) return false;
            opt.ms_per_token = std::stod(v);
        } else if (a == "--ttft") {
            // Target time-to-first-token in milliseconds (prefill SLO).
            const char* v = next("--ttft"); if (!v) return false;
            opt.ttft_ms = std::stod(v);
        } else if (a == "--n-predict") {
            // Hard cap on how many tokens the decode loop will generate.
            const char* v = next("--n-predict"); if (!v) return false;
            opt.n_predict = std::stoi(v);
        } else if (a == "--ctx") {
            // llama.cpp KV-cache / context window size, in tokens.
            const char* v = next("--ctx"); if (!v) return false;
            opt.n_ctx = std::stoi(v);
        } else if (a == "--csv") {
            // Override the default metrics CSV output path.
            const char* v = next("--csv"); if (!v) return false;
            opt.csv_path = v;
        } else if (a == "--label") {
            // Human-readable tag stored in every CSV row for this run
            // (e.g. so a sweep script can identify which cell a row belongs to).
            const char* v = next("--label"); if (!v) return false;
            opt.label = v;
        } else if (a == "--lock") {
            // Static dataset-sweep mode: parse "min:max" into two unsigned
            // MHz values and flip on static_lock so main() swaps in a
            // FixedClockPolicy instead of the adaptive RuleBasedPolicy.
            const char* v = next("--lock"); if (!v) return false;
            std::string s(v);
            size_t colon = s.find(':');
            if (colon == std::string::npos) {
                std::fprintf(stderr, "--lock expects <min:max>, got %s\n", v);
                return false;
            }
            // substr(0, colon) is everything before ':'; substr(colon + 1)
            // is everything after it. stoul parses base-10 unsigned longs.
            opt.lock_min_mhz = static_cast<unsigned>(std::stoul(s.substr(0, colon)));
            opt.lock_max_mhz = static_cast<unsigned>(std::stoul(s.substr(colon + 1)));
            opt.static_lock  = true;
        } else if (a == "--no-warmup") {
            // Boolean flag (no value follows it) — skip the throwaway
            // warmup generation and go straight to the measured run.
            opt.warmup = false;
        } else {
            // Anything else is a typo or unsupported flag — fail loudly
            // rather than silently ignoring it.
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

// Interactively prompts the user on stdin for the three llama.cpp sampling
// parameters and returns them bundled into a SamplingParams struct (defined
// in policy.hpp's sibling pipeline.hpp — see PipelineConfig::sampling).
avis::SamplingParams read_sampling_params() {
    avis::SamplingParams p;
    std::cout << kCyan << "->Enter temperature: " << kReset;
    std::cin >> p.temperature;   // operator>> on float stops at whitespace
    std::cout << kCyan << "->Enter top_p: " << kReset;
    std::cin >> p.top_p;
    std::cout << kCyan << "->Enter top_k: " << kReset;
    std::cin >> p.top_k;
    // std::cin >> leaves the trailing newline in the input buffer; if we
    // didn't consume it here, the *next* std::getline call (for prompts)
    // would immediately read an empty line instead of waiting for input.
    std::cin.ignore();
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    // ------------------------------------------------------------ CLI parsing
    CliOptions opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 1;  // malformed invocation — nothing else has been allocated yet
    }

    // ------------------------------------------------------- interactive banner
    std::cout << kRed << "\t\tWelcome to AVIS Inference\n"
              << "-------------------------------------------------" << kReset << "\n";

    // ---------------------------------------------------- collect the prompt
    // getline (not operator>>) is used here so the user can type a prompt
    // containing spaces; it reads up to (and discards) the newline.
    std::cout << kCyan << "->Enter system prompt:" << kReset << "\n";
    std::string system_prompt;
    std::getline(std::cin, system_prompt);
    std::cout << kCyan << "->Enter user prompt:" << kReset << "\n";
    std::string user_prompt;
    std::getline(std::cin, user_prompt);
    avis::SamplingParams sampling = read_sampling_params();
    std::cout << kRed << "-------------------------------------------------" << kReset << "\n";

    // ------------------------------------------------- energy stack (optional)
    // Everything NVML-related degrades gracefully: without a GPU/NVML the
    // pipeline runs plain inference and metrics report zero energy. All three
    // objects are shared_ptr because PowerTelemetry's background thread and
    // InferencePipeline both need to keep them alive independently of main's
    // own stack frame — see gpu_control.hpp / telemetry.hpp for why shared
    // ownership (not a raw pointer or reference) is required here.
    std::shared_ptr<avis::NvmlSession>    session;
    std::shared_ptr<avis::ClockGovernor>  governor;
    std::shared_ptr<avis::PowerTelemetry> telemetry;
    try {
        // NvmlSession's constructor calls nvmlInit() + gets device handle 0;
        // throws std::runtime_error if either fails (no NVIDIA driver, no
        // GPU present, etc). Caught below so a GPU-less machine still runs.
        session   = std::make_shared<avis::NvmlSession>();
        // ClockGovernor's constructor probes whether we have permission to
        // lock clocks (needs elevated privileges); it never throws — a
        // permission failure just disables itself and logs a warning.
        governor  = std::make_shared<avis::ClockGovernor>(session);
        // PowerTelemetry owns a detached background thread; construction
        // just prepares the shared state, start() actually spawns the thread.
        telemetry = std::make_shared<avis::PowerTelemetry>(session, governor);
        telemetry->start();
        // Installs SIGINT/SIGTERM handlers that best-effort reset the GPU
        // clock lock before the process dies, so Ctrl-C doesn't leave the
        // card stuck at a locked frequency.
        avis::ClockGovernor::install_signal_reset(governor.get());
    } catch (const std::exception& e) {
        // NvmlSession construction is the only thing in this block that can
        // throw; if it does, session/governor/telemetry are left as null
        // shared_ptrs, and every downstream consumer treats null as "energy
        // awareness unavailable, run plain inference".
        std::fprintf(stderr, "[avis] WARNING: NVML unavailable (%s). "
                             "Running without energy awareness.\n", e.what());
    }

    // In static-lock mode (dataset sweeps) the adaptive policy is replaced by
    // a fixed window, so the CSV records the true applied clocks per phase.
    // Thermal emergency protection still applies in this mode — it lives on
    // the telemetry thread's watchdog, entirely independent of which policy
    // (if any) is selected here.
    std::shared_ptr<avis::PolicyEngine> policy;
    if (opt.static_lock) {
        if (!governor || !governor->enabled()) {
            // Not fatal: we still run the FixedClockPolicy so the pipeline's
            // apply_policy() calls are consistent, they'll just silently
            // no-op inside the governor (enabled() == false), and the CSV
            // rows will show applied_min/max = 0, which is how a downstream
            // dataset-cleaning script can identify + discard these rows.
            std::fprintf(stderr, "[avis] WARNING: --lock requested but clock "
                                 "control is unavailable; running unlocked.\n");
        }
        policy = std::make_shared<avis::FixedClockPolicy>(opt.lock_min_mhz,
                                                          opt.lock_max_mhz);
    } else {
        // Normal operating mode: the mock rule-based predictor described in
        // policy.hpp/.cpp (phase-aware, with a decode-side feedback loop).
        policy = std::make_shared<avis::RuleBasedPolicy>();
    }

    // Opens (or appends to) the CSV file that will receive one row per phase
    // per run. Construction never throws — if the file can't be opened it
    // logs a warning and log() becomes a silent no-op (console report still
    // works).
    avis::MetricsLogger metrics(opt.csv_path);

    // -------------------------------------------------------------- llama.cpp
    // Register our log filter before touching any other llama.cpp API so we
    // don't miss early log lines (e.g. from GGML backend init).
    llama_log_set(llama_log_silencer, nullptr);
    llama_backend_init();  // must be called once before any model/context use

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;  // offload as many layers as possible to GPU
    llama_model* model = llama_model_load_from_file(opt.model_path.c_str(), model_params);
    if (!model) {
        // Model loading failed (bad path, corrupt GGUF, out of VRAM, etc).
        // We must still call llama_backend_free() to release backend
        // resources that llama_backend_init() acquired, even on this early
        // failure path.
        std::fprintf(stderr, "failed to load model: %s\n", opt.model_path.c_str());
        llama_backend_free();
        return 1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(opt.n_ctx);  // KV-cache capacity in tokens

    // vocab is owned by `model` — no separate lifetime to manage, valid as
    // long as `model` is valid.
    const llama_vocab* vocab = llama_model_get_vocab(model);

    // Builds the ChatML-style prompt template. This hardcodes the ChatML
    // format (<|im_start|>/<|im_end|>) which matches Qwen/DeepSeek-family
    // models; if you swap in a Llama-3/Mistral/Phi model, adjust this
    // template (see ML_Policy_Engine/training_data_gen.cpp for a
    // per-model-family template dispatcher you could reuse here).
    const std::string formatted =
        "<|im_start|>system\n" + system_prompt + "\n<|im_end|>\n"
        "<|im_start|>user\n" + user_prompt + "\n<|im_end|>\n"
        "<|im_start|>assistant\n";

    // Pre-allocate a worst-case-sized token buffer (one slot per context
    // position) before calling the tokenizer, since llama_tokenize needs a
    // pre-sized destination buffer rather than growing one itself.
    std::vector<llama_token> tokens(static_cast<size_t>(opt.n_ctx));
    int n_tokens = llama_tokenize(vocab, formatted.c_str(),
                                  static_cast<int32_t>(formatted.size()),
                                  tokens.data(), opt.n_ctx,
                                  /*add_special=*/true, /*parse_special=*/false);
    if (n_tokens <= 0) {
        // llama_tokenize returns a negative count (or zero) if the buffer
        // was too small or tokenization otherwise failed — most commonly
        // because the formatted prompt doesn't fit in n_ctx tokens.
        std::fprintf(stderr, "tokenization failed (prompt too long for ctx?)\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    // Shrink the buffer down from the worst-case n_ctx allocation to the
    // actual number of tokens produced, so downstream code (InferencePipeline)
    // sees a vector whose size() is the real prompt length.
    tokens.resize(static_cast<size_t>(n_tokens));

    // Bundle everything InferencePipeline needs to run a generation into one
    // config struct. run_label and stream_output are overwritten per-call
    // inside the run_once lambda below (warmup vs measured run differ on
    // both).
    avis::PipelineConfig cfg;
    cfg.n_predict           = opt.n_predict;
    cfg.target.ttft_ms      = opt.ttft_ms;
    cfg.target.ms_per_token = opt.ms_per_token;
    cfg.sampling            = sampling;

    int exit_code = 0;
    try {
        // Local lambda that performs one full generation: fresh llama_context
        // (so KV-cache state from a previous run never leaks into this one),
        // a fresh InferencePipeline bound to that context, then run() it.
        //
        // Captures opt/cfg/model/ctx_params/governor/telemetry/policy/metrics
        // by reference ([&]) since this lambda is only ever called
        // synchronously, within main's own stack frame, before any of those
        // go out of scope.
        auto run_once = [&](const std::string& label, bool stream) {
            // unique_ptr with a custom deleter (&llama_free) ensures the
            // context is freed exactly once, even if InferencePipeline::run()
            // throws — RAII instead of a manual llama_free() call on every
            // exit path.
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model, ctx_params), &llama_free);
            if (!ctx) {
                throw std::runtime_error("llama_init_from_model failed");
            }
            cfg.run_label     = label;
            cfg.stream_output = stream;
            // governor/telemetry/policy are passed as shared_ptr copies; any
            // of them may be null (no GPU / no permission) and
            // InferencePipeline is written to tolerate that (see pipeline.cpp).
            avis::InferencePipeline pipeline(model, ctx.get(), governor, telemetry,
                                             policy, metrics, cfg);
            return pipeline.run(tokens);
            // ctx (unique_ptr) goes out of scope here and calls llama_free
            // automatically, whether run() returned normally or threw.
        };

        if (opt.warmup) {
            // A throwaway generation to let llama.cpp warm up its caches
            // (CUDA kernel JIT, memory-mapping the GGUF, etc.) before the
            // timed run — otherwise the first run's latency would be
            // artificially inflated by one-time setup costs.
            std::cout << kRed << "############ WARMUP RUN ############" << kReset << "\n";
            run_once(opt.label + "_warmup", /*stream=*/false);
        }

        // The measured run: streamed to the console (stream=true) and its
        // result captured for the final report + CSV write (done inside
        // pipeline.run() itself via MetricsLogger; RunResult additionally
        // carries the generated text and the PhaseMetrics for console
        // reporting here).
        std::cout << kRed << "############ AVIS "
                  << (opt.static_lock ? "STATIC-LOCK" : "ENERGY-AWARE")
                  << " RUN ############" << kReset << "\n";
        avis::RunResult r = run_once(opt.label, /*stream=*/true);
        avis::MetricsLogger::print_report(r.prefill, r.decode);
        std::cout << "Metrics appended to " << opt.csv_path << "\n";
    } catch (const std::exception& e) {
        // Any failure during model init, tokenization already handled above,
        // or generation (llama_decode failure, empty prompt, context
        // overflow, etc.) lands here. We don't rethrow — we fall through to
        // the teardown code below so the GPU clock lock is still released
        // even on a failed run.
        std::fprintf(stderr, "[avis] FATAL: %s\n", e.what());
        exit_code = 1;
    }

    // Orderly teardown: stop telemetry first so its last thermal action races
    // nothing, then the governor destructor resets clocks, then NVML shuts
    // down when the final NvmlSession reference (held inside governor and
    // telemetry, both about to be destroyed) drops to zero.
    if (telemetry) {
        // Signals the detached polling thread to stop and waits (bounded,
        // see telemetry.cpp) for it to actually exit before we proceed —
        // otherwise the governor's clock reset below could race a
        // still-running thermal-emergency check.
        telemetry->stop();
    }
    if (governor) {
        // Explicit release here (in addition to the destructor doing this
        // too) makes the reset happen deterministically before
        // llama_backend_free()/exit, rather than whenever the shared_ptr's
        // reference count happens to hit zero.
        governor->release();
    }

    llama_model_free(model);
    llama_backend_free();
    return exit_code;
}
