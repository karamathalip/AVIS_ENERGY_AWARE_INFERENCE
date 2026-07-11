#pragma once

// This header defines the data model for one measured phase of inference
// (PhaseMetrics, with its derived energy/throughput formulas) and the CSV
// sink that persists those measurements across runs (MetricsLogger). This is
// the "output" side of AVIS: everything upstream (telemetry, governor,
// policy, pipeline) exists to produce the numbers this file records.

#include <cstdint>  // uint32_t (token counts), uint64_t (nanojoule energy counter)
#include <fstream>  // std::ofstream for the append-only CSV file handle
#include <mutex>    // std::mutex guarding concurrent log() calls
#include <string>   // std::string for the run label

#include "policy.hpp"  // Phase enum + phase_name() helper, reused for the CSV's "phase" column

namespace avis {

// One accounting window (a phase, or a whole run).
// A single PhaseMetrics instance describes everything measured about EITHER
// the prefill phase OR the decode phase of one generation (never both at
// once — InferencePipeline::run() constructs two separate instances, one per
// phase, each logged as its own CSV row).
struct PhaseMetrics {
    std::string label;            // e.g. "avis", "baseline" — run identifier, copied from PipelineConfig::run_label
    Phase       phase = Phase::Prefill;  // which phase this instance describes
    uint32_t    tokens = 0;              // tokens processed (prefill) or generated (decode) in this phase
    double      latency_ms = 0.0;        // wall-clock time this phase took, milliseconds
    uint64_t    energy_nj = 0;    // telemetry counter diff over the window
    unsigned    applied_min_mhz = 0;  // lower bound of the clock window the policy applied for this phase
    unsigned    applied_max_mhz = 0;  // upper bound of the clock window the policy applied for this phase
    unsigned    sm_clock_mhz = 0;  // measured clock at phase end (telemetry)
    unsigned    gpu_temp_c = 0;    // measured GPU temperature at phase end (telemetry)

    // Converts the raw nanojoule energy counter into joules for
    // human-readable reporting. 1e-9 because 1 J = 1e9 nJ.
    double energy_j() const { return static_cast<double>(energy_nj) * 1e-9; }
    // Throughput: tokens generated/processed per second. Guarded against
    // division by zero — returns 0 if latency_ms is 0 (e.g. a phase that
    // never actually ran, such as zero decode tokens produced because the
    // model immediately emitted an end-of-generation token).
    double tokens_per_s() const {
        return latency_ms > 0.0 ? tokens / (latency_ms / 1000.0) : 0.0;
    }
    // The headline energy-efficiency metric AVIS exists to minimize: joules
    // consumed per token produced. Guarded against division by zero — 0 if
    // no tokens were produced in this phase.
    double joules_per_token() const {
        return tokens ? energy_j() / tokens : 0.0;
    }
    // Energy-Delay Product: J * s. Lower is better on both axes at once.
    // EDP penalizes a policy that "cheats" by simply under-clocking
    // everything (which would lower energy_j() but blow up latency_ms) —
    // multiplying the two together means both must be small for EDP to be
    // small.
    double edp() const { return energy_j() * (latency_ms / 1000.0); }
};

// Append-only CSV sink. Mutexed for safety, but only ever called at phase
// boundaries — never inside the token loop.
class MetricsLogger {
public:
    // Opens (or creates) csv_path in append mode. Never throws: if the file
    // can't be opened, this object silently becomes a no-op logger (see
    // metrics.cpp) and the caller finds out only via the one-time stderr
    // warning printed during construction — this keeps a filesystem/
    // permission problem from crashing an otherwise-successful inference
    // run.
    explicit MetricsLogger(const std::string& csv_path);

    // Appends one CSV row describing the given phase's measurements. Safe to
    // call from any thread (guarded by mutex_), though in practice it's only
    // ever called from the single inference thread at phase boundaries —
    // the mutex exists for defensive correctness, not because concurrent
    // calls are expected in the current design.
    void log(const PhaseMetrics& m);
    // Prints a human-readable console summary combining a prefill and a
    // decode PhaseMetrics into one report (total energy, total time, overall
    // J/token and EDP). Static because it doesn't need any MetricsLogger
    // instance state — it's really just a formatting helper, grouped into
    // this class because it operates on the same PhaseMetrics data model.
    static void print_report(const PhaseMetrics& prefill, const PhaseMetrics& decode);

private:
    std::ofstream file_;  // the open CSV file handle (or a failed/closed stream if open() failed)
    std::mutex    mutex_; // serializes writes to file_ across any concurrent log() callers
};

}  // namespace avis
