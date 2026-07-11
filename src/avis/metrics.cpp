#include "metrics.hpp"

#include <chrono>   // std::chrono::system_clock for the wall-clock timestamp column
#include <cstdio>   // std::fprintf (warning) and std::printf (console report)
#include <iomanip>  // std::fixed, std::setprecision for formatted CSV numeric output
#include <sstream>  // (pulled in for completeness; formatting is done directly on file_)

namespace avis {

// Anonymous namespace: these helpers have internal linkage, used only
// within this translation unit.
namespace {
// The CSV column header, written exactly once per file (only when the file
// is freshly created — see the "fresh" logic in the constructor below). Kept
// as one named constant so the header and the row-writing code in log()
// below can be visually compared to make sure their column order/count
// matches (13 columns here, 13 fields written per row in log()).
constexpr const char* kCsvHeader =
    "timestamp_ms,label,phase,tokens,latency_ms,tokens_per_s,"
    "energy_j,joules_per_token,edp_j_s,applied_min_mhz,applied_max_mhz,"
    "sm_clock_mhz,gpu_temp_c\n";

// Returns the current wall-clock time as milliseconds since the Unix epoch —
// used as the first column of every CSV row so rows from different runs
// (and different processes, if multiple sweep instances ever ran
// concurrently) can be ordered and correlated.
uint64_t now_ms() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}
}  // namespace

MetricsLogger::MetricsLogger(const std::string& csv_path) {
    // Append so multiple runs accumulate into one dataset; write the header
    // only when creating the file. We first open the path read-only
    // (ifstream) just to check whether it already exists and has content —
    // "fresh" means either the file doesn't exist yet, or it exists but is
    // completely empty.
    std::ifstream probe(csv_path);
    // probe.good() is false if the file couldn't be opened at all (doesn't
    // exist, or a permissions problem — we can't yet distinguish, but either
    // way we'll try to open it for writing next and that call will tell us
    // definitively). probe.peek() reads the first character without
    // consuming it; if the file is empty, peek() returns eof() immediately.
    const bool fresh = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
    probe.close();  // done with the read-only probe handle before opening for writing

    // std::ios::app = append mode: every write goes to the end of the file,
    // and if the file doesn't exist yet, it is created.
    file_.open(csv_path, std::ios::app);
    if (!file_) {
        // Open failed — most likely a permissions issue or an invalid path.
        // We deliberately do NOT throw here: metrics logging is a
        // nice-to-have, not something that should abort an otherwise
        // successful inference run. Every subsequent log() call becomes a
        // silent no-op (guarded by `if (!file_)` there too), and the console
        // report (print_report, unaffected by this) still works.
        std::fprintf(stderr, "[avis][metrics] WARNING: cannot open %s, "
                             "metrics will only be printed\n", csv_path.c_str());
        return;
    }
    if (fresh) {
        // Only write the header row once, when this is a brand-new (or
        // previously-empty) file — appending the header again on every run
        // against an existing dataset file would produce a CSV with the
        // header repeated in the middle of the data, breaking any tool that
        // parses it assuming exactly one header row at the top.
        file_ << kCsvHeader;
    }
}

void MetricsLogger::log(const PhaseMetrics& m) {
    std::lock_guard<std::mutex> lock(mutex_);  // serialize against any concurrent log() call
    if (!file_) {
        // Constructor already warned once; every subsequent call is a
        // silent, cheap no-op rather than repeating the warning.
        return;
    }
    // Writes exactly one CSV row matching kCsvHeader's column order:
    //   timestamp_ms, label, phase, tokens, latency_ms, tokens_per_s,
    //   energy_j, joules_per_token, edp_j_s, applied_min_mhz,
    //   applied_max_mhz, sm_clock_mhz, gpu_temp_c
    // std::fixed + std::setprecision(N) control how many digits appear after
    // the decimal point for each floating-point field; setprecision persists
    // across subsequent << calls until changed again, so each floating field
    // below re-specifies its own precision explicitly rather than relying on
    // the previous field's setting.
    file_ << now_ms() << ',' << m.label << ',' << phase_name(m.phase) << ','
          << m.tokens << ','
          << std::fixed << std::setprecision(3) << m.latency_ms << ','
          << std::setprecision(2) << m.tokens_per_s() << ','
          << std::setprecision(4) << m.energy_j() << ','
          << std::setprecision(5) << m.joules_per_token() << ','
          << std::setprecision(5) << m.edp() << ','
          << m.applied_min_mhz << ',' << m.applied_max_mhz << ','
          << m.sm_clock_mhz << ',' << m.gpu_temp_c << '\n';
    // Flush immediately after every row so that if the process crashes or is
    // killed mid-run, all rows written so far are guaranteed to be on disk
    // rather than sitting in a buffered stream that never got flushed.
    file_.flush();
}

void MetricsLogger::print_report(const PhaseMetrics& prefill, const PhaseMetrics& decode) {
    // Combine both phases into whole-run totals for the summary printed to
    // the console after a measured generation.
    const double total_j  = prefill.energy_j() + decode.energy_j();
    const double total_s  = (prefill.latency_ms + decode.latency_ms) / 1000.0;  // ms -> s
    const double total_tok = prefill.tokens + decode.tokens;

    // Uses std::printf (not std::cout) purely for convenient printf-style
    // formatting (%u, %.1f, etc.) matching the rest of this codebase's
    // console-output style. \033[32m/\033[0m are ANSI codes for green text /
    // reset, matching main.cpp's color scheme.
    std::printf("\n\033[32m================ %s REPORT ================\033[0m\n",
                prefill.label.c_str());
    std::printf("  Prefill: %u tok in %.1f ms  (%.1f tok/s, %.3f J, %.5f J/tok)\n",
                prefill.tokens, prefill.latency_ms, prefill.tokens_per_s(),
                prefill.energy_j(), prefill.joules_per_token());
    std::printf("  Decode : %u tok in %.1f ms  (%.1f tok/s, %.3f J, %.5f J/tok)\n",
                decode.tokens, decode.latency_ms, decode.tokens_per_s(),
                decode.energy_j(), decode.joules_per_token());
    std::printf("  Total  : %.3f J over %.2f s  |  %.5f J/tok  |  EDP %.4f J*s\n",
                total_j, total_s,
                // Guard against dividing by zero if somehow both phases
                // produced zero tokens (e.g. immediate EOG on an empty
                // prompt edge case).
                total_tok > 0 ? total_j / total_tok : 0.0,
                total_j * total_s);  // whole-run EDP = total energy * total time
    std::printf("\033[32m==================================================\033[0m\n");
}

}  // namespace avis
