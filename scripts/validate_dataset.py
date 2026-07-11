#!/usr/bin/env python3
"""Dataset cleaning + statistical validation for AVIS sweep CSVs.

Stdlib-only (no pandas). Pipeline:
  1. Drop malformed rows (zero tokens, zero/negative energy or latency).
  2. Group by (clock window, phase); IQR-filter joules_per_token outliers.
  3. Report per-group mean / stddev / 95% CI / coefficient of variation.
  4. Flag groups that are statistically unusable (n < 3 or CV > 15%).
  5. Write the cleaned rows to <input>.clean.csv for the training pipeline.

Usage: python3 scripts/validate_dataset.py dataset.csv

This is the second stage of AVIS's offline ML pipeline (after
scripts/sweep.sh produces the raw CSV): it takes the raw, noisy measurement
data from many repeated runs and turns it into a clean, statistically sound
dataset that a later training step (not implemented here — see
docs/AVIS_DESIGN.md section 14.2) can use to fit a learned PolicyEngine.
Deliberately implemented with only the Python standard library (csv, math,
sys, collections) so it can run on any machine with a working Python 3
install, without requiring pandas/numpy to be installed first.
"""

import csv    # reading/writing the CSV files, dict-row style
import math   # sqrt for standard deviation / confidence interval calculations
import sys    # sys.argv for the command-line path argument, sys.exit for error exit codes
from collections import defaultdict  # groups[key].append(...) without a manual "if key not in groups" check


def iqr_filter(rows, key):
    """Keep rows whose `key` lies within [Q1 - 1.5*IQR, Q3 + 1.5*IQR].

    IQR = "interquartile range" outlier filtering: a standard, robust (does
    not assume a normal distribution) way to identify outliers using only
    the 1st and 3rd quartiles of the data, rather than the mean/stddev
    (which are themselves distorted by the very outliers we're trying to
    detect). `rows` is a list of dict-like row objects; `key` is the column
    name (e.g. "joules_per_token") to filter on. Returns a (kept, dropped)
    tuple of two row lists that together cover every input row exactly once.
    """
    if len(rows) < 4:
        # With fewer than 4 data points, quartile positions become
        # ambiguous/meaningless (see the index-based quartile computation
        # below) — skip filtering entirely and keep everything; the n<3
        # "UNUSABLE" flag in main() will already warn about groups this
        # small regardless.
        return rows, []
    # Sort just the numeric values for this key across all rows, so we can
    # find quartile positions by simple list indexing.
    vals = sorted(r[key] for r in rows)
    # A simple (not interpolated) quartile estimate: the value at the 25%
    # position is Q1, at the 75% position is Q3. Integer division (//)
    # rounds down to a valid list index.
    q1 = vals[len(vals) // 4]
    q3 = vals[(3 * len(vals)) // 4]
    iqr = q3 - q1  # the interquartile range: the spread of the "middle half" of the data
    # The classic Tukey fence: anything more than 1.5 IQRs beyond either
    # quartile is considered an outlier. This 1.5 multiplier is a widely-used
    # convention (not derived from this dataset specifically) that
    # corresponds to roughly the boundary a boxplot would draw its whiskers at.
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [r for r in rows if lo <= r[key] <= hi]
    dropped = [r for r in rows if not (lo <= r[key] <= hi)]
    return kept, dropped


def stats(values):
    """Compute (mean, sample stddev, 95% confidence interval half-width,
    coefficient of variation) for a list of numeric values.

    Returns a 4-tuple; every caller destructures it the same way:
    mean, sd, ci95, cv = stats(vals)
    """
    n = len(values)
    mean = sum(values) / n
    # Sample variance (dividing by n-1, "Bessel's correction") rather than
    # population variance (dividing by n) — appropriate here since `values`
    # is a SAMPLE of repeated measurements, not the entire population of
    # possible measurements. Guarded: if n == 1, there's no meaningful
    # variance to compute (a single point has no spread), so var is defined
    # as 0.0 in that case rather than dividing by zero.
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)  # standard deviation = sqrt(variance)
    # 95% confidence interval half-width for the mean, using the standard
    # normal approximation (1.96 is the z-score for a 95% two-tailed
    # interval) rather than a t-distribution — a reasonable simplification
    # for the group sizes (typically single/low double digits) this dataset
    # produces. If n == 1, the CI is undefined/infinite (a single
    # measurement gives no information about the mean's uncertainty).
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else float("inf")
    # Coefficient of variation: stddev expressed as a fraction of the mean,
    # letting us compare "how noisy" measurements are across groups whose
    # means are on very different scales (e.g. comparing noise in a
    # low-power idle-ish cell against a high-power boosted-clock cell).
    # If mean is exactly 0 (shouldn't happen for joules_per_token in
    # practice, but defensive), CV is defined as infinite rather than
    # dividing by zero.
    cv = sd / mean if mean else float("inf")
    return mean, sd, ci95, cv


def main(path):
    # csv.DictReader turns each row into a dict keyed by the header row's
    # column names — so r["tokens"], r["energy_j"], etc. below refer to the
    # exact same column names MetricsLogger writes in metrics.cpp's
    # kCsvHeader constant.
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        raw = list(reader)          # materialize all rows into memory (sweep datasets are small enough for this)
        fieldnames = reader.fieldnames  # remember the original column order, to preserve it in the cleaned output file

    rows, malformed = [], 0
    for r in raw:
        try:
            # DictReader gives every field back as a plain string; convert
            # the numeric columns we actually need to filter/analyze on into
            # real int/float values. Any field that's missing (KeyError,
            # e.g. an older CSV schema without a column this script expects)
            # or unparseable (ValueError, e.g. a corrupted/truncated row from
            # a crashed avis process) is caught below and the whole row is
            # discarded as malformed.
            r["tokens"] = int(r["tokens"])
            r["latency_ms"] = float(r["latency_ms"])
            r["energy_j"] = float(r["energy_j"])
            r["joules_per_token"] = float(r["joules_per_token"])
            r["tokens_per_s"] = float(r["tokens_per_s"])
        except (KeyError, ValueError):
            malformed += 1
            continue
        if r["tokens"] <= 0 or r["energy_j"] <= 0 or r["latency_ms"] <= 0:
            # A row with zero/negative tokens, energy, or latency describes
            # a degenerate measurement (e.g. a run that generated zero
            # tokens, or somehow measured zero energy) that would corrupt
            # the joules_per_token statistics below (either via a spurious
            # zero data point, or literally via a division by zero back when
            # this row was produced in metrics.cpp, which is itself guarded,
            # but the resulting 0.0 is still not usable data for training).
            malformed += 1
            continue
        if r["label"].endswith("_warmup"):
            continue  # warmup rows are cache/thermal noise by design
        rows.append(r)

    print(f"{path}: {len(raw)} rows, {malformed} malformed/degenerate dropped, "
          f"{len(rows)} usable")

    # Group by measurement cell: the applied clock window + phase.
    # Each (min_mhz, max_mhz, phase) triple represents one "cell" of the
    # sweep — e.g. all rows where the prefill phase ran with clocks locked
    # to 1200-1400 MHz. Multiple rows land in the same cell because
    # scripts/sweep.sh repeats each cell across multiple prompts and
    # multiple repeats per prompt (REPEATS variable), specifically so this
    # script has enough samples per cell to compute meaningful statistics.
    groups = defaultdict(list)
    for r in rows:
        key = (r["applied_min_mhz"], r["applied_max_mhz"], r["phase"])
        groups[key].append(r)

    clean, outliers = [], 0
    # Print a fixed-width table header; the format strings below
    # (e.g. {'clock window':>14}) right-align each column label to a fixed
    # width so the printed table stays aligned across all group rows.
    print(f"\n{'clock window':>14} {'phase':>8} {'n':>4} {'J/tok mean':>11} "
          f"{'sd':>9} {'95% CI':>9} {'CV%':>6}  status")
    # sorted(groups) iterates the group keys in a deterministic (sorted)
    # order, so the printed report and the resulting cleaned CSV both have a
    # stable, reproducible row order across repeated runs of this script on
    # the same input file.
    for key in sorted(groups):
        kept, dropped = iqr_filter(groups[key], "joules_per_token")
        outliers += len(dropped)
        clean.extend(kept)  # accumulate every surviving row across all groups into one final list

        vals = [r["joules_per_token"] for r in kept]
        mean, sd, ci, cv = stats(vals)
        status = "ok"
        if len(kept) < 3:
            # Too few samples to trust any statistic computed from them —
            # flag this cell as needing more sweep repeats before it can be
            # used for training.
            status = "UNUSABLE: n < 3, collect more repeats"
        elif cv > 0.15:
            # More than 15% relative variability suggests something other
            # than pure measurement noise is affecting this cell — commonly
            # thermal drift between repeats, or another process competing
            # for the GPU during the sweep.
            status = "NOISY: CV > 15%, check thermals/background load"
        # key[0]/key[1]/key[2] are the min_mhz/max_mhz/phase tuple elements;
        # formatted here as e.g. "1200-1400" for the clock-window column.
        print(f"{key[0]:>7}-{key[1]:<6} {key[2]:>8} {len(kept):>4} "
              f"{mean:>11.5f} {sd:>9.5f} {ci:>9.5f} {cv * 100:>6.1f}  {status}")

    # Derive the output filename by stripping the LAST extension off the
    # input path and appending ".clean.csv" — e.g. "dataset.csv" ->
    # "dataset.clean.csv". rsplit(".", 1) splits from the right, at most
    # once, so a path like "data/my.dataset.csv" correctly becomes
    # "data/my.dataset.clean.csv" rather than mangling the earlier dots.
    out_path = path.rsplit(".", 1)[0] + ".clean.csv"
    with open(out_path, "w", newline="") as f:
        # DictWriter with the ORIGINAL fieldnames (not just the numeric
        # subset we converted above) so the cleaned CSV keeps every column
        # the raw CSV had, in the same order — this cleaned file is meant to
        # be a drop-in, filtered replacement for the raw dataset, not a
        # reduced view of it.
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean)

    print(f"\n{outliers} outlier rows removed by IQR filter")
    print(f"cleaned dataset -> {out_path} ({len(clean)} rows)")


if __name__ == "__main__":
    # Require exactly one argument (the path to the raw CSV) — sys.argv[0]
    # is always the script's own path, so len(sys.argv) != 2 means the user
    # supplied zero or more-than-one additional arguments. In that case,
    # print this module's own docstring (which doubles as the usage message)
    # and exit with a non-zero status.
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
