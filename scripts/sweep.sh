#!/usr/bin/env bash
# Dataset generation: sweep static SM-clock windows across a prompt corpus.
#
# Produces one CSV (default dataset.csv) with two rows (prefill + decode) per
# (clock, prompt, repeat) cell — the raw training data for the ML policy.
#
# This script is the "offline data collection" half of AVIS's ML pipeline:
# it repeatedly invokes the built `avis` binary in --lock (static clock)
# mode across every combination of (clock window x prompt x repeat), each
# time appending two CSV rows (one for prefill, one for decode) describing
# exactly how much energy/time/temperature that specific combination cost.
# scripts/validate_dataset.py (a separate script) then cleans and validates
# the resulting CSV, and the cleaned output becomes the label-generation
# input for training a learned PolicyEngine (see docs/AVIS_DESIGN.md,
# section 14.2, "Offline Training Pipeline").
#
# Usage:
#   sudo ./scripts/sweep.sh <model.gguf> [prompts_file] [out_csv] [repeats]
#
# prompts_file: one user prompt per line (default: prompts.txt)
# Requires the avis binary at ./build/avis and clock-lock permission (sudo).
# (sudo is required because NVML's clock-lock calls need elevated
# privileges — see ClockGovernor's permission-probe logic in gpu_control.cpp.)

# set -e: exit immediately if any command fails (so a broken avis invocation
#         doesn't silently continue sweeping garbage data).
# set -u: treat any reference to an unset shell variable as an error, rather
#         than silently substituting an empty string (catches typos in
#         variable names).
# set -o pipefail: in a pipeline (a | b), the pipeline's exit status is the
#         first non-zero exit status among all commands in it, rather than
#         just the LAST command's status — so a failure inside the `printf
#         ... | "$BIN" ...` pipeline below is correctly detected even though
#         printf itself (the first stage) almost never fails.
set -euo pipefail

# "${1:?message}" — bash parameter expansion that reads positional argument
# $1 (the model path), but if it's unset/empty, prints "message" to stderr
# and exits the script immediately — this is a compact way to enforce a
# required argument with a helpful error in one line.
MODEL="${1:?usage: sweep.sh <model.gguf> [prompts_file] [out_csv] [repeats]}"
# "${2:-default}" — same parameter-expansion family, but for OPTIONAL
# arguments: use $2 if it was given, otherwise fall back to the default
# value shown. Applied to prompts_file, out_csv, and repeats below.
PROMPTS="${2:-prompts.txt}"
OUT="${3:-dataset.csv}"
REPEATS="${4:-3}"

BIN=./build/avis  # path to the compiled avis executable, relative to the repo root
# Fixed sampling/system-prompt settings used for every single sweep cell.
# These are NOT varied across the sweep (only the clock window, the user
# prompt, and the repeat index vary) — keeping them constant means any
# variation observed in the resulting energy/latency measurements can be
# attributed to the clock window and prompt, not to incidental sampling
# differences.
SYSTEM_PROMPT="You are a helpful assistant."
TEMPERATURE=0.7
TOP_P=0.9
TOP_K=40

# Clock windows to sweep (min:max MHz). Edit to match your GPU's supported
# range: nvidia-smi -q -d SUPPORTED_CLOCKS
# This is a bash array literal — each string element is one "min:max" clock
# window that will be passed to avis's --lock flag, one at a time, in the
# nested loop below. The default 8-window range (600-2200 MHz in 200 MHz
# steps) is a reasonable starting point for many consumer/workstation GPUs,
# but MUST be adjusted to the actual supported clock list for the specific
# GPU being swept — requesting an unsupported window will simply fail
# silently at the NVML level (avis logs a warning and runs unlocked; see
# ClockGovernor::set_clock_range in gpu_control.cpp), producing useless
# rows for that cell.
CLOCKS=(
    "600:800"
    "800:1000"
    "1000:1200"
    "1200:1400"
    "1400:1600"
    "1600:1800"
    "1800:2000"
    "2000:2200"
)

# [[ -x "$BIN" ]]: true if $BIN exists and is executable. Fail fast with a
# clear message rather than letting the first sweep iteration fail deep
# inside the nested loops below.
[[ -x "$BIN" ]]      || { echo "error: $BIN not built" >&2; exit 1; }
# [[ -f "$PROMPTS" ]]: true if the prompts file exists and is a regular file.
[[ -f "$PROMPTS" ]]  || { echo "error: prompts file $PROMPTS not found" >&2; exit 1; }

# grep -c . counts lines that contain at least one character — i.e. non-blank
# lines — giving the number of actual prompts in the file (blank lines are
# skipped both here and in the main loop below via the `[[ -z "$prompt" ]] &&
# continue` check).
total_prompts=$(grep -c . "$PROMPTS")
echo "Sweeping ${#CLOCKS[@]} clock windows x $total_prompts prompts x $REPEATS repeats -> $OUT"

prompt_idx=0
# `while IFS= read -r prompt; do ... done < "$PROMPTS"` is the standard,
# whitespace-preserving way to read a file line-by-line in bash:
#   IFS= disables word-splitting on the line's content, so leading/trailing
#     whitespace in a prompt is preserved rather than stripped.
#   -r disables backslash escape processing, so a prompt containing a
#     literal backslash isn't mangled.
#   the `< "$PROMPTS"` redirect at the very end feeds the file into this
#     whole while loop's stdin.
while IFS= read -r prompt; do
    [[ -z "$prompt" ]] && continue  # skip blank lines in the prompts file
    prompt_idx=$((prompt_idx + 1))  # 1-based index of this prompt, used in the CSV label below
    for clocks in "${CLOCKS[@]}"; do
        for rep in $(seq 1 "$REPEATS"); do
            # Build a unique, descriptive label for this exact
            # (clock, prompt, repeat) cell — e.g.
            # "sweep_c1200_1400_p3_r2" for the 1200-1400 MHz window, the
            # 3rd prompt in the file, repeat #2. ${clocks/:/_} is bash
            # parameter-expansion substring replacement: replaces the FIRST
            # ":" in $clocks with "_" (e.g. "1200:1400" -> "1200_1400"),
            # since ":" would otherwise be an awkward character in a label
            # used for both filenames and CSV values.
            label="sweep_c${clocks/:/_}_p${prompt_idx}_r${rep}"
            echo "--- $label"
            # avis is an interactive program (it reads system prompt, user
            # prompt, temperature, top_p, top_k from stdin via getline/cin
            # in that exact order — see main.cpp). This printf builds
            # exactly that expected input sequence and pipes it in, so the
            # whole sweep can run non-interactively/unattended.
            printf '%s\n%s\n%s\n%s\n%s\n' \
                "$SYSTEM_PROMPT" "$prompt" "$TEMPERATURE" "$TOP_P" "$TOP_K" \
            | "$BIN" "$MODEL" \
                --lock "$clocks" \
                --label "$label" \
                --csv "$OUT" \
                --n-predict 256 \
                --no-warmup \
            > /dev/null   # discard avis's streamed stdout (the generated text) — only the CSV rows matter for dataset generation
            sleep 2   # let the die cool between cells to decorrelate thermals
        done
    done
done < "$PROMPTS"

echo "Done. Validate with: python3 scripts/validate_dataset.py $OUT"
