# AVIS Inference — Energy-Aware LLM Runtime

**Comprehensive Design & Implementation Document**

Version 1.0 · July 2026 · Targets: Linux x86-64, NVIDIA GPU (NVML), llama.cpp

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Product Vision](#2-product-vision)
3. [Research Motivation](#3-research-motivation)
4. [Problem Statement](#4-problem-statement)
5. [First-Principles Explanation of AVIS](#5-first-principles-explanation-of-avis)
6. [Business Requirements](#6-business-requirements)
7. [Functional Requirements](#7-functional-requirements)
8. [Non-Functional Requirements](#8-non-functional-requirements)
9. [Research Objectives](#9-research-objectives)
10. [Mathematical Optimization Objective](#10-mathematical-optimization-objective)
11. [System Architecture](#11-system-architecture)
12. [Runtime Architecture](#12-runtime-architecture)
13. [Module-by-Module Design](#13-module-by-module-design)
    - [GPU Telemetry Layer](#131-gpu-telemetry-layer)
    - [Clock Governor](#132-clock-governor)
    - [Inference Pipeline](#133-inference-pipeline)
    - [Prefill vs Decode Optimization](#134-prefill-vs-decode-optimization)
14. [ML Policy Engine Design](#14-ml-policy-engine-design)
    - [Feature Engineering](#141-feature-engineering)
    - [Offline Training Pipeline](#142-offline-training-pipeline)
    - [Online Inference Pipeline](#143-online-inference-pipeline)
15. [Benchmarking Framework](#15-benchmarking-framework)
    - [Dataset Generation](#151-dataset-generation)
    - [Dataset Cleaning](#152-dataset-cleaning)
    - [Statistical Validation](#153-statistical-validation)
16. [Edge Cases](#16-edge-cases)
17. [Failure Recovery](#17-failure-recovery)
18. [Safety Requirements](#18-safety-requirements)
19. [Production Readiness](#19-production-readiness)
20. [C++ Architecture Guidelines](#20-c-architecture-guidelines)
    - [SOLID Principles](#201-solid-principles)
    - [RAII Usage](#202-raii-usage)
    - [Design Patterns](#203-design-patterns)
    - [Performance Guidelines](#204-performance-guidelines)
    - [Coding Standards](#205-coding-standards)
21. [Testing Strategy](#21-testing-strategy)
    - [Unit Tests](#211-unit-tests)
    - [Integration Tests](#212-integration-tests)
    - [Performance Tests](#213-performance-tests)
22. [Acceptance Criteria](#22-acceptance-criteria)
23. [Complete Claude Opus Implementation Instructions](#23-complete-claude-opus-implementation-instructions)

---

## 1. Executive Summary

AVIS Inference is an experimental **energy-aware LLM runtime** built on
llama.cpp. It dynamically adjusts NVIDIA GPU Streaming Multiprocessor (SM)
clock frequencies during inference via NVML to minimize **energy per generated
token (J/tok)** while satisfying a configurable latency target.

The core insight: LLM inference has two phases with opposite hardware
characteristics. **Prefill** is compute-bound — running the GPU fast finishes
sooner and amortizes static power ("race to idle"). **Decode** is
memory-bandwidth-bound — clocking the SMs beyond the bandwidth ceiling burns
watts without producing tokens faster. A one-size-fits-all clock is therefore
provably suboptimal; AVIS applies a per-phase, feedback-corrected clock policy.

The current implementation ships a **rule-based mock policy** behind a clean
`PolicyEngine` interface, plus the complete scaffolding a learned policy
needs: lock-free telemetry, live feature extraction, an RAII clock governor
with thermal protection, a per-phase metrics pipeline (J/tok, tok/s, EDP →
CSV), and a static-clock sweep mode that generates training datasets.

**Key results expected** (to be validated on target hardware): 15–35% energy
reduction in decode-heavy workloads at ≤5% throughput cost, based on published
GPU DVFS studies of memory-bound kernels.

---

## 2. Product Vision

> *Every token an LLM produces should cost the minimum physically necessary
> energy, without the user noticing any difference.*

AVIS aims to become the reference open runtime for **Green AI inference on
consumer and workstation GPUs**:

- **For researchers** — a reproducible testbed for energy/latency trade-off
  studies with built-in dataset generation and statistically validated
  benchmarking.
- **For operators** — a drop-in llama.cpp-compatible runtime that cuts the
  electricity and cooling bill of self-hosted inference under explicit,
  configurable SLOs (time-to-first-token, ms/token).
- **For the ecosystem** — a clean C++ interface (`PolicyEngine`) where any
  predictor — rules, gradient-boosted trees, small neural networks, RL agents
  — can be swapped in without touching the runtime.

Long-term roadmap: multi-GPU support, memory-clock co-optimization, batch-size
awareness, per-request SLO classes, and integration of the policy's decisions
into scheduler-level placement.

---

## 3. Research Motivation

1. **Inference now dominates AI energy.** Training is episodic; inference runs
   24/7. Data-center studies attribute 60–90% of an LLM's lifetime energy to
   serving, and single-GPU self-hosted deployments (the llama.cpp audience)
   have no fleet-level optimizer working for them.

2. **GPUs default to latency-greedy DVFS.** The driver's built-in governor
   boosts clocks whenever there is load, which is exactly wrong for
   memory-bound decode: measured SM utilization is high (the SMs are *busy
   waiting* on HBM/GDDR), so the driver keeps clocks pinned at boost while the
   extra frequency produces no additional tokens.

3. **The workload broadcasts its phase.** Unlike general GPU computing, LLM
   inference *tells us* when it is compute-bound (prefill: one large batched
   GEMM pass over the prompt) and when it is memory-bound (decode: one token
   per step, weight-streaming dominated). This side information is free and
   makes the control problem tractable.

4. **A learned policy can capture what rules cannot.** The optimal frequency
   depends on model size, quantization, prompt length, KV-cache depth,
   temperature, and the specific GPU's V/f curve. This is a low-dimensional,
   cheap-to-label regression problem — ideal for a small offline-trained model
   evaluated in microseconds on the CPU.

---

## 4. Problem Statement

Given:

- a llama.cpp inference workload (model `M`, prompt of `n_p` tokens,
  generation of `n_d` tokens),
- an NVIDIA GPU whose SM clock can be locked to a window `[f_min, f_max]` via
  NVML (`nvmlDeviceSetGpuLockedClocks`),
- a latency SLO: time-to-first-token budget `L_ttft` and per-token budget
  `L_tpot`,

**choose, at each control point during inference, the SM clock window that
minimizes total energy consumed per generated token, subject to the SLO and
to hardware safety constraints (temperature ≤ 85 °C).**

Constraints that make this hard in practice:

- Clock control requires elevated privileges and may be unavailable — the
  runtime must degrade gracefully, never crash.
- Telemetry must not perturb the measurement: the hot `llama_decode` loop can
  tolerate **zero** added locks or syscalls.
- The GPU's thermal state drifts during a run; a static offline answer becomes
  stale within seconds.
- A crashed process must never leave the GPU stuck at a locked clock.

---

## 5. First-Principles Explanation of AVIS

**Why does frequency scaling save energy at all?**

Dynamic CMOS power scales as `P_dyn ≈ α·C·V²·f`, and voltage must rise with
frequency (roughly linearly in the DVFS range), so `P_dyn ∝ f³` at the top of
the curve — while performance scales *at best* linearly with `f`. Meanwhile
static power `P_static` (leakage, VRAM refresh, fans, host) is constant per
unit time.

**Energy for a task = power × time.** Two opposite regimes emerge:

- **Compute-bound (prefill).** Runtime `t ≈ W/f` (work `W` cycles at
  frequency `f`). Energy
  `E(f) = (P_static + k·f³)·W/f = P_static·W/f + k·W·f²`.
  The static term *falls* with frequency; the dynamic term rises. The minimum
  sits at a moderately-high frequency, and because prefill is short, finishing
  fast (racing to idle) usually wins: **run prefill fast.**

- **Memory-bound (decode).** Each decode step must stream the model weights
  from VRAM; runtime is floored by `t_mem = bytes/BW` regardless of SM clock:
  `t(f) = max(t_mem, W/f)`. Once `f > W/t_mem` (the *bandwidth ceiling*),
  time stops improving but `P_dyn` keeps growing ∝ f³ —
  **every MHz above the ceiling is pure waste. Run decode at the knee.**

AVIS operationalizes exactly this: detect the phase (trivially known from the
pipeline structure), set a high window for prefill, set a low window for
decode, and use a measured ms/token feedback loop to find the knee at runtime
instead of trusting an offline number — because the knee moves with KV-cache
depth, quantization, temperature (leakage is thermal), and silicon lottery.

**Why a locked *window* `[f_min, f_max]` instead of a fixed clock?** The
driver still needs freedom to drop below the window at idle and to obey
power/thermal limiters inside it; a window states intent without fighting the
firmware.

---

## 6. Business Requirements

| ID | Requirement |
|----|-------------|
| BR-1 | Reduce electricity cost per generated token for self-hosted LLM deployments, with a measured, auditable J/token figure per run. |
| BR-2 | Never violate a user-configured latency SLO to save energy; the SLO is the constraint, energy is the objective. |
| BR-3 | Zero-crash operation on machines without clock privileges or without NVML — the product must remain a working llama.cpp runtime everywhere. |
| BR-4 | Produce a research-grade dataset (CSV) from normal operation, enabling the transition from rules to a learned policy without a separate instrumentation product. |
| BR-5 | Hardware must be provably protected: thermal runaway prevention independent of the optimization logic. |
| BR-6 | All results reproducible: same binary, same flags, statistically validated benchmark methodology. |

---

## 7. Functional Requirements

| ID | Requirement | Implementation |
|----|-------------|----------------|
| FR-1 | Phase-aware clock scaling: independent clock decisions for prefill and decode. | `InferencePipeline::run()` queries the policy before each phase. |
| FR-2 | On-the-fly re-planning during decode as features drift. | Re-extraction + re-query every `policy_interval_tokens` (default 16). |
| FR-3 | Background GPU telemetry: power, temperature, VRAM, SM/mem clocks, utilization. | `PowerTelemetry`, detached thread, 10 ms default period. |
| FR-4 | Lock-free cross-thread telemetry sharing. | Single-writer `std::atomic` slots, relaxed loads on the reader. |
| FR-5 | Live feature extraction: model size, prompt length, KV usage/capacity, temperature, power, measured ms/token EMA. | `RuntimeFeatures`, assembled in `InferencePipeline::extract_features()`. |
| FR-6 | Extensible policy interface. | `PolicyEngine::get_optimal_clock(const RuntimeFeatures&, const LatencyTarget&)`. |
| FR-7 | Mock rule-based predictor (prefill ≈1200–1400 MHz; decode lower, bounded by memory behavior). | `RuleBasedPolicy` with feedback bias. |
| FR-8 | RAII clock management: clocks always released on destruction/exception. | `ClockGovernor` destructor + `release()`; SIGINT/SIGTERM best-effort reset. |
| FR-9 | Graceful `NVML_ERROR_NO_PERMISSION` fallback with a clear warning. | Constructor probe via `nvmlDeviceResetGpuLockedClocks`; governor becomes a no-op. |
| FR-10 | Thermal emergency: ≥85 °C forces base clocks asynchronously, overriding the policy. | Telemetry thread → `ClockGovernor::emergency_throttle()`; re-arm at ≤75 °C. |
| FR-11 | Metrics: J/token, tok/s, EDP per phase, logged to CSV. | `PhaseMetrics` + `MetricsLogger`. |
| FR-12 | Static-lock sweep mode for dataset generation. | `--lock min:max --label <cell>` CLI flags; `FixedClockPolicy` replaces the adaptive policy (so the CSV records true applied clocks); thermal protection retained. |
| FR-13 | Configurable SLO and generation limits from the CLI. | `--ttft`, `--tpot`, `--n-predict`, `--ctx`, `--csv`, `--no-warmup`. |

---

## 8. Non-Functional Requirements

| ID | Category | Requirement |
|----|----------|-------------|
| NFR-1 | Performance | Telemetry adds < 0.5% overhead to decode throughput; zero locks/syscalls added to the token loop. |
| NFR-2 | Performance | Policy + governor control path ≤ 1 ms per invocation, invoked at most once per 16 tokens. |
| NFR-3 | Reliability | No crash under: missing NVML, no permission, hot-unplugged telemetry values, empty prompt, context overflow. |
| NFR-4 | Safety | Thermal response latency ≤ 2 telemetry periods (≤ 20 ms at default settings). |
| NFR-5 | Portability | Linux x86-64 primary; code is standard C++17, NVML + llama.cpp are the only platform dependencies. |
| NFR-6 | Observability | Every clock change and every thermal event logged to stderr with reason strings; every phase logged to CSV. |
| NFR-7 | Maintainability | Each module compiles independently; pure-logic modules (policy, metrics) build and test without GPU/llama.cpp. |
| NFR-8 | Accuracy | Energy integration error < 2% versus an external power meter over ≥10 s windows (left-rectangle integration at 10 ms sampling). |

---

## 9. Research Objectives

1. **RO-1** — Quantify the decode-phase bandwidth ceiling across model sizes
   (1B–70B) and quantizations (Q4–F16) on consumer GPUs, as a function of
   KV-cache depth.
2. **RO-2** — Measure the energy/latency Pareto frontier per (model, GPU,
   phase) cell and identify where the rule-based policy sits relative to it.
3. **RO-3** — Train a supervised regressor `f* = g(features)` on the sweep
   dataset and demonstrate it dominates the rule-based policy on unseen
   prompts (lower J/tok at equal SLO compliance).
4. **RO-4** — Characterize thermal coupling: how much energy headroom does
   proactive derating (soft-derate at 80 °C) buy versus reactive emergency
   throttling at 85 °C?
5. **RO-5** — Validate that phase-split control beats any single static clock
   (the current benchmark baseline) with p < 0.05 across ≥ 30 runs.

---

## 10. Mathematical Optimization Objective

**Decision variable.** At control step `k`, an SM clock window
`u_k = [f_min, f_max] ⊂ [F_floor, F_ceiling]`.

**Primary objective** — minimize energy per token over a run:

```
minimize   E_total / N  =  ( ∫₀ᵀ P(t) dt ) / N
subject to TTFT ≤ L_ttft
           TPOT_ema(k) ≤ L_tpot        ∀k in decode
           temp(t) ≤ 85 °C             ∀t   (hard, overrides everything)
```

where `N = n_prefill + n_decode` tokens, `P(t)` is board power from NVML.

**Phase decomposition.** Model runtime per phase as

```
prefill:  t_p(f) ≈ W_p / f                     (compute-bound)
decode :  t_d(f) ≈ max( B/BW ,  W_d / f )      (memory floor B/BW)
power  :  P(f)   ≈ P_s + a·f + b·f³            (leakage + toggle + V²f term)
```

Substituting gives the per-phase energy `E(f) = P(f)·t(f)` whose minimizer is:

- prefill: `f*_p = argmin ( P_s·W_p/f + a·W_p + b·W_p·f² )` →
  `f*_p = (P_s / 2b)^(1/3)` — a *high* interior optimum, clipped by `L_ttft`
  from below and thermal derate from above.
- decode: `E(f)` is flat-bottomed at the **knee** `f_knee = W_d·BW/B`; for
  `f > f_knee`, `dE/df = t_mem·(a + 3b·f²) > 0` strictly — the optimum is the
  smallest `f ≥ f_knee` that satisfies `L_tpot`.

**Feedback form used online.** Since `W_d`, `B`, `BW` are unknown and drift,
the runtime solves the decode case by measured feedback:

```
bias_{k+1} = bias_k + Δ·𝟙[ema > L_tpot] − Δ·𝟙[ema < ρ·L_tpot ∧ bias_k ≥ Δ]
u_k = [f_dec_min + bias_k , f_dec_max + bias_k]
```

with step `Δ = 100 MHz`, headroom ratio `ρ = 0.8` — a bounded integrator that
converges to the knee-plus-SLO point and is trivially stable (monotone,
saturating).

**Secondary metric** — Energy-Delay Product, reported per phase and total:

```
EDP = E · T        [J·s]
```

EDP penalizes both wasted energy and wasted time symmetrically; a policy that
merely under-clocks (saving J while blowing latency) does not get credit.

---

## 11. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                              main()                                 │
│   CLI parsing · component wiring · run orchestration · teardown     │
└───────┬───────────────────────────────────────────────┬─────────────┘
        │ owns (shared_ptr)                              │ owns
        ▼                                                ▼
┌──────────────────┐   thermal    ┌──────────────────┐  ┌────────────┐
│  PowerTelemetry  │─ override ──▶│  ClockGovernor   │  │MetricsLogger│
│ (detached thread)│              │ (RAII NVML lock) │  │  (CSV sink) │
└────────┬─────────┘              └────────▲─────────┘  └──────▲─────┘
         │ atomics (lock-free)             │ mutexed set calls │
         ▼                                 │                   │
┌─────────────────────────────────────────┴───────────────────┴──────┐
│                        InferencePipeline                            │
│  extract_features() → PolicyEngine::get_optimal_clock() → apply    │
│  prefill (1 batched llama_decode) · decode (token loop, re-plan/N)  │
└────────────────────────────┬────────────────────────────────────────┘
                             ▼
                      llama.cpp (llama_decode, sampler chain)
                             ▼
                     NVML  ◀──── NvmlSession (RAII init/shutdown)
```

Dependency rule: modules depend **downward only** (pipeline → policy/telemetry/
governor → NVML session). `PolicyEngine` has zero dependencies — it is pure
logic, testable anywhere.

---

## 12. Runtime Architecture

**Threads.**

| Thread | Runs | Cadence | Shared state it writes |
|---|---|---|---|
| Main / inference | `InferencePipeline::run`, llama.cpp kernels | continuous | none shared |
| Telemetry (detached) | NVML polling, energy integration, thermal watchdog | every 10 ms | atomic telemetry slots, energy counter |

**Cross-thread interactions (complete list).**

1. *Telemetry → pipeline:* relaxed atomic loads of independent scalars
   (`snapshot()`, `energy_nj()`). Single-writer/multi-reader; no ordering
   between fields is required because each is an independent sample.
2. *Pipeline → governor:* `set_clock_range()` under the governor's mutex, at
   phase boundaries and every N tokens — never per token.
3. *Telemetry → governor:* `emergency_throttle()` / `clear_thermal_override()`
   under the same mutex. The `thermal_override_` atomic is re-checked *inside*
   the critical section, so an emergency that wins the lock can never be
   overwritten by a queued policy decision.
4. *Shutdown:* `PowerTelemetry::stop()` flips a stop flag and waits (bounded
   2 s) on an `exited` latch → then `ClockGovernor::release()` resets clocks →
   then the last `NvmlSession` reference drops and `nvmlShutdown()` runs.
   The detached thread co-owns (via `shared_ptr`) its state block, the NVML
   session, and the governor, so no teardown order can leave it with dangling
   pointers.

**Lifecycle of one generation.**

```
run(prompt) ─┬─ energy_start = telemetry.energy_nj()
             ├─ PREFILL: features(phase=Prefill) → policy → governor
             │           llama_decode(batch of n_prompt) → PhaseMetrics → CSV
             ├─ DECODE : features(phase=Decode) → policy → governor
             │   loop:  sample → detokenize → llama_decode(1 token)
             │          update ms/token EMA
             │          every 16 tokens: fresh features → policy → governor
             │          (thermal emergency may intervene at ANY time,
             │           asynchronously, from the telemetry thread)
             └─ PhaseMetrics(decode) → CSV → RunResult
```

---

## 13. Module-by-Module Design

### 13.1 GPU Telemetry Layer

Files: `src/avis/telemetry.hpp`, `src/avis/telemetry.cpp`

**Responsibilities:** poll NVML (power, temp, SM/mem clocks, VRAM,
utilization); integrate energy; supervise temperature; publish everything
lock-free.

**Design decisions.**

- *Single-writer atomics.* The poll thread is the only writer of every slot,
  so plain `store(relaxed)` / `load(relaxed)` is sufficient and wait-free.
  There are no read-modify-write races by construction.
- *Energy integration on the writer side.* `E += P·Δt` accumulated as
  nanojoules in `atomic<uint64_t>` (mW × µs = nJ; ~580 GPU-years of headroom).
  Readers measure any window by diffing the counter — the integral is exact
  with respect to sampling, and no reader-side math can tear.
- *Detached thread + shared ownership.* The thread lambda copies a
  `shared_ptr<State>`; `State` co-owns the `NvmlSession` and `ClockGovernor`.
  This makes the *detached* requirement safe: nothing the thread dereferences
  can be freed while it runs. `stop()` provides deterministic shutdown for
  the normal path (stop flag + bounded wait on `exited`).
- *Failed reads keep the last value.* A transient NVML error must not publish
  a zero spike into the policy's features; temperature specifically gates the
  thermal logic on a successful read (a failed read must neither trip nor
  clear the override).
- *Thermal watchdog lives here*, not in the pipeline, so protection holds even
  when the inference thread is wedged inside a multi-second `llama_decode`.

**Default period:** 10 ms — 100 Hz sampling. NVML calls cost ~0.1–0.5 ms
each; five calls per period is < 25% of one CPU core and, critically, zero
GPU-side cost.

### 13.2 Clock Governor

Files: `src/avis/gpu_control.hpp`, `src/avis/gpu_control.cpp`

**Responsibilities:** own the SM clock lock as a resource; apply policy
windows; enforce the thermal override; guarantee release.

**Design decisions.**

- *RAII.* Construction probes permission; destruction always calls
  `nvmlDeviceResetGpuLockedClocks`. Any exit path that unwinds the stack
  (exceptions included) releases the hardware. `release()` is idempotent
  (guarded by `locked_.exchange(false)`).
- *Permission probe without side effects.* `ResetGpuLockedClocks` needs the
  same privilege as `Set...` but changes nothing when no lock is held. On
  `NVML_ERROR_NO_PERMISSION` the governor logs one clear warning and becomes
  a permanent no-op: **unoptimized inference, never a crash** (FR-9).
- *Thermal override protocol.* `emergency_throttle()` CASes
  `thermal_override_` false→true (so repeated triggers are cheap), then under
  the mutex drops clocks to `[0, base]`. `set_clock_range()` re-checks the
  flag *inside* the mutex — the interleaving “policy thread queued behind an
  emergency” is handled correctly. Hysteresis: trip at 85 °C, re-arm at 75 °C,
  preventing oscillation at the boundary.
- *Signal path.* SIGINT/SIGTERM handlers perform a best-effort reset and
  re-raise. NVML is not async-signal-safe; this is a documented, deliberate
  trade-off (a stuck clock lock across process death is the worse failure).
  SIGKILL/SIGSEGV cannot be fully covered — see [Failure Recovery](#17-failure-recovery).

### 13.3 Inference Pipeline

Files: `src/avis/pipeline.hpp`, `src/avis/pipeline.cpp`

**Responsibilities:** run prefill and decode; extract features; invoke the
policy; measure per-phase latency/energy; stream output; produce metrics.

**Design decisions.**

- *Phase boundaries are control points.* Clock decisions happen before
  prefill, before decode, and every `policy_interval_tokens` inside decode.
  The NVML set call (~0.1–0.5 ms) at N=16 with ~30 ms/token amortizes to
  < 0.1% overhead (NFR-2).
- *KV-cache features are self-tracked* (`n_past` / `n_ctx`) rather than read
  through llama.cpp KV-API calls — exact, thread-local, and immune to the
  llama.cpp memory-API churn.
- *EMA feedback:* `ema = 0.9·ema + 0.1·sample` (~10-token horizon): reactive
  enough for the integrator, smooth enough to ignore single-token jitter
  (e.g. a page of tokens containing a flush stall).
- *RAII guards* (`BatchGuard`, `SamplerGuard`) make every throw path leak-free.
- *Null-tolerant:* governor/telemetry/policy may each be `nullptr`; the
  pipeline then runs plain inference with zeroed energy metrics (BR-3).

### 13.4 Prefill vs Decode Optimization

| | Prefill | Decode |
|---|---|---|
| Bound by | SM compute (large batched GEMM) | VRAM bandwidth (weight streaming) |
| Runtime vs `f` | ≈ 1/f | flat above the knee `f_knee` |
| Optimal strategy | race-to-idle: high window | smallest `f ≥ f_knee` meeting SLO |
| Policy output (mock) | 1200–1400 MHz (soft-derated −200 MHz at ≥80 °C) | 800–1100 MHz + feedback bias (cap 1600 MHz) |
| Control points | once (single llama_decode call) | every 16 tokens |
| Extra rules | long prompts + hot die → derate | KV util > 0.75 → +100 MHz (attention streams grow) |

**Note for your hardware:** the default windows encode the ~1200–1400 MHz
class from the original requirement. Your captured logs show SM clocks up to
2880 MHz, so on that card scale `RuleBasedPolicy::Config` accordingly (e.g.
prefill 2400–2700, decode 1500–1900, ceiling 2400) after a sweep confirms the
knee. The config struct exists precisely so these are data, not code.

---

## 14. ML Policy Engine Design

### 14.1 Feature Engineering

Features available at every control point (all cheap: bookkeeping + relaxed
atomic loads):

| Feature | Source | Rationale |
|---|---|---|
| `phase` | pipeline structure | the single most predictive bit (see §5) |
| `model_bytes` | `llama_model_size()` | proxy for bytes streamed per decode step (sets the knee) |
| `prompt_tokens` | tokenizer | prefill work `W_p`; also correlates with attention cost later |
| `kv_used_cells`, `kv_capacity` | self-tracked `n_past`, `n_ctx` | attention memory traffic grows with depth; shifts the knee upward |
| `vram_used_mb`, `vram_total_mb` | telemetry | headroom / eviction risk; sanity feature |
| `gpu_temp_c` | telemetry | leakage rises with temp; also predicts imminent derate |
| `power_w` | telemetry | current operating point on the P(f) curve |
| `sm_clock_mhz` | telemetry | what the hardware actually did with the last window |
| `ema_ms_per_token` | pipeline measurement | closed-loop error signal against `L_tpot` |

Derived features for the learned model: `kv_utilization`,
`bytes_per_token ≈ model_bytes + kv_bytes(depth)`, `slo_slack =
(L_tpot − ema)/L_tpot`, clock-normalized power `power_w / sm_clock_mhz`.

**Label** (offline): for each sweep cell, the frequency window minimizing
measured `joules_per_token` subject to the phase latency constraint —
directly computable from the cleaned dataset.

### 14.2 Offline Training Pipeline

```
prompts.txt ──▶ scripts/sweep.sh ──▶ dataset.csv
                 (× clock windows        │
                  × prompts × repeats)   ▼
                          scripts/validate_dataset.py
                                         │  (clean + stats gate)
                                         ▼
                                 dataset.clean.csv
                                         │
                                         ▼
                    label extraction: per (features-bucket, phase),
                    f* = argmin J/tok s.t. latency ≤ SLO
                                         │
                                         ▼
                 train regressor (GBT / ridge / tiny MLP, scikit-learn)
                                         │
                                         ▼
              export: pure-C++ evaluable form (tree dump / weight header)
                                         │
                                         ▼
            class LearnedPolicy final : public PolicyEngine { ... }
```

Guidelines: hold out entire *prompts* (not rows) for validation; stratify by
prompt length; require the statistical gate from §15.3 before training;
version the dataset (`git lfs` or DVC) alongside the exported model.

### 14.3 Online Inference Pipeline

The learned policy replaces `RuleBasedPolicy` behind the same interface:

```cpp
auto policy = std::make_shared<avis::LearnedPolicy>("policy_weights.bin");
```

Runtime requirements it inherits: evaluation on the CPU in ≤ 100 µs (a
16-leaf GBT or 2-layer MLP over ~10 features is ~1 µs); **no allocation** in
`get_optimal_clock`; output clamped by the pipeline/governor to device limits;
thermal override always supersedes it (the governor enforces this — the policy
cannot bypass it even if wrong).

Recommended hybrid: keep the rule-based feedback integrator as a *safety
envelope* around the learned prediction (learned value clamped to ±2 steps of
the integrator's current window), so a bad model prediction cannot blow the
SLO for more than one control interval.

---

## 15. Benchmarking Framework

### 15.1 Dataset Generation

`scripts/sweep.sh` — full factorial sweep:

- **Cells:** clock windows (default 8 windows, 600→2200 MHz — edit to the
  device's supported list from `nvidia-smi -q -d SUPPORTED_CLOCKS`) ×
  prompts (`prompts.txt`, one per line) × repeats (default 3).
- Each cell runs `avis --lock min:max --label sweep_c<clk>_p<idx>_r<rep>
  --no-warmup --n-predict 256`, appending two rows (prefill, decode) per run
  to a shared CSV.
- 2 s cool-down between cells decorrelates thermal state across measurements.
- The CSV schema (one row per phase):
  `timestamp_ms,label,phase,tokens,latency_ms,tokens_per_s,energy_j,
  joules_per_token,edp_j_s,applied_min_mhz,applied_max_mhz,sm_clock_mhz,
  gpu_temp_c` — `sm_clock_mhz` is the *measured* end-of-phase clock, letting
  cleaning detect cells where the driver refused/limited the requested lock.

### 15.2 Dataset Cleaning

`scripts/validate_dataset.py` (stdlib-only):

1. Drop malformed/degenerate rows (unparseable, `tokens ≤ 0`,
   `energy ≤ 0`, `latency ≤ 0`).
2. Drop `*_warmup` rows — first-run cache population and cold-clock ramp are
   noise by design.
3. Per cell (applied window × phase), **IQR outlier filter** on
   `joules_per_token` (keep within `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`).
4. Emit `dataset.clean.csv` for the training pipeline.

### 15.3 Statistical Validation

Per-cell report: `n`, mean, sample stddev, 95% CI (`1.96·s/√n`), coefficient
of variation. **Gates:**

- `n < 3` → cell flagged UNUSABLE (collect more repeats).
- `CV > 15%` → cell flagged NOISY (check background GPU load, thermals,
  whether the driver honored the lock via the `sm_clock_mhz` column).

For headline claims (e.g. “AVIS beats best-static by X%”): ≥ 30 paired runs,
Welch's t-test on J/tok, report p-value and effect size, and publish the
exact binary hash + flags. Never compare across different `n_predict` or
prompt sets — EDP and J/tok are workload-relative.

---

## 16. Edge Cases

| # | Case | Handling |
|---|---|---|
| 1 | No NVML / no NVIDIA GPU | `NvmlSession` ctor throws → caught in `main` → runtime continues with null governor/telemetry; energy columns read 0. |
| 2 | No clock permission (no sudo) | Governor probe catches `NVML_ERROR_NO_PERMISSION`, warns once, becomes no-op (FR-9). |
| 3 | Permission lost mid-run (driver policy change) | `set_clock_range` sees `NO_PERMISSION`, disables itself, warns; inference continues. |
| 4 | Empty prompt | `run()` throws `std::runtime_error("empty prompt")` before touching the GPU. |
| 5 | Prompt ≥ context window | Explicit check throws before prefill; tokenizer failure (negative return) also caught in `main`. |
| 6 | Decode fills the context | Loop condition `n_past < n_ctx_` stops generation cleanly. |
| 7 | EOG on the first sampled token | Zero decode tokens; metrics guard all divisions (`tokens_per_s`, `joules_per_token` return 0). |
| 8 | Transient NVML read failure | Last published value retained; temperature logic gated on read success so a failed read can neither trip nor clear the thermal override. |
| 9 | Temp oscillating near 85 °C | Hysteresis: trip ≥85, re-arm ≤75 — no flapping. |
| 10 | Policy requests clocks above device max | Clamped by the governor against `nvmlDeviceGetMaxClockInfo`. |
| 11 | `--lock` on a box without permission | Warns, runs unlocked (label preserved so the dataset row is identifiable and excludable). |
| 12 | CSV not writable | `MetricsLogger` warns, keeps console reporting, run proceeds. |
| 13 | Telemetry thread stuck in an NVML call at shutdown | `stop()` waits max 2 s then proceeds; the thread owns its state via `shared_ptr`, so it can never touch freed memory. |
| 14 | KV capacity zero (defensive) | `kv_utilization()` returns 0 instead of dividing by zero (unit-tested). |

---

## 17. Failure Recovery

- **Exception anywhere in the run** → stack unwinding frees the batch and
  sampler (RAII guards), `main` catches, telemetry stops, governor destructor
  resets clocks, NVML shuts down. Exit code 1.
- **SIGINT / SIGTERM** → handler resets clocks (best-effort, documented
  async-signal-safety trade-off), restores the default handler, re-raises.
- **SIGKILL / SEGV / power loss** → no user-space handler can run. Mitigation
  ladder: (1) locked clocks do *not* survive driver reload or reboot; (2) run
  under a supervisor that executes `nvidia-smi -rgc` (reset GPU clocks) on
  abnormal exit; (3) with persistence mode off, the driver drops the lock when
  the last client disconnects. Document `nvidia-smi -rgc` as the operator's
  universal recovery command.
- **Thermal emergency during a run** → clocks drop to base asynchronously;
  inference *continues* (slower); the event is visible in stderr and in the
  CSV (`sm_clock_mhz` at phase end); policy raises are refused until re-arm.
- **NVML degrades mid-run** (e.g. driver crash) → all reads fail → last
  values persist, energy stops accumulating (visible as a flat counter),
  set-calls log errors; the inference path itself has no NVML dependency and
  completes.

---

## 18. Safety Requirements

| ID | Requirement | Enforcement |
|---|---|---|
| SR-1 | GPU temperature must never be driven past 85 °C by AVIS's own clock raises. | Independent watchdog on the telemetry thread; response ≤ 2 poll periods; overrides all policy decisions at the governor level. |
| SR-2 | Thermal protection must not depend on the policy being correct or the inference thread being responsive. | Watchdog runs on its own thread; governor refuses raises while overridden. |
| SR-3 | Clock locks must be released on every process exit path that can run code. | RAII destructor + idempotent `release()` + signal handlers; operator runbook covers SIGKILL (`nvidia-smi -rgc`). |
| SR-4 | Never request clocks outside the device's supported range. | Governor clamps against queried max; window arithmetic caps at the policy ceiling. |
| SR-5 | The system must never *require* elevated privileges to function as an inference runtime. | Permission failure degrades to observation-only mode. |
| SR-6 | Hysteresis on all bang-bang controls (thermal trip/re-arm at 85/75 °C) to prevent actuator flapping. | Encoded in governor constants, configurable at construction. |

---

## 19. Production Readiness

**Build (on the Linux target):**

```bash
# 1. llama.cpp (once)
cd llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build -j && cd ..
# 2. AVIS
cmake -B build && cmake --build build -j
# 3. Unit tests (no GPU needed — also runs in CI)
cmake -B build -DAVIS_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build
```

**Run:**

```bash
sudo ./build/avis models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --tpot 50 --ttft 2000
# dataset sweep:
sudo ./scripts/sweep.sh models/model.gguf prompts.txt dataset.csv 3
python3 scripts/validate_dataset.py dataset.csv
```

**Readiness checklist:**

- [x] Graceful degradation matrix (no GPU / no permission / mid-run loss)
- [x] Deterministic teardown order (telemetry → governor → NVML)
- [x] Structured CSV metrics with schema documented
- [x] stderr event log with reasons for every actuation
- [x] Unit tests for all pure logic; CI-runnable without hardware
- [x] `-Wall -Wextra` clean target
- [ ] Soak test: 24 h continuous generation without clock-lock leak or
      counter overflow (procedure in §21.3)
- [ ] External power-meter cross-validation of the energy integrator (NFR-8)
- [ ] Package as systemd service with `ExecStopPost=nvidia-smi -rgc`

---

## 20. C++ Architecture Guidelines

### 20.1 SOLID Principles

- **S** — one reason to change per class: `PowerTelemetry` measures,
  `ClockGovernor` actuates, `PolicyEngine` decides, `InferencePipeline`
  orchestrates, `MetricsLogger` records. No class does two of these.
- **O** — new policies extend `PolicyEngine`; the runtime is closed against
  modification (swap `RuleBasedPolicy` → `LearnedPolicy` without touching the
  pipeline).
- **L** — any `PolicyEngine` implementation is substitutable: the contract
  (pure function of features → window, no blocking, no allocation, may keep
  internal state) is documented on the interface.
- **I** — the pipeline consumes the *narrow* `PolicyEngine` interface (one
  method), not policy internals; telemetry consumers get `snapshot()` /
  `energy_nj()`, not NVML.
- **D** — `InferencePipeline` depends on abstractions (`shared_ptr<PolicyEngine>`,
  nullable telemetry/governor), injected in `main` — the only place that knows
  concrete types.

### 20.2 RAII Usage

Every resource has exactly one owning type: `NvmlSession` (NVML lifetime),
`ClockGovernor` (clock lock), `BatchGuard` (`llama_batch`), `SamplerGuard`
(sampler chain), `unique_ptr<llama_context, &llama_free>` (context),
`ofstream` (CSV handle). Consequences: no `goto cleanup`, no leak on any
throw path, and the *hardware* invariant (“clocks unlocked at exit”) is
encoded in a destructor rather than in programmer discipline.

### 20.3 Design Patterns

| Pattern | Where | Why |
|---|---|---|
| Strategy | `PolicyEngine` / `RuleBasedPolicy` / future `LearnedPolicy` | swap decision logic at runtime |
| Observer (poll-based) | telemetry slots → pipeline reads | decouple measurement from consumption without callbacks into the hot loop |
| Guard / Scoped Resource | all RAII types above | exception safety |
| Facade | `InferencePipeline` over llama.cpp details | one entry point per generation |
| Null Object (via nullable deps) | absent governor/telemetry/policy | degradation without branching complexity at call sites |
| Shared-state worker | `PowerTelemetry::State` + detached thread | lifetime-safe detachment |

### 20.4 Performance Guidelines

1. The token loop may contain: sampling, detokenization, `llama_decode`, EMA
   arithmetic, and (every N tokens) one policy call. Nothing else. No locks,
   no I/O other than stdout streaming, no allocation (the piece buffer is
   stack-based).
2. Atomics: relaxed ordering wherever the value is an independent sample;
   acquire/release only for the `exited` handshake. Never seq_cst by default.
3. NVML set calls are ~0.1–0.5 ms → budget them: once per phase + once per 16
   tokens ⇒ <0.1% of decode time.
4. Telemetry period 10 ms balances integration accuracy (NFR-8) against CPU
   cost; do not go below 5 ms without checking NVML call latency on the
   target driver.
5. Prefer `uint64_t` fixed-point (nJ) over `atomic<double>` for accumulators —
   portable lock-freedom and no FP-addition non-associativity across threads.

### 20.5 Coding Standards

- C++17, `-Wall -Wextra`, no compiler extensions (`CMAKE_CXX_EXTENSIONS OFF`).
- `snake_case` functions/variables, `PascalCase` types, trailing `_` members,
  `k`-prefixed constants.
- No `using namespace std;`. Headers are self-sufficient (IWYU).
- Comments state *invariants and constraints* (why relaxed is safe, why a
  check is inside the mutex), not narration of the next line.
- Errors: exceptions for unrecoverable construction/run failures; `bool` +
  stderr warning for degradable operations (clock set, CSV open).
- All cross-thread data is `std::atomic` or mutex-protected — no “benign
  races” anywhere, ever (they are UB in C++).

---

## 21. Testing Strategy

### 21.1 Unit Tests

`tests/test_policy.cpp` — builds without GPU/NVML/llama.cpp
(`-DAVIS_BUILD_TESTS=ON`, runs under `ctest`, CI-safe):

| Test | Verifies |
|---|---|
| `test_prefill_window` | prefill returns the 1200–1400 MHz compute window |
| `test_prefill_thermal_derate` | ≥80 °C derates max by 200 MHz, window stays well-formed |
| `test_decode_baseline` | cold decode starts at the 800–1100 MHz memory-bound baseline |
| `test_decode_feedback_steps_up_and_caps` | sustained SLO misses grow bias stepwise and saturate at the 1600 MHz ceiling |
| `test_decode_feedback_steps_back_down` | headroom (<80% of budget) releases bias one step at a time, floors at baseline |
| `test_decode_deep_kv_bump` | KV utilization >0.75 bumps max one step |
| `test_kv_utilization_zero_capacity` | division-by-zero guard |
| `test_phase_metrics_math` | nJ→J, tok/s, J/tok, EDP formulas + zero-guards |

To add next: `MetricsLogger` CSV golden-file test; a `FakeGovernor` to unit
test the thermal-override-wins interleaving deterministically.

### 21.2 Integration Tests

Require the Linux target with GPU (manual/nightly, not CI):

1. **Permission matrix:** run as root and as non-root; assert the non-root
   run prints the fallback warning, completes, and writes zero-clock CSV rows.
2. **Clock actuation:** run with `--lock 800:1000`; assert the CSV
   `sm_clock_mhz` lands in [700, 1100] (driver tolerance) for the decode row.
3. **RAII release:** run a generation, then `nvidia-smi -q -d CLOCK | grep
   "Locked"`; assert no lock persists after exit — repeat with SIGINT
   delivered mid-decode.
4. **Thermal drill:** temporarily set `thermal_limit_c` to 5 °C above ambient
   idle (constructor arg), run, assert the emergency fires, clocks drop, the
   run *completes*, and re-arm logs after cool-down.
5. **Graceful no-GPU:** run with `CUDA_VISIBLE_DEVICES=` on a CPU llama.cpp
   build variant; assert clean completion with the NVML-unavailable warning.

### 21.3 Performance Tests

1. **Telemetry overhead (NFR-1):** decode tok/s with telemetry on vs off
   (poll period 0 = disabled build), 30 runs each, Welch's t-test; require
   overhead <0.5% or statistically indistinguishable.
2. **Control-path latency (NFR-2):** time `apply_policy` (policy eval + NVML
   set) over 1000 invocations; p99 ≤ 1 ms.
3. **Energy integrator accuracy (NFR-8):** 60 s constant-load run vs a wall
   power meter (minus idle baseline); error < 2%.
4. **Headline benchmark (RO-5):** AVIS policy vs best static clock vs driver
   default, ≥30 paired runs on the standard prompt set: report J/tok, tok/s,
   EDP with 95% CIs.
5. **Soak:** 24 h looped generation; assert no clock-lock leak, no energy
   counter anomaly, no VRAM growth, stable tok/s.

---

## 22. Acceptance Criteria

The implementation is **accepted** when all of the following hold:

1. `cmake --build build` succeeds on the Linux target with zero warnings from
   AVIS sources under `-Wall -Wextra`.
2. `ctest` passes with `-DAVIS_BUILD_TESTS=ON` on a GPU-less machine.
3. Running **without** sudo: completes a generation, prints exactly one
   permission warning, never crashes (FR-9/BR-3).
4. Running **with** sudo: stderr shows distinct prefill and decode clock
   locks with reasons; CSV shows two rows per run with plausible
   `sm_clock_mhz` values (FR-1).
5. Decode clock visibly re-adjusts during a long generation when the SLO is
   deliberately set tight (`--tpot 5`) vs loose (`--tpot 500`) (FR-2, FR-7).
6. Thermal drill (§21.2.4) demonstrates asynchronous override and re-arm
   (FR-10, SR-1/2).
7. After any exit — normal, exception, SIGINT — `nvidia-smi -q -d CLOCK`
   shows no persistent lock (FR-8, SR-3).
8. J/tok, tok/s, EDP appear per phase in the CSV and console report and
   satisfy dimensional sanity (EDP = energy_j × latency_s) (FR-11).
9. A full sweep + validation produces a cleaned dataset with ≥1 “ok” cell
   per clock window (FR-12, §15).
10. Integration matrix (§21.2) fully green on the target machine.

---

## 23. Complete Claude Opus Implementation Instructions

*Self-contained instructions to reproduce this system from scratch (e.g. for
a re-implementation, port, or extension by Claude Opus / any capable agent).*

**Context.** You are building AVIS: an energy-aware wrapper around llama.cpp
that locks NVIDIA SM clocks per inference phase to minimize J/token under a
latency SLO. Target: Linux, C++17, CMake ≥3.16, links `llama`, `ggml*`,
`nvidia-ml`, pthreads.

**Ground rules.**
- Thread-safety first: design the telemetry↔inference interaction before
  writing code. The token loop gets zero locks; all shared scalars are
  single-writer atomics; all actuation is mutexed and off the hot path.
- Every resource is RAII-owned; the GPU clock lock is a resource.
- Everything degrades: no NVML, no permission, failed reads — warn once,
  keep inferring.
- Pure logic (policy, metrics math) must compile and test without GPU.

**Build order (each step compiles and is testable before the next):**

1. `NvmlSession` (RAII init/shutdown, device 0 handle; throw on failure).
2. `ClockGovernor(shared_ptr<NvmlSession>, limit=85, rearm=75)`:
   permission probe via `nvmlDeviceResetGpuLockedClocks` (no-op probe);
   `set_clock_range(min,max,reason)` — clamp to
   `nvmlDeviceGetMaxClockInfo(NVML_CLOCK_SM)`, mutexed, re-check the atomic
   `thermal_override_` *inside* the mutex; `emergency_throttle(temp)` — CAS
   the flag, lock to `[0, base]` where base =
   `nvmlDeviceGetDefaultApplicationsClock(NVML_CLOCK_GRAPHICS)` (fallback
   max/2); `clear_thermal_override`; idempotent `release()` called by dtor;
   optional SIGINT/SIGTERM best-effort reset (document the
   async-signal-safety trade-off).
3. `PowerTelemetry(session, governor, period=10ms)`: heap `State` struct of
   atomics owned by `shared_ptr`; detached `std::thread` copies the
   `shared_ptr`; per tick read power/temp/clocks/mem/util (keep last value on
   failed reads), integrate `energy_nj += power_mw * dt_us`, run the thermal
   watchdog (trip ≥ limit only on a *successful* temp read; re-arm ≤ rearm);
   `stop()` = stop flag + bounded (2 s) wait on an `exited` latch;
   `snapshot()`/`energy_nj()` are relaxed loads.
4. `policy.hpp`: `Phase` enum; `RuntimeFeatures` (model_bytes, prompt_tokens,
   kv_used/capacity + `kv_utilization()` with zero-guard, vram, temp, power,
   sm_clock, ema_ms_per_token); `LatencyTarget{ttft_ms, ms_per_token}`;
   `PredictedClock{min,max,reason}`; abstract
   `PolicyEngine::get_optimal_clock(const RuntimeFeatures&, const LatencyTarget&)`.
5. `RuleBasedPolicy` (configurable struct of constants): prefill → high
   window (default 1200–1400), soft-derate −200 MHz at ≥80 °C; decode →
   baseline 800–1100 plus a saturating integrator bias (+100 MHz per query
   while `ema > target`, −100 while `ema < 0.8·target`, cap so max ≤ 1600),
   +100 MHz when KV utilization >0.75; keep windows well-formed
   (`min ≤ max`) on every path.
6. `PhaseMetrics` (tokens, latency_ms, energy_nj, applied window, measured
   `sm_clock_mhz`, temp) with `energy_j`, `tokens_per_s`, `joules_per_token`,
   `edp` — all division-guarded; `MetricsLogger` — append CSV, header only on
   fresh file, warn-don't-throw on open failure, mutexed writes.
7. `InferencePipeline(model, ctx, governor?, telemetry?, policy?, metrics,
   config)`: RAII batch/sampler guards; prefill = one batched
   `llama_decode` with logits only on the last position; decode loop =
   sample(idx −1) → accept → EOG-break → detokenize to a stack buffer →
   rebuild single-token batch at `n_past` → decode → EMA update
   (`0.9/0.1`) → every `policy_interval_tokens` (16) re-extract features and
   re-apply policy; measure phase energy by diffing the telemetry counter;
   record end-of-phase snapshot into metrics; tolerate all-null dependencies.
8. `main`: CLI (`model.gguf` positional; `--tpot --ttft --n-predict --ctx
   --csv --label --no-warmup --lock min:max`); construct the NVML stack in a
   try-block (warn + continue on failure); `--lock` ⇒ swap in a
   `FixedClockPolicy` returning the constant window (the governor dedupes
   identical re-applications; thermal protection still applies); fresh `llama_context` per
   run (warmup then measured); teardown order: telemetry.stop() →
   governor.release() → llama frees → (session refcount) nvmlShutdown.
9. CMake: `Threads::Threads`; NVML via `CUDA::nvml` if `find_package(
   CUDAToolkit)` provides it, else `find_library(nvidia-ml)`; llama.cpp as an
   INTERFACE lib over the prebuilt tree; `-Wall -Wextra`; optional
   `AVIS_BUILD_TESTS` target compiling only policy+metrics+tests, registered
   with ctest.
10. Tests + scripts: the unit tests of §21.1; `scripts/sweep.sh` (clock ×
    prompt × repeat factorial, cool-down between cells); 
    `scripts/validate_dataset.py` (clean → IQR filter → n/CV gates → cleaned
    CSV).

**Verification (must all pass):** the acceptance criteria of §22, in order.

**Known pitfalls encoded in this design — do not regress them:**
- Checking the thermal flag *outside* the governor mutex reintroduces the
  emergency/policy race.
- A failed NVML temperature read returning 0 must not clear the thermal
  override.
- `emergency_throttle` must mark the lock held, or `release()` will skip the
  reset when the emergency was the only actuation.
- Joining a detached thread is impossible — the `exited` latch is the only
  correct shutdown handshake.
- `atomic<double>` accumulation is not portably lock-free — integrate energy
  in integer nanojoules.
- KV-cache telemetry via llama.cpp APIs churns across versions — track
  `n_past`/`n_ctx` in the pipeline instead.

---

*End of document.*
