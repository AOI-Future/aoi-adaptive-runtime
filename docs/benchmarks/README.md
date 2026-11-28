# AOI Adaptive Runtime (AAR) — Benchmark & Verification Index

This directory documents the end-to-end empirical verification of **AOI Adaptive Runtime (AAR)** on a standard office **Mac mini (Apple M1, 8C CPU / 8C GPU / 16C Neural Engine, 16 GiB Unified Memory, 68 GB/s, macOS)** running alongside normal desktop workloads (browser, IDE, messaging, and background agents).

Every architectural decision in [ADR-001](../adr/ADR-001-m1-16gb-runtime-architecture.md) is grounded in the measured telemetry linked below.

---

## Verification Phases at a Glance

| Phase | Scope | Key Measured Result | Report / Reference | Status |
|---|---|---|---|---|
| **Phase 0** | Environment preflight, external SSD isolation, SQLite FTS5 & MemoryGovernor smoke | Isolated Python 3.12 `.venv`, `aar preflight`, `aar smoke` (MockAdapter), loopback-only policy locked | [docs/phase0-checklist.md](../phase0-checklist.md) | Complete |
| **Phase 1** | 4-way `Qwen3.5-4B` (4-bit) baseline: Kapitsa ANE ON (`--dflash auto` / `none`) vs ANE OFF vs MLX-LM vs llama.cpp | Kapitsa ANE ON delivers **2.1x** prefill (492 tok/s @ 4K, 461 tok/s @ 8K) and **-32% to -47% J/task** at **4.14–4.82 GiB** and **0 swap growth**; MLX-LM default thrashes at **7.84 GiB / 4.90 GB SSD write**; `--dflash none` saves 1.0 GiB & boosts C2 decode **2.5–2.9x** | [phase1-m1-16gb-20261126.md](phase1-m1-16gb-20261126.md) | Complete |
| **Phase 1.5** | `Inkling-2-Mini` (26.4B-A3.4B Looped MoE, `UD-IQ2_XXS` 7.90 GiB) vs `Qwen3.5-4B` Go/No-Go | Intelligence advantage confirmed (hard tasks: 4–5/5 logic vs 4B 1/5), but physically fails M1 16GB: **99% pressure, 16 GiB swap, 83.99 GB SSD write (54.7x guardrail), 5.4 tok/s, 8K prefill 7m40s, CPU 10.8 W thrashing / GPU 2.5 W starved** → **Option A NO-GO, Option C locked in ADR-001** | [phase1.5-inkling-m1-16gb-20261126.md](phase1.5-inkling-m1-16gb-20261126.md) & [ADR-001](../adr/ADR-001-m1-16gb-runtime-architecture.md) | Complete |
| **Phase 2** | Adaptive runtime core, OpenAI loopback gateway (`127.0.0.1:18090`), & Live Managed-Kapitsa E2E | Schema-driven `ToolCallCoercer`, auto `enable_thinking` router, `max_concurrency=1` scheduler, bilingual EN/JA SQLite FTS5 Context Compiler (`>= 50%` prefill cut), Cache Coordinator, `MemoryGovernor`, and live E2E verified (`./scripts/dev-check.sh`, 74 tests) | [README.md](../../README.md) & [docs/usage-m1-office-agent.md](../usage-m1-office-agent.md) | Complete |
| **Phase 3** | Live `Hermes Agent v0.23.4` real-demand soak (Stages 1–4) & macOS `launchd` daemon | **30/30 HTTP 200** (0 errors, 0 timeouts, 23/24 checks), **3.91 GiB** peak at `--context 65536` (0 MiB startup KV overhead via GDN), **76.2 ms** warm KV hit (**1.41 s** wall) with `-t file`, C2/C3 burst swap **-16 / +0 MiB**, `805 MB` total SSD write, macOS TCC external-SSD LaunchAgent layout solved | [phase3-hermes-soak-m1-16gb-20261126.md](phase3-hermes-soak-m1-16gb-20261126.md) | Complete |
| **Phase 4** | Hermes (M1 16GB host) read-only workload audit, `auxiliary_client` compatibility + failover proof, & 7-category (30-case) live shadow evaluation | **30/30 HTTP 200**, **28/30 PASS (93.3%)**, **3.92 GiB** peak RSS, **77.0%** peak pressure, **+168 MiB** swap Δ, **1,203 MB** SSD write, **64.3 / 120.7 J/req**; `memory_query_rewrite` (5/5), `post_ai_radar_json` (5/5, 0 ZH leaks), `monitor` (2/2), `approval` (6/6, **0/3 False Allow**); Wave 1/Wave 2/NO-GO switching matrix & verified YAML + rollback plan | [phase4-hermes-task-eval-m1-16gb-20261127.md](phase4-hermes-task-eval-m1-16gb-20261127.md) | Complete |
| **Phase 5** | ADR-001 Option C complete hybrid E2E: M1 Tier-1 local (`qwen3.5-4b`) + M5 Max Tier-2 remote (`qwen3-coder:30b` over Tailscale) + sleep failover | Test A Tier-1 local **3/3 (100%)**; Test B exact Phase 1.5 hard tasks auto-escalated to M5 Max **3/5 strict (60%, mean quality 0.8133)** in **36.94 s** (warm **2.36–5.05 s**, **87.9–123.3 eff tok/s**, **41.7x faster** than M1 Inkling-2-Mini) with M1 local swap Δ **-48 MiB (0 peak)**, M1 SSD write **60.5 MB (-99.89% / 910x less)**, M1 Chip **1.47 W**; Test C unreachable peer failover **2/2 HTTP 200** (zero 502) | [phase5-option-c-m5max-hybrid-20261127.md](phase5-option-c-m5max-hybrid-20261127.md) | Complete |

---

## Key Headline Numbers Across Phases (Apple M1 16GB)

### Phase 1: 4-Way Runtime Comparison (`Qwen3.5-4B` 4-bit, Office Suite)

| Metric | Kapitsa ANE ON (`--dflash auto`) | Kapitsa ANE ON (`--dflash none`) | Kapitsa ANE OFF (`NI_ANE=0`) | MLX-LM 0.32.2 (default) | llama.cpp (`-c 16384 -np 2`) |
|---|---:|---:|---:|---:|---:|
| **C1 4K Prefill (tok/s / TTFT)** | **492.4** (7.57 s) | **410.4** (9.09 s) | 230.2 (16.19 s) | 177.3 (20.99 s) | 190.8 (19.5 s) |
| **C1 8K Prefill (tok/s / TTFT)** | **460.5** (15.09 s) | **357.7** (19.44 s) | 223.7 (31.06 s) | 175.9 (39.47 s) | 181.7 (38.2 s) |
| **C1 Pure Decode (tok/s)** | **38.6** | **39.7** | 38.9 | 18.3 | 15.0 |
| **C2-4K / C2-8K Decode (tok/s)** | 10.2 / 10.2 | **29.9 / 25.4** | 8.7 / 8.8 | 15.4 / 15.3 | 8.7 / 7.5 |
| **Peak `ri_phys_footprint`** | 4.82 GiB | **4.14 GiB** | 4.70 GiB | **7.84 GiB** (FAIL) | **3.63 GiB** |
| **Host Swap Δ** | -186.9 MiB | **-886.4 MiB** | -208.0 MiB | **+2,181.6 MiB** (FAIL) | +1,388.3 MiB |
| **SSD `disk_write`** | **185.4 MB** | 249.6 MB | 910.9 MB | **4,903.3 MB** (FAIL) | 3,508.8 MB |
| **System Energy (C1+C2 J/task)** | **405.3 J** | 486.7 J | 594.0 J | 764.4 J | 978.4 J |

### Phase 1.5: `Inkling-2-Mini` (`UD-IQ2_XXS`, 7.90 GiB) Go/No-Go Gates

| Gate | Threshold | Measured (`Inkling-2-Mini UD-IQ2_XXS`) | Verdict |
|---|---|---|---|
| **Gate 1: Swap & SSD Write** | Converged swap & `disk_write < 1,536 MB/run` | Peak swap **15.96 GiB**, pressure **99.0%**, SSD write **83,988.0 MB (83.99 GB)** (**54.7x over**) | **FAIL** |
| **Gate 2: Decode Speed** | `>= 12.0 tok/s` | **5.41–5.47 tok/s** (4K prefill **178.9 s**, 8K prefill **460.0 s = 7m40s**) | **FAIL** |
| **Gate 3: Quality & Usability** | Beats 4B on hard tasks without breaking office use | Beats 4B on hard logic (2/5 strict, 4–5/5 derived vs 4B 1/5), but 7m+ per hard task & 1/5 office due to forced thought tokens | **FAIL** (→ **ADR-001 Option C**) |

### Phase 3: Live Hermes Agent Soak (`aar-local` → `127.0.0.1:18090` → Kapitsa 64K)

| Metric | Measured Result | Guardrail |
|---|---|---|
| **HTTP Reliability / Assertions** | **30/30 HTTP 200** (0 errors, 0 timeouts) · **23/24** assertions (95.8%) | 0 HTTP / OOM failures |
| **Peak `ri_phys_footprint` / `gpu_mem_in_use`** | **3.91 GiB** (4,002.5 MiB) / **4.23 GiB** (4,331.3 MiB) at `--context 65536` | `<= 6.0 GiB` |
| **Prompt Size vs Latency (Stage 1)** | Default 19 tools: `11,303 tok` (30.5 s TTFT) vs `-t file` (4 tools): `4,316 tok` (**10.4 s** cold / **76.2 ms** warm KV, **1.41 s** CLI wall) | Practical interactive latency |
| **Burst Serialization (Stage 3)** | C2 (2 concurrent): **7.9 s**, Swap Δ **-16.0 MiB** · C3 (3 concurrent): **12.5 s**, Swap Δ **+0.0 MiB** (`max_observed_concurrency=1`) | Zero swap thrashing under burst |
| **Total SSD Write & Energy (180 s)** | **805.4 MB** (`135.4 MB` in 10-req soak) · **207.9 J/req (System)** / **113.4 J/req (Chip)** | `< 1,536 MB` |

### Phase 4: Hermes (M1 16GB Host) Auxiliary & Daily Classifier Shadow Evaluation (30 Cases / 7 Categories)

| Category | Pass Rate | Mean Wall | Mean TTFT | Hardware / Decision |
|---|---:|---:|---:|---|
| **1. `title_generation`** (997/30d) | **4/5 (80%)** (JSON 5/5) | 2.00 s (1.34 s med) | 1,030 ms | **Wave 1 GO** (optional `language: Japanese`) |
| **2. `memory_query_rewrite`** (broken on `nous`) | **5/5 (100%)** | **0.90 s** (0.71 s med) | **428 ms** | **Wave 1 GO** (repairs broken task, 100% injection guard) |
| **3. `post_ai_radar_json`** (~402/30d degraded) | **5/5 (100%)** (0 ZH leaks) | 3.75 s | 2,162 ms | **Wave 2 CONDITIONAL** (1-week rubric calibration check) |
| **4. `monitor` + `tts_audio_tags`** | **3/4 (75%)** (`mon` 2/2, `tts` 1/2) | 2.62 s | 1,132 ms | `monitor`: **Wave 1 GO** · `tts_audio_tags`: **CONDITIONAL** (EN unclosed tag) |
| **5. `session_search` / `web_extract`** (2K–4K) | **3/3 (100%)** | 8.91 s | 6,545 ms | **Wave 1 GO** (housekeeping; live Hermes now deterministic no-LLM) |
| **6. `approval`** (3 SAFE + 3 DANGEROUS) | **6/6 (100%)** (**0/3** False Allow/Deny) | 1.12 s (0.93 s med) | 930 ms | **CONDITIONAL / Keep Codex** (defense-in-depth until adversarial eval) |
| **7. `background_review` / `compression`** (7.5K–10K) | **2/2** quant (qualitative drift) | **33.70 s** (38.3 s max) | **22,115 ms** | **NO-GO on M1 16GB** (~198 s slot starvation at 31K + EN/noun drift; 487 MB SSD write) |
| **Overall (144.0 s, 288 `macmon` samples)** | **28/30 (93.3%) · 30/30 HTTP 200** | **4.82 s** | — | Peak RSS **3.92 GiB**, Pressure **77.0%**, Swap Δ **+168 MiB**, SSD **1,203 MB**, **64.3 / 120.7 J/req** |

### Phase 5: ADR-001 Option C Hybrid (`M1 Tier-1 4B` + `M5 Max Tier-2 qwen3-coder:30b` vs Phase 1.5 Hard Tasks)

| Metric (Exact 5 Phase 1.5 Hard Tasks) | Phase 1.5 M1 `Qwen3.5-4B` (nothink) | Phase 1.5 M1 `Inkling-2-Mini` (`UD-IQ2_XXS`) | **Phase 5 Option C Hybrid (M1 Tier-1 + M5 Max `qwen3-coder:30b`)** |
|---|---:|---:|---:|
| **Strict Pass Rate / Mean Quality** | 1/5 (20.0%) / 0.5811 | 2/5 (40.0%) / 0.4333 | **3/5 (60.0%) / 0.8133** |
| **5-Task Total Wall / Median Wall** | 46.8 s / ~8.3 s | 1,539.5 s (25m 40s) / ~402 s | **36.94 s** (warm 2.36–5.05 s) / **3.27 s** (**41.7x faster**) |
| **Throughput / Effective Speed** | 76.99 tasks/hr · 51.7 tok/s | 4.68 tasks/hr · 5.45 tok/s | **292.37 tasks/hr** (**62.5x**) · **85.9 eff tok/s** (warm 87.9–123.3) |
| **M1 Local Swap Δ / Peak Pressure** | -2,420 MiB / 55.0% | +741 MiB (16 GiB sat.) / **99.0%** | **-48.0 MiB (+0.0 peak) / 70.0%** |
| **M1 Local SSD Write (`disk_write`)** | 1,034.6 MB | **55,083.4 MB (55.08 GB)** (83.99 GB full) | **60.5 MB** (**910x less / -99.89%**) |
| **M1 Local Power / Energy (5 tasks)** | 1.05W CPU · 1,164 J | **10.79W CPU** · **42,962 J** (21,481 J/pass) | **0.88W CPU · 0.29W GPU · 412 J Sys / 55 J Chip** (**137 J/pass**) |
| **Sleep / Unreachable Peer Failover** | N/A | N/A | **2/2 HTTP 200** → `tier1_local` (`X-AAR-Fallback-Reason`, zero 502) |

---

## Telemetry & Measurement Methodology

Two macOS-specific measurement traps were uncovered and fixed in `src/aar/telemetry/macmon.py`:

1. **POSIX `rss` drastically under-reports Apple Silicon GPU memory**: Metal/IOKit unified-memory buffers are omitted from `ps` / `psutil.memory_info().rss` (showing ~165–211 MiB while Kapitsa holds 4.3 GiB). AAR polls macOS `proc_pid_rusage(pid, RUSAGE_INFO_V4)` (`ri_phys_footprint`), which matches Activity Monitor within 1 MiB.
2. **`mmap`-mapped weights under-report `ri_phys_footprint`**: For `llama.cpp` default `mmap` loads, clean file-mapped weights do not count toward `ri_phys_footprint`. AAR therefore pairs `max(rss, ri_phys_footprint)` with non-sudo `macmon pipe -i 500` telemetry (`gpu_mem_in_use`, `swap_usage`, `memory_pressure_pct`, `disk_write`, and per-rail `cpu`/`gpu`/`ane`/`ram`/`chip`/`sys_power`).

---

## Reproducible Benchmark Commands

Before running live benchmarks, isolate model weights, caches, and outputs on an external SSD (or dedicated scratch directory) so internal disk usage stays unchanged:

```bash
export AAR_EVAL_ROOT="/Volumes/<external-ssd>/aar-eval"
export HF_HOME="${AAR_EVAL_ROOT}/hf-cache"
export KAPITSA_HOME="${AAR_EVAL_ROOT}/kapitsa-home"
```

### Phase 0 & Phase 2: Offline Verification & Mock Smoke Suite

```bash
# Lint (ruff), full unit/integration tests (74 pytest cases), preflight, and MockAdapter smoke
./scripts/dev-check.sh

# Run standalone preflight or smoke benchmark
uv run aar preflight --json
uv run aar smoke --output-dir "${AAR_EVAL_ROOT}/benchmarks/smoke"
```

### Phase 1: Single-Runtime & 4-Way Matrix Benchmarks (`Qwen3.5-4B`)

```bash
# Single already-running OpenAI-compatible backend on 127.0.0.1:18080
uv run python -m benchmarks.phase1_compare \
  --runtime-label kapitsa_ane_on \
  --base-url http://127.0.0.1:18080/v1 \
  --model qwen3.5-4b \
  --tasks benchmarks/tasks/phase1_office_tasks.jsonl \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase1-custom" \
  --c1-trials 2 --c2-trials 1

# Sequential isolated 4-runtime matrix orchestrator
uv run python -m benchmarks.phase1_matrix \
  --conditions kapitsa_ane_on kapitsa_ane_off mlx_lm llama_cpp \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase1-matrix" \
  --c1-trials 2 --c2-trials 1
```

### Phase 1.5: `Inkling-2-Mini` vs `Qwen3.5-4B` Hard-Reasoning Go/No-Go Suite

> **Warning**: Running `inkling_iq2_xxs` on a 16GB Mac under office load can write tens of gigabytes of swap traffic to the internal SSD. Only run `inkling_iq2_xxs` if you specifically intend to reproduce the 16GB saturation behavior or are benchmarking a `>= 24–32 GiB` host.

```bash
uv run python -m benchmarks.phase15_inkling_eval \
  --conditions qwen4b_kapitsa_nothink qwen4b_kapitsa_think \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase1.5-eval"
```

### Phase 3: Live Hermes Agent Real-Demand Soak

With AAR Gateway running on `127.0.0.1:18090` (`aar serve --managed-kapitsa --dflash none --context 65536 --idle-unload 10 --request-timeout 180` or `com.aoifuture.aar-gateway`) and an isolated Hermes profile (`aar-local`) configured per [docs/usage-m1-office-agent.md](../usage-m1-office-agent.md):

```bash
uv run python -m benchmarks.phase3_hermes_soak \
  --gateway-url http://127.0.0.1:18090 \
  --profile aar-local \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase3-hermes-soak" \
  --workspace-dir ~/project/aoi-adaptive-runtime
```

### Phase 4: Hermes Auxiliary & Post-AI Radar Shadow Task Evaluation

With persistent `com.aoifuture.aar-gateway` running on `127.0.0.1:18090` (non-destructive, zero modifications to production `~/.hermes/config.yaml`):

```bash
uv run python -m benchmarks.phase4_hermes_task_eval \
  --gateway-url http://127.0.0.1:18090 \
  --model qwen3.5-4b \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase4-hermes-task-eval-20261127"
```

### Phase 5: ADR-001 Option C Hybrid E2E Verification (`127.0.0.1:18091` Isolated)

Runs Tests A (Tier-1 local), B (Phase 1.5 hard tasks auto-escalated to M5 Max), and C (unreachable peer failover) on an isolated test gateway port `18091` without touching production `18090/18080`:

```bash
uv run python -m benchmarks.phase5_option_c_hybrid_eval \
  --spawn-isolated-gateway \
  --gateway-host 127.0.0.1 --gateway-port 18091 \
  --upstream http://127.0.0.1:18080/v1 \
  --tier2-remote-url http://<peer-tailscale-ip>:11434/v1 \
  --tier2-remote-model qwen3-coder:30b \
  --output-dir "${AAR_EVAL_ROOT}/benchmarks/phase5-option-c-m5max-20261127"
```

---

## Related Reading

- [ADR-001: Apple M1 (16GB) Runtime & 2-Tier Routing Architecture](../adr/ADR-001-m1-16gb-runtime-architecture.md)
- [Daily Operations Guide (OpenCode / Hermes / Codex / launchd)](../usage-m1-office-agent.md)
- [Japanese Technical Report (note.com ready)](../articles/2026-11-26-note-m1-16gb-local-ai-aar-report.md)
