# AAR Phase 0 Verification Checklist

Purpose: Validate candidate local runtimes, agent harnesses, licensing terms, and Apple Neural Engine (ANE) / GPU behavior on Mac mini (Apple M1, 16GB RAM) before committing to Phase 1 architecture.

> **Isolation Rule**: All downloads, caches, and evaluation binaries must live under `/Volumes/SSD480/aar-eval`. Never bind test servers to `0.0.0.0` (use `127.0.0.1:18080`). Do not touch existing services (`afm-worker`, `hermes`, `oMLX`, `LaunchAgents`).

---

## 1. Environment & Harness Readiness

- [x] Isolated Python 3.12 `.venv` bootstrapped via `uv`
- [x] `scripts/preflight.sh` read-only Mac mini resource check passing
- [x] `scripts/dev-check.sh` (`ruff`, `pytest`, `aar preflight`, `aar smoke`) passing
- [x] SQLite + FTS5 local `ContextStore` verified
- [x] `MemoryGovernor` RSS + swap-delta guard verified
- [ ] External SSD directory layout initialized when ready for weights (`/Volumes/SSD480/aar-eval/{hf-cache,kapitsa-home,benchmarks}`)
- [ ] Energy measurement tool evaluated (`macmon` vs non-sudo alternatives vs explicit `powermetrics` benchmark session)

---

## 2. Candidate License & Architecture Audit

Track upstream repository URL, exact commit/tag inspected, SPDX license, commercial/redistribution terms, and clean-room / dependency boundary decision.

| Candidate | Repo / Version Inspected | License (SPDX) | Commercial / Redistribution Notes | ANE / Runtime Role | Status |
|---|---|---|---|---|---|
| **Kapitsa** | _TBD_ | _TBD_ | Verify license, binary redistribution, and CoreML/ANE dependency terms | Candidate ANE / local inference runtime | [ ] Pending |
| **mightyCode** | _TBD_ | _TBD_ | Verify license and whether ideas vs code can be referenced | Candidate coding agent loop / verification patterns | [ ] Pending |
| **infinitLooper** | _TBD_ | _TBD_ | Verify license and bounded-retry / stop-condition mechanisms | Candidate long-running loop / recovery pattern | [ ] Pending |
| **InklingWebHarness** | _TBD_ | _TBD_ | Verify license and context/tool harness design | Candidate tool/web harness structure | [ ] Pending |
| **justdoit** | _TBD_ | _TBD_ | Verify license and task execution / prompt structure | Candidate autonomous execution pattern | [ ] Pending |

### Per-Candidate Audit Checklist
For each candidate above, record an entry before adopting code or runtime dependencies:
- [ ] License file (`LICENSE`, `COPYING`, notice headers) verified at pinned commit
- [ ] Submodule / transitive dependency licenses checked (no unexpected copyleft/source-available conflict)
- [ ] Privacy/telemetry audit (zero unintended outbound network calls; supports `127.0.0.1`-only binding)
- [ ] Architecture takeaway recorded in ADR or project notes

---

## 3. ANE & Local Runtime Technical Verification (M1 16GB)

Run against standardized `benchmarks/tasks/` via `aar bench --adapter openai --base-url http://127.0.0.1:18080/v1`:

### 3.1 Runtime Baseline Comparison
- [ ] **Kapitsa (ANE/CoreML)**: Confirm actual ANE utilization (not silent CPU fallback), supported quantization, context length limits (`4K` / `8K` / `16K`), OpenAI-compatible API parity (including JSON schema & tool calls)
- [ ] **MLX-LM (Metal GPU)**: Baseline TTFT, prefill/decode tok/s, peak RSS, swap delta
- [ ] **llama.cpp (`llama-server`)**: Baseline TTFT, prefill/decode tok/s, KV cache reuse (`cache_prompt`), peak RSS, swap delta

### 3.2 Hard Guardrail Checks (Go / No-Go)
- [ ] Inference-related memory stays `<= 6 GiB` under `4K`, `8K`, and `16K` context runs
- [ ] Zero sustained swap growth (`sustained_swap_growth == false`, `max_swap_delta_mib <= 256 MiB`)
- [ ] Japanese response quality + JSON Schema validity + tool-call accuracy recorded on identical prompt set
- [ ] KV cache prefix reuse verified (`prefix_cache_hit` correlates with measurable TTFT drop on repeated prefix)
- [ ] JSONL + Markdown benchmark artifacts archived to external benchmark storage (manual/approved archival step)

---

## 4. Phase 0 Exit Decision

- [ ] ADR-001 written selecting primary local runtime adapter and fallback strategy
- [ ] Phase 1 implementation scope locked (Scheduler + Memory Governor + Context Compiler + Cache Coordinator integration)
