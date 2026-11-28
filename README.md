# AOI Adaptive Runtime (AAR)

**Practical local AI agent runtime for standard 16GB Apple Silicon office Macs.**

AOI Adaptive Runtime (AAR) coordinates local LLM inference and bounded agent execution on memory-constrained hardware—letting you run coding and office AI agents (OpenCode, Hermes Agent, Codex CLI, or any OpenAI SDK client) alongside Chrome, Slack, and your IDE with **`< 4.2 GiB` peak footprint**, **0 sustained swap growth**, and **100% loopback (`127.0.0.1`) privacy**.

- **Current verified baseline**: Mac mini (Apple M1, 16GB Unified Memory, 68 GB/s, macOS) under realistic daily office load
- **Core memory guardrail**: `<= 6.0 GiB` inference footprint (`3.91–4.14 GiB` actual with recommended profile) and **no sustained swap growth**
- **Locked architecture ([ADR-001](docs/adr/ADR-001-m1-16gb-runtime-architecture.md))**: **Option C** — Local Tier-1 (`Kapitsa ANE ON` + `Qwen3.5-4B` 4-bit) for 85–90% of daily agent work + Tier-2 offload (`--tier2-remote-url`) to a higher-RAM peer (e.g., M5 Max) or approved cloud API for hard multi-step reasoning
- **Daily operations guide**: [docs/usage-m1-office-agent.md](docs/usage-m1-office-agent.md)
- **Japanese technical report (note.com ready, Phases 1–5 complete)**: [docs/articles/2026-11-26-note-m1-16gb-local-ai-aar-report.md](docs/articles/2026-11-26-note-m1-16gb-local-ai-aar-report.md)

---

## Measured Benchmarks (Apple M1 16GB, Live Office Load)

All measurements were captured on a 16GB Apple M1 Mac mini running live desktop apps (browser, IDE, messaging, background agents) using macOS `ri_phys_footprint` (`proc_pid_rusage`) and 500ms `macmon` hardware telemetry. See [docs/benchmarks/README.md](docs/benchmarks/README.md) for full methodology and reproduction steps.

| Phase & Configuration | Pass / Reliability | Prefill / Latency | Decode | Peak Memory (`phys_footprint` / GPU) | Swap Δ / SSD Write | Energy (Sys J/task) | Verdict |
|---|---|---|---|---:|---:|---:|---|
| **Phase 1 — Kapitsa ANE ON** (`Qwen3.5-4B`, `--dflash auto`) | 8/10 C1\* · 4/4 C2 | **492 tok/s** (4K) / **461 tok/s** (8K) | **38.6 tok/s** | 4.82 GiB / 4.66 GiB | -187 MiB / 185 MB | **405 J** | Best C1 speed & energy |
| **Phase 1 — Kapitsa ANE ON** (`Qwen3.5-4B`, **`--dflash none`**) | 4/5 C1\* · 4/4 C2 | **410 tok/s** (4K) / **358 tok/s** (8K) | **39.7 tok/s** (C2: 25–30) | **4.14 GiB** / 3.59 GiB | **-886 MiB** / 250 MB | 487 J | **Recommended Tier-1** |
| **Phase 1 — Kapitsa ANE OFF** (`Qwen3.5-4B`, `NI_ANE=0`) | 8/10 C1\* · 4/4 C2 | 230 tok/s (4K) / 224 tok/s (8K) | 38.9 tok/s | 4.70 GiB / 4.38 GiB | -208 MiB / 911 MB | 594 J | ANE gives **2.1x** prefill, **-32% J** |
| **Phase 1 — MLX-LM 0.32.2** (`Qwen3.5-4B`, default) | 10/10 C1 · 4/4 C2 | 177 tok/s (4K) / 176 tok/s (8K) | 18.3 tok/s | **7.84 GiB** / 7.87 GiB | **+2,182 MiB / 4.90 GB** | 764 J | **FAIL** (6 GiB gate & swap thrash) |
| **Phase 1 — llama.cpp** (`Qwen3.5-4B`, `-c 16384 -np 2`) | 5/5 C1 · 4/4 C2 | 191 tok/s (4K) / 182 tok/s (8K) | 15.0 tok/s | **3.63 GiB** / 3.85 GiB | +1,388 MiB / 3.51 GB | 978 J | Tier-1 fallback (`-np 1` rec.) |
| **Phase 1.5 — Inkling-2-Mini** (`26.4B-A3.4B UD-IQ2_XXS`, 7.90 GiB) | Hard: 2/5 strict (4–5/5 logic) | 23 tok/s (4K) / **16.8 tok/s (8K = 7m40s)** | **5.4 tok/s** | 8.70 GiB / **9.52 GiB** | **16 GiB swap / 83.99 GB** | **23,528 J** | **NO-GO** → Locked **ADR-001 Option C** |
| **Phase 3 — Hermes Live Soak** (AAR + Kapitsa `--context 65536`) | **30/30 HTTP 200** · 23/24 checks | **76.2 ms** warm KV (`-t file`, 1.41 s wall) | **23–67 tok/s** | **3.91 GiB** / 4.23 GiB | C2: -16 / C3: **+0 MiB** / 805 MB | **208 J/req** | **GO** (daily office agent ready) |
| **Phase 4 — Hermes 30-Case Shadow Eval** (7 real workload categories) | **30/30 HTTP 200** · **28/30 (93.3%)** | **4.82 s** mean (`memory_query`: 0.90 s) | **20–54 tok/s** | **3.92 GiB** / 3.80 GiB | +168 MiB (0 in Cat 2–7) / 1.20 GB | **121 J/req** | **Wave 1 GO** (7.5K–10K heavy = NO-GO) |
| **Phase 5 — Option C Hybrid** (M1 Tier-1 + M5 Max `qwen3-coder:30b`) | **3/5 strict** (**0.8133** mean) · **2/2 failover 200** | **36.94 s** (warm **2.36–5.05 s**, **41.7x** faster) | **88–123 eff tok/s** | **3.49 GiB** / 3.16 GiB (M1) | **-48 MiB (+0 peak) / 60.5 MB (910x cut)** | **137 J/pass** (M1 1.47 W) | **ADR-001 Option C Verified** |

> \* In Phase 1, raw Kapitsa v0.2.40 failed only `p1-tool-ops-triage` due to XML parser stringification of boolean arguments (`"True"` instead of `true`). AAR Phase 2's schema-driven `ToolCallCoercer` fixes this transparently and was verified live in Phase 3 (`soak_09`, 100% pass).

---

## Quickstart

Prerequisites: [`uv`](https://docs.astral.sh/uv/) and macOS on Apple Silicon (no `sudo` required). On Macs with limited internal disk space, isolate weights and runtime caches on an external SSD via `AAR_EVAL_ROOT=/Volumes/<external-ssd>/aar-eval`.

### 1. Install & Run Diagnostics

```bash
# Clone and enter the repository
cd ~/project/aoi-adaptive-runtime

# Create/sync isolated .venv pinned to Python 3.12
uv sync --python 3.12

# Optional: copy local environment overrides (never commit .env)
cp .env.example .env

# Inspect host health, external SSD isolation, runtimes, swap/pressure, and recommended profile
uv run aar doctor

# Run the full local verification suite (ruff, pytest, preflight, mock smoke)
./scripts/dev-check.sh
```

### 2. Start the Local AAR Gateway (`http://127.0.0.1:18090/v1`)

```bash
# Recommended: auto-manage Kapitsa Tier-1 (ANE ON, --dflash none, 64K lazy KV, 10m idle unload)
uv run aar serve --managed-kapitsa --dflash none \
  --host 127.0.0.1 --port 18090 \
  --context 65536 --idle-unload 10 --request-timeout 180

# Or connect to an already-running local inference server on 127.0.0.1:18080:
uv run aar serve --upstream http://127.0.0.1:18080 --dflash none --max-concurrency 1

# Or run zero-weight mock mode for offline client integration testing:
uv run aar serve --mock --host 127.0.0.1 --port 18090
```

Verify health and live telemetry:

```bash
curl -fsS http://127.0.0.1:18090/health
curl -fsS http://127.0.0.1:18090/aar/status | jq '{active_tier, tier1_context_tokens, requests, memory}'
```

### 3. Persistent Background Service (`launchd` on macOS)

```bash
# Install and start com.aoifuture.aar-gateway (idempotent)
./scripts/install-launchd.sh

# Cleanly stop, unload, and remove plist
./scripts/uninstall-launchd.sh
```

> **macOS External SSD Note**: LaunchAgent `StandardOutPath`/`StandardErrorPath` cannot point to an external USB/Thunderbolt volume due to macOS TCC (`xpcproxy` exit 78). AAR's plist template automatically stores tiny logs in `~/Library/Logs/` and SQLite state in `~/Library/Application Support/aoi-adaptive-runtime/`, while keeping all multi-GB model weights and caches isolated on `/Volumes/<external-ssd>/aar-eval/`. Grant one-time Removable Volumes permission to your `uv` `python3.12` and `kapitsa` binaries on first launch.

### 4. Connect Coding & Office Agents

AAR speaks standard OpenAI Chat Completions (`http://127.0.0.1:18090/v1`) plus Ollama-compatible `POST /api/show` context discovery. On loopback, no real cloud secret is required—use any local placeholder string (e.g., `local-aar`) when a client requires a non-empty API key field.

- **Terminal CLI (`aar ask` with bilingual FTS5 session compaction)**:
  ```bash
  uv run aar ask --session daily-ops "直近の会議メモから予算上限と納期を整理して"
  ```
- **OpenCode** (`~/.config/opencode/opencode.json` custom provider):
  ```json
  {
    "provider": {
      "aar-local": {
        "npm": "@ai-sdk/openai-compatible",
        "options": { "baseURL": "http://127.0.0.1:18090/v1", "apiKey": "local-aar" },
        "models": { "qwen3.5-4b": { "name": "AAR Tier-1 Qwen3.5-4B (Kapitsa ANE)" } }
      }
    }
  }
  ```
- **Hermes Agent** (dedicated isolated profile `aar-local` with lightweight toolset `-t file` or `-t terminal,file`):
  ```bash
  hermes -p aar-local chat -t file -q "この議事録を日本語3行で要約してください。"
  hermes -p aar-local chat -t terminal,file -c daily-ops --create-if-missing
  ```
- **Codex CLI**:
  ```bash
  export OPENAI_BASE_URL="http://127.0.0.1:18090/v1"
  codex --model qwen3.5-4b
  ```

See [docs/usage-m1-office-agent.md](docs/usage-m1-office-agent.md) for full Hermes profile YAML, Python SDK examples, and Tier-2 remote peer offloading (`--tier2-remote-url`).

---

## Architecture Map

| Component | Module | Responsibility |
|---|---|---|
| **Config & Isolation** | `src/aar/config.py` | `.env` / env loading, strict loopback-only bind validation (non-loopback requires explicit opt-in + Bearer API key), bounded timeouts and memory budgets |
| **Tool-Call Coercer** | `src/aar/adapters/tool_coercer.py` | Deterministic JSON Schema type coercion fixing Kapitsa XML stringified booleans/numbers/arrays/objects (`"True"` → `true`) without mutating string fields, with `coerced_fields` audit trail |
| **Thinking-Mode & Capability Router** | `src/aar/router/policy.py` | Auto-injects `enable_thinking: false` for deterministic tasks (JSON extraction, tool calls, classification) and `true` for deep reasoning/planning (always honoring caller overrides); 3-tier routing (`tier1_local`, `tier2_local_burst`, `tier2_remote`) |
| **Adaptive Compute Scheduler** | `src/aar/scheduler/scheduler.py` | Thread-safe & async priority queue enforcing `max_concurrency=1` on M1 16GB, bounded queue depth, per-request wait deadlines, and queue wait telemetry |
| **Exclusive Runtime Manager** | `src/aar/runtime/manager.py` | Managed Tier-1 Kapitsa (`--dflash none --slots 1 --mem-budget 6 --context 65536 --idle-unload 10 --disk-cache 0`) and optional high-RAM Tier-2 burst lifecycle with mutual exclusion and `MemoryGovernor` headroom gating |
| **Memory Governor** | `src/aar/memory_governor/governor.py` | Process `ri_phys_footprint` budget (`<= 6 GiB`), swap delta tracking, sustained swap growth detection, load shedding, and `gpu_mem_in_use` / memory pressure gating |
| **Context Compiler** | `src/aar/context_compiler/` | Thread-safe SQLite + dual English (`unicode61`) & Japanese/CJK bigram FTS5 store, system-prefix pinning, bounded token-budget retrieval, and multi-turn compaction (`>= 50%` prefill reduction) |
| **Cache Coordinator** | `src/aar/cache_coordinator/` | Stable prefix hashing, volatile timestamp/request-ID relocation out of pinned KV prefix, LRU hit/invalidation tracking |
| **Local OpenAI Gateway** | `src/aar/gateway/server.py` | Loopback HTTP gateway (`127.0.0.1:18090`) exposing `/health`, `/v1/models`, `/v1/chat/completions` (non-streaming & SSE streaming with multi-turn tool call fidelity), `/api/show`, and `/aar/status` |
| **Agent Execution Engine** | `src/aar/engine/runner.py` | Bounded execute / verify / fix loop with hard step caps, wall-clock timeout, router policy, and governor checks |
| **Runtime Adapters** | `src/aar/adapters/` | `MockAdapter` (deterministic CI/dev) + `OpenAICompatAdapter` (Kapitsa / MLX-LM / llama.cpp with schema coercion, upstream 4xx passthrough, and `prefill_ms` telemetry) |
| **Telemetry & Benchmarks** | `src/aar/telemetry/`, `benchmarks/` | macOS `sysctl vm.swapusage`, `vm_stat`, `proc_pid_rusage` (`ri_phys_footprint`), `macmon` power/ANE/GPU-mem/disk collector, smoke + Phase 1/1.5/3 benchmark harnesses |

---

## Documentation & Reports Index

- **Architecture Decision**: [ADR-001: Apple M1 (16GB) Runtime & 2-Tier Routing Architecture](docs/adr/ADR-001-m1-16gb-runtime-architecture.md)
- **Benchmark Index & Reproduction Guide**: [docs/benchmarks/README.md](docs/benchmarks/README.md)
  - [Phase 0 Verification Checklist](docs/phase0-checklist.md)
  - [Phase 1 Report: 4-Runtime Baseline (`Qwen3.5-4B` on M1 16GB)](docs/benchmarks/phase1-m1-16gb-20261126.md)
  - [Phase 1.5 Report: `Inkling-2-Mini` Go/No-Go Evaluation](docs/benchmarks/phase1.5-inkling-m1-16gb-20261126.md)
  - [Phase 3 Report: Hermes Agent Live Soak & `launchd` Verification](docs/benchmarks/phase3-hermes-soak-m1-16gb-20261126.md)
  - [Phase 4 Report: Hermes Workload Audit & 30-Case Shadow Evaluation](docs/benchmarks/phase4-hermes-task-eval-m1-16gb-20261127.md)
  - [Phase 5 Report: ADR-001 Option C Hybrid (`M1 16GB` + `M5 Max` Tier-2 & Sleep Failover)](docs/benchmarks/phase5-option-c-m5max-hybrid-20261127.md)
- **Daily Operations Guide**: [Running AAR Daily on Apple M1 (16GB)](docs/usage-m1-office-agent.md)
- **Technical Article (Japanese, note.com ready — Phases 1–5 Complete)**: [普通のオフィス用 Mac mini (M1 16GB) でローカル AI エージェントは本当に実戦投入できるのか？ — 全 5 フェーズ実測記録](docs/articles/2026-11-26-note-m1-16gb-local-ai-aar-report.md)

---

## Isolation & Safety Policy

1. **Loopback-only by default**: Inference backends (`127.0.0.1:18080`) and the AAR gateway (`127.0.0.1:18090`) reject non-loopback hosts (`0.0.0.0`, LAN IPs) unless **both** `--allow-non-loopback` and a Bearer API key (`--api-key` / `AAR_GATEWAY_API_KEY`) are explicitly provided.
2. **External SSD isolation**: Keep multi-GB weights, Hugging Face caches, Kapitsa plans, and raw benchmark logs isolated under `AAR_EVAL_ROOT=/Volumes/<external-ssd>/aar-eval` (`HF_HOME`, `KAPITSA_HOME`, `UV_CACHE_DIR`) so internal disk free space stays untouched.
3. **Zero unintended host side effects**: Development, linting, and tests run strictly inside the local `.venv/` without altering global OS settings or unrelated services.
4. **No secrets in repo or logs**: `.env`, `models/`, `artifacts/`, and `logs/` are gitignored; gateway request logging never records API keys or `Authorization` headers.

---

## Roadmap & Community Benchmarks

With Phases 1–5 verified end-to-end (including 46h+ zero-crash M1 daemon stability and M5 Max Option C hybrid failover), AAR is preparing for public OSS release:

- **Public OSS release & hardware profiles**: Auto-tuned profiles for higher-RAM Apple Silicon tiers (`24GB`, `32GB`, `64GB`, `128GB+`) and non-Apple local hosts (Intel / AMD / CUDA).
- **Community benchmarks welcome**: Once public, we invite contributors to run `uv run aar doctor` and the standardized `benchmarks/phase1_compare.py` / `benchmarks/phase3_hermes_soak.py` / `benchmarks/phase5_option_c_hybrid_eval.py` harnesses across **M1 / M2 / M3 / M4 / M5 Macs (16GB / 24GB / 32GB / 64GB+)** and share anonymized `macmon` + task summary JSONs to expand the hardware compatibility matrix.

---

## License

MIT License — see [LICENSE](LICENSE).
