# Running AOI Adaptive Runtime (AAR) Daily on Apple M1 (16GB)

This guide gives exact copy-paste commands to run AAR daily as a local OpenAI-compatible AI agent runtime on a standard office Apple M1 16GB Mac mini alongside Chrome, Slack/Spark, IDE, and background tools—while staying under the **6 GiB memory guardrail** with **0 sustained swap growth**.

---

## Why This Profile (Grounded in Phase 1 Benchmarks)

Phase 1 live measurements on Apple M1 16GB (`docs/benchmarks/phase1-m1-16gb-20261126.md`) established:

- **Tier-1 Local Default**: Kapitsa ANE ON with `Qwen3.5-4B` 4-bit and `--dflash none --context 8192 --slots 1 --mem-budget 6 --private --local --disk-cache 0`
  - **4.14 GiB** peak physical footprint (`ri_phys_footprint`), **0 MiB** swap growth during execution
  - **2.1x faster prefill** via Apple Neural Engine (4K ~410–492 tok/s, 8K ~358–461 tok/s)
  - **~30–40 tok/s** decode speed and lowest energy per task (~393–487 J/task)
- **Single-Slot Serialization**: `AdaptiveComputeScheduler` enforces `max_concurrency = 1` on M1 16GB so 68 GB/s memory bandwidth is never thrashed by overlapping 8K requests.
- **Tool-Call Type Coercion**: AAR automatically fixes Kapitsa's XML tool parser stringifying booleans/numbers (`"True"` → `true`, `"42"` → `42`) using the request's OpenAI `tools` JSON Schema without mutating string fields.
- **Auto Thinking-Mode Routing**: AAR automatically injects `chat_template_kwargs: {"enable_thinking": false}` for deterministic tasks (JSON extraction, tool calls, classification, short transforms) and `true` for deep reasoning / planning / debugging—always honoring explicit caller overrides.
- **Bilingual FTS5 Context Compaction**: Passing `X-AAR-Session-Id` pins a stable system prefix (relocating volatile timestamps out of the KV prefix), compacts older turns into SQLite with dual English + Japanese (CJK bigram) FTS5 indexing, and cuts multi-turn prefill tokens by **>= 50%**.

---

## Step 1: Run Daily Diagnostics (`aar doctor`)

```bash
uv run aar doctor
```

Verify that:
- `python_and_fts5` is `PASS`
- `ssd480_isolation` is `PASS` (`HF_HOME` and `KAPITSA_HOME` point to `/Volumes/SSD480/aar-eval/...`)
- `tier1_kapitsa` points to your isolated Kapitsa binary on `/Volumes/SSD480/aar-eval/kapitsa-bin/...`

---

## Step 2: Start the Local AAR Gateway (`127.0.0.1:18090`)

### Option A — Connect AAR Gateway to an already-running Kapitsa (`127.0.0.1:18080`)

Terminal 1 (Kapitsa Tier-1):
```bash
KAPITSA_HOME=/Volumes/SSD480/aar-eval/kapitsa-home \
HF_HOME=/Volumes/SSD480/aar-eval/hf-cache \
/Volumes/SSD480/aar-eval/kapitsa-bin/kapitsa-0.2.40-darwin-arm64/kapitsa serve \
  --model 4b --private --local --host 127.0.0.1 --port 18080 \
  --disk-cache 0 --context 8192 --slots 1 --mem-budget 6 --dflash none --idle-unload 5
```

Terminal 2 (AAR Gateway):
```bash
uv run aar serve --upstream http://127.0.0.1:18080 --dflash none --max-concurrency 1
```

### Option B — Managed Kapitsa Lifecycle (AAR starts/stops Tier-1 automatically)

```bash
uv run aar serve --managed-kapitsa --dflash none \
  --host 127.0.0.1 --port 18090 --context 65536 --idle-unload 10 --request-timeout 180
```

> **Why `--context 65536 --idle-unload 10`?** Qwen3.5-4B uses hybrid GDN/linear attention (only ~36 KB/token KV cache), so `--context 65536 --mem-budget 6` adds **0 MiB startup RAM** (3.24 GiB loaded, <= 3.91 GiB under full Hermes soak) while satisfying Hermes Agent's 64K minimum context requirement and freeing 3.24 GiB after 10 minutes idle (~9.5s reload).

### Option C — Persistent macOS `launchd` Daemon (`com.aoifuture.aar-gateway`)

Install and start AAR Gateway + managed Kapitsa ANE ON as a background LaunchAgent (`127.0.0.1:18090` / `127.0.0.1:18080`, `KeepAlive` on non-zero exit, heavy caches/weights strictly on `/Volumes/SSD480/aar-eval/`):

```bash
# Install / reload idempotently (accepts optional --repo-dir <path>)
./scripts/install-launchd.sh

# Check LaunchAgent state, health, and live telemetry
launchctl print "gui/$(id -u)/com.aoifuture.aar-gateway" | grep -E "state =|pid =|last exit"
curl -fsS http://127.0.0.1:18090/health
curl -fsS http://127.0.0.1:18090/aar/status | jq '{active_tier, tier1_context_tokens, requests, memory}'

# Cleanly stop, unload, and remove plist (verifies ports 18090 & 18080 are free)
./scripts/uninstall-launchd.sh
```

> **macOS External SSD (`kTCCServiceSystemPolicyRemovableVolumes`) Prerequisite**:
> On macOS with an external USB/Thunderbolt SSD (`/Volumes/SSD480`), `launchd`'s `xpcproxy` is blocked from opening `StandardOutPath`/`StandardErrorPath` on external volumes (exit 78 `EX_CONFIG`). The plist template therefore places tiny daemon logs in `~/Library/Logs/com.aoifuture.aar-gateway.{out,err}.log` and the small SQLite DB in `~/Library/Application Support/aoi-adaptive-runtime/aar_context.db`, while keeping all heavy weights/caches on `/Volumes/SSD480/aar-eval/`. Before first `install-launchd.sh` activation, grant one-time **Removable Volumes** (or **Full Disk Access**) permission in **System Settings → Privacy & Security** to the repo's resolved uv `python3.12` binary and `/Volumes/SSD480/aar-eval/kapitsa-bin/.../kapitsa` (or click **Allow** when macOS prompts once).

### Option D — Zero-Weight Mock Mode (for testing client integrations offline)

```bash
uv run aar serve --mock --host 127.0.0.1 --port 18090
```

### Verify Health & Live Telemetry

```bash
curl -s http://127.0.0.1:18090/health
curl -s http://127.0.0.1:18090/v1/models | jq .
curl -s http://127.0.0.1:18090/aar/status | jq .
```

---

## Step 3: Quick Daily CLI (`aar ask`)

```bash
# Single question (auto-routes enable_thinking based on task type)
uv run aar ask "Summarize our M1 16GB memory guardrails in 3 bullets"

# Multi-turn Japanese/English session with SQLite FTS5 context compaction
uv run aar ask --session ops-20261126 "障害チケット INC-402 の担当は佐藤、予算上限は 6GiB、期限は 12/15 として記憶して"
uv run aar ask --session ops-20261126 "INC-402 の担当者と期限は？"

# Explicitly enable thinking mode for deep debugging/architecture review
uv run aar ask --thinking on "Design a zero-downtime migration plan for our SQLite FTS5 store"
```

---

## Step 4: Connect Coding & Office Agents to `http://127.0.0.1:18090/v1`

Because AAR exposes a standard OpenAI-compatible API, any OpenAI-compatible agent works immediately.

> **Client API key note**: On loopback (`127.0.0.1`), AAR does not require a real cloud secret—if your client SDK insists on a non-empty OpenAI API key environment variable, set it in your shell to any local placeholder (such as `local-aar`), or to your configured `AAR_GATEWAY_API_KEY` value when running `aar serve --api-key ...`.

### OpenCode

Point OpenCode's base URL to AAR (or configure a custom OpenAI-compatible provider in `~/.config/opencode/opencode.json`):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:18090/v1"
```

Example provider snippet:
```json
{
  "provider": {
    "aar-local": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:18090/v1",
        "apiKey": "local-aar"
      },
      "models": {
        "qwen3.5-4b": { "name": "AAR Tier-1 Qwen3.5-4B (Kapitsa ANE)" }
      }
    }
  }
}
```

### Hermes (Dedicated Isolated Profile `aar-local`)

To use AAR from Hermes **without modifying or restarting** existing production profiles (`default`, `engineer`, `ops`, etc.) or `ai.hermes.gateway.plist`, create a dedicated isolated profile `aar-local`:

```bash
hermes profile create aar-local \
  --no-alias --no-credentials --no-skills \
  --description "Local AAR Tier-1 Qwen3.5-4B (Kapitsa ANE ON)"
```

Configure `~/.hermes/profiles/aar-local/config.yaml`:

```yaml
model:
  default: qwen3.5-4b
  provider: custom
  base_url: http://127.0.0.1:18090/v1
  context_length: 65536

providers:
  custom:
    base_url: http://127.0.0.1:18090/v1
    api_key: local-aar
    request_timeout_seconds: 180
    stale_timeout_seconds: 180

agent:
  max_turns: 8
  reasoning_effort: none
```

Run queries against `aar-local` (prefer lightweight toolsets `-t file` or `-t terminal,file` on M1 16GB: ~4.3K–5.6K prompt tokens, **1.4–4.2s** warm KV latency vs ~30.5s cold prefill for the 19-tool default):

```bash
# Lightweight file/office mode (recommended daily default)
hermes -p aar-local chat -t file -q "この議事録を日本語3行で要約してください。"

# Multi-turn session with context continuity
hermes -p aar-local chat -t file -c daily-ops --create-if-missing -q "担当=佐藤、予算=6GiBを記憶して"
hermes -p aar-local chat -t file -c daily-ops -q "担当者と予算を答えて"

# File + terminal tool loop
hermes -p aar-local chat -t terminal,file -q "現在のアーキテクチャを uname -m で確認して"
```

See `docs/benchmarks/phase3-hermes-soak-m1-16gb-20261126.md` for full live Hermes soak benchmarks, C2/C3 burst queue telemetry, and fallback recommendations.

### Codex CLI

```bash
export OPENAI_BASE_URL="http://127.0.0.1:18090/v1"
codex --model qwen3.5-4b
```

### Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18090/v1",
    api_key="local-aar",
)

resp = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[
        {"role": "system", "content": "You are a concise office assistant."},
        {"role": "user", "content": "Extract action items as JSON."},
    ],
    extra_headers={
        "X-AAR-Session-Id": "weekly-sync",
        "X-AAR-Priority": "5",
    },
)
print(resp.choices[0].message.content)
```

---

## Optional: Tier-2 Offload (ADR-001 Locked Architecture)

> **ADR-001 Decision (`docs/adr/ADR-001-m1-16gb-runtime-architecture.md`)**: Based on Phase 1.5 live measurements on Apple M1 16GB (`docs/benchmarks/phase1.5-inkling-m1-16gb-20261126.md`), **Option A (`--tier2-local` / local `Inkling-2-Mini` Q2/IQ2 burst) is officially REJECTED on M1 16GB** because it caused **99% memory pressure, 16 GiB swap saturation, and ~84 GB SSD writes per run** (54.7x the 1.5 GB guardrail) at 5.41 tok/s. ADR-001 **locked in Option C**: keep M1 16GB strictly on **Kapitsa ANE ON 4B Tier-1** and offload Tier-2 escalations via `--tier2-remote-url` to a higher-RAM peer (e.g., M5 Max over Tailscale) or an approved cloud endpoint.

1. **Locked Production Architecture (Option C — Kapitsa ANE ON 4B Tier-1 + `--tier2-remote-url`)**:
   Keep M1 16GB strictly on Tier-1 Kapitsa 4B (`<= 4.2 GiB`, 0 swap), and automatically offload deep reasoning / hard coding escalations (`--auto-escalate-deep-reasoning` or `-H "X-AAR-Tier: tier2_remote"`) to a higher-RAM M5 Max peer over Tailscale. If the M5 Max peer is sleeping, unreachable, returns `401`/`5xx`, or times out, AAR automatically catches the failure and completes via Tier-1 local with HTTP 200 (`X-AAR-Fallback-Reason` header + `routing.remote_fallback_count` in `/aar/status`) — zero HTTP 502s.

   **1-Line Peer Switch Recipes (zero secrets in plist or git)**:
   - **M5 Max Ollama (`:11434`, `qwen3-coder:30b`) — ready immediately**:
     ```bash
     ./scripts/install-launchd.sh \
       --tier2-remote-url http://<peer-tailscale-ip>:11434/v1 \
       --tier2-remote-model qwen3-coder:30b \
       --auto-escalate-deep-reasoning
     ```
   - **M5 Max oMLX (`:11435`, `Qwen3.8-Flash-Next-oQ4e-mtp`) — private `0600` JSON or plain-text key file**:
     ```bash
     chmod 600 ~/.config/omlx/client-auth.json
     ./scripts/install-launchd.sh \
       --tier2-remote-url http://<peer-tailscale-ip>:11435/v1 \
       --tier2-remote-model Qwen3.8-Flash-Next-oQ4e-mtp \
       --tier2-remote-api-key-file "${HOME}/.config/omlx/client-auth.json" \
       --auto-escalate-deep-reasoning
     ```
   - **M5 Max Kapitsa (`:18080`, `inkling-2-mini:nvfp4`) — with remote `chat_template_kwargs` thinking toggle**:
     ```bash
     ./scripts/install-launchd.sh \
       --tier2-remote-url http://<peer-tailscale-ip>:18080/v1 \
       --tier2-remote-model inkling-2-mini:nvfp4 \
       --tier2-remote-thinking-mode chat_template_kwargs \
       --auto-escalate-deep-reasoning
     ```
   - **Standalone CLI equivalent** (e.g., isolated test gateway on port `18091` pointing to already-running Kapitsa `18080`):
     ```bash
     uv run aar serve --host 127.0.0.1 --port 18091 \
       --upstream http://127.0.0.1:18080 \
       --tier2-remote-url http://<peer-tailscale-ip>:11434/v1 \
       --tier2-remote-model qwen3-coder:30b \
       --auto-escalate-deep-reasoning --request-timeout 180
     ```
   - **Rollback to Tier-1 local only**: `./scripts/install-launchd.sh`

   Callers can also request Tier-2 explicitly via `-H "X-AAR-Tier: tier2_remote"`, direct model selection (`"model": "qwen3-coder:30b"`), or `aar ask --url http://127.0.0.1:18090 --tier tier2_remote "..."`. See `docs/benchmarks/phase5-option-c-m5max-hybrid-20261127.md` for live M1 + M5 Max benchmarks and failover verification.

2. **Experimental / High-RAM Hosts Only (`--tier2-local`, NOT for M1 16GB)**:
   The `--tier2-local` exclusive burst hook in `RuntimeManager` remains available **only for higher-RAM Apple Silicon hosts (>= 24–32 GiB)** and is disabled by default. Before launching any local Tier-2 burst, `RuntimeManager` queries `MemoryGovernor` (`pressure <= 80%`, `free_swap >= 512 MiB`) and cleanly falls back to `tier2_remote` or `tier1_local` if memory pressure is unsafe.

---

## Security & Operational Guardrails

- **Loopback-only by default**: `aar serve` refuses `--host 0.0.0.0` unless BOTH `--allow-non-loopback` AND `--api-key <secret>` are passed.
- **Optional AAR Request Headers**:
  - `X-AAR-Session-Id`: Enables SQLite/FTS5 session compaction & KV prefix pinning.
  - `X-AAR-Thinking`: `true` or `false` to override automatic thinking-mode classification.
  - `X-AAR-Tier`: `tier1_local`, `tier2_local_burst`, or `tier2_remote`.
  - `X-AAR-Priority`: Integer `-10..10` for `AdaptiveComputeScheduler` queue ordering.
- **Check health when sluggish**: Inspect `GET /aar/status` (`memory.memory_pressure_pct`, `memory.max_swap_delta_mib`, `scheduler.avg_queue_wait_ms`, `cache.hit_rate`, `tool_coercion.coerced_tool_calls`).
