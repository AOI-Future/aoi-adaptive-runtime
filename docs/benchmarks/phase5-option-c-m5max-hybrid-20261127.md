# AOI Adaptive Runtime (AAR) Phase 5 実測評価レポート — ADR-001 Option C 完全形（M1 16GB Tier-1 ローカル + M5 Max Tier-2 リモートハイブリッド）

- **実施日**: 2026-11-27 (JST)
- **Tier-1 ローカルノード**: Mac mini (Apple M1, 8C CPU / 8C GPU / 16C ANE, 16 GiB Unified Memory, 68 GB/s, macOS 27.3 / Darwin 27.3.0) — Kapitsa ANE ON (`qwen3.5-4b` 4-bit, `127.0.0.1:18080`, `--dflash none --slots 1 --mem-budget 6 --context 65536`)
- **Tier-2 リモートピア**: MacBook Pro (`macbook-pro-m5-max`, Apple M5 Max, Tailscale `<peer-tailscale-ip>`) — Ollama OpenAI 互換エンドポイント (`http://<peer-tailscale-ip>:11434/v1`, `qwen3-coder:30b`, 30.5B MoE Q4_K_M, 262K context)
- **隔離テストゲートウェイ**: `http://127.0.0.1:18091`（既存の本番 LaunchAgent `com.aoifuture.aar-gateway` on `127.0.0.1:18090` / `18080` は停止・再起動・変更一切なし。終了後に `18091` 解放および `18090` 正常稼働を検証済み）
- **生データ・テレメトリ保存先（外部 SSD 隔離領域）**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/`

---

## 1. エグゼクティブサマリー — ADR-001 Option C 実機完遂

Phase 1.5 で `Inkling-2-Mini (UD-IQ2_XXS)` の単体 M1 16GB 実行（Option A）が **99% メモリ圧迫・16 GiB スワップ・83.99 GB SSD 書込・25 分 40 秒・5.45 tok/s** で物理破綻したことを受け、`ADR-001` で正式採択した **Option C（M1 16GB Tier-1 ローカル常駐 + Tailscale 経由 M5 Max Tier-2 リモートオフロード + 自動フェイルオーバ）** を実機エンドツーエンドで完全実証した。

### 3 テストスイート総括

| テストスイート | 目的 | 実測結果 | ルーティング / 安全検証 | 判定 |
|---|---|---|---|---|
| **Test A: Tier-1 Fast Local** | 日常オフィス/JSON/ツール呼び出し 3 タスクを M1 4B にローカル完結 | **3/3 PASS (100%)** · 平均品質 **1.0000** · 合計 **24.50 s**（中央値 **7.15 s**） · `ToolCallCoercer` 1件自動補正 | **3/3 `tier1_local`** (`enable_thinking=false`) · M1 ANE 稼働（ピーク **3.56 W**） · Kapitsa RSS **3.49 GiB** · 圧迫ピーク **72.0%** | **PASS ✅** |
| **Test B: Tier-2 M5 Max Auto-Escalation** | Phase 1.5 と**完全同一の難問 5 タスク・同一決定論的採点器**を自動昇格で M5 Max へオフロード | **3/5 STRICT PASS (60.0%)** · 平均品質 **0.8133**（全条件最高） · 5問合計 **36.94 s**（温間 **2.36–5.05 s**, **87.9–123.3 eff tok/s**） · **292.4 tasks/hr** | **5/5 `tier2_remote`** (`qwen3-coder:30b`, `chat_template_kwargs` 非送信) · M1 ローカル Swap Δ **-48.0 MiB** (ピーク Δ **+0.0 MiB**) · M1 SSD 書込 **60.5 MB** (**910x 削減**) · M1 Chip **1.47 W** (**55.0 J**) | **PASS ✅** |
| **Test C: Sleep/Unreachable Failover** | M5 Max スリープ・未接続時（閉鎖ポート `127.0.0.1:62431`）の自動ローカル縮退 | **2/2 PASS (100%)** · **HTTP 200 (0件の 502)** · 応答時間 **2.13–3.57 s**（明示 `X-AAR-Tier` + 自動昇格の両系統） | `X-AAR-Tier: tier1_local` · `X-AAR-Fallback-From: tier2_remote` · `X-AAR-Fallback-Reason: tier2_remote_unreachable` · `/aar/status` に `remote_fallback_count=2`・`last_remote_error` 記録 | **PASS ✅** |

### 本実験の核心（3 行要約）
1. **難問品質・スループットの同時ブレークスルー**: Phase 1.5 同一難問 5 問で、M1 4B 単体（`1/5`, `0.5811`）および M1 Inkling-2-Mini 単体（`2/5`, `0.4333`, `25分40秒`）を大きく上回る **厳格 3/5 (60.0%)・平均品質 0.8133・5 問計 36.94 秒（41.7x 高速）・292.4 成功タスク/時（62.5x）** を達成した。
2. **M1 Mac mini 側への物理負荷ゼロを実証**: 難問 5 問を M5 Max へオフロードしている間、M1 Mac mini のローカル GPU 電力は **0.29 W**（完全アイドル）、CPU **0.88 W**、Chip **1.47 W**、Swap Δ **-48.0 MiB**（ピーク増加 **0.0 MiB**）、SSD 書込 **60.5 MB**（Inkling-2-Mini 難問比 **910 倍削減 / -99.89%**）、システム消費電力量 **412.2 J**（Inkling-2-Mini 比 **-99.0% / 成功タスクあたり 156 倍高効率**）を維持し、Tier-1 Kapitsa (`3.49 GiB`) を降ろさず即応状態を保った。
3. **実運用に耐えるフェイルオーバと認証分離を実装・検証**: リモートピアがスリープ・未到達・401/5xx・タイムアウトしても HTTP 502 を返さず即座に M1 Tier-1 へフォールバックし、さらに 0600 パーミッション強制の `--tier2-remote-api-key-file`（平文 / JSON `client-auth.json` 両対応）により、plist や Git にシークレットを一切書かずに Ollama `:11434` / oMLX `:11435` / Kapitsa `:18080` を 1 行切替できる構成を完成させた。

---

## 2. 横並び直接比較（Phase 1.5 M1 単体 vs Phase 5 Option C ハイブリッド）

全条件とも **同一の難問 5 タスク (`benchmarks/tasks/phase15_hard_tasks.jsonl`)・同一の決定論的自動採点器 (`verify_phase15_output`)・`temperature=0.0`** で評価した実測値の直接比較：

| 指標（難問 5 タスクスイート） | Phase 1.5: M1 `Qwen3.5-4B` (Kapitsa ANE ON, 非思考) | Phase 1.5: M1 `Inkling-2-Mini` (`UD-IQ2_XXS`, llama.cpp) | **Phase 5: Option C ハイブリッド (M1 Tier-1 + M5 Max `qwen3-coder:30b` Tier-2)** | Option C vs M1 Inkling-2-Mini 改善幅 |
|---|---:|---:|---:|---:|
| **厳格自動採点 合格率 (Pass)** | 1/5 (20.0%) | 2/5 (40.0%) | **3/5 (60.0%)** | **+20 pt (1.5x)** |
| **平均品質スコア** | 0.5811 | 0.4333 | **0.8133** | **+0.3800 (+87.7%)** |
| **5 問合計所要時間 (Wall)** | 46.8 s | 1,539.5 s (**25分40秒**) | **36.94 s**（温間 4 問計 **13.88 s** \*1） | **41.7x 高速** |
| **1 問あたり中央値 Wall** | ~8.3 s | ~402 s | **3.27 s** (3,268 ms) | **~123x 高速** |
| **スループット (成功タスク/時)** | 76.99 tasks/hr | 4.68 tasks/hr | **292.37 tasks/hr** | **62.5x** |
| **平均速度 (Decode / Effective tok/s)** | 51.66 tok/s | 5.45 tok/s ❌ | **85.90 eff tok/s**（温間 **87.9–123.3**） | **15.8x–22.6x** |
| **M1 ローカル Peak `ri_phys_footprint`** | 3.35 GiB | 8.70 GiB (`-lm none`実体) | **3.49 GiB** (3,569.3 MiB, Tier-1 常駐維持) | **-59.9%** |
| **M1 ローカル Peak `gpu_mem_in_use`** | 3.59 GiB | 9.18 GiB ❌ | **3.16 GiB** (3,236.1 MiB) | **-65.6%** |
| **M1 ローカル実行中 Swap Δ (ピーク Δ)** | -2,420.2 MiB | +741.3 MiB (+2,216.6, 総量 16.0 GiB) ❌ | **-48.0 MiB (ピーク Δ +0.0 MiB)** ✅ | **スワップ増加ゼロ** |
| **M1 ローカル メモリ圧迫率 (平均 / ピーク)** | 52.0% / 55.0% | 89.5% / 99.0% ❌ | **61.2% / 70.0%** ✅ | **-29 pt ピーク低下** |
| **M1 ローカル SSD 書込 (`disk_write`)** | 1,034.6 MB | **55,083.4 MB (55.08 GB)**（全走 **83.99 GB**） ❌ | **60.5 MB** ✅ | **910x 削減 (-99.89%)** |
| **M1 ローカル CPU / GPU / ANE 電力 (平均)** | 1.05 / 8.26 / 1.16 W | **10.79** / 2.47 / 0.04 W ❌ | **0.88 / 0.29 / 0.04 W** ✅ | **CPU -91.9%, GPU アイドル** |
| **M1 ローカル総 System 電力量 (5 問計)** | 1,164.2 J | **42,961.6 J** ❌ | **412.2 J**（Chip **55.0 J**） ✅ | **-99.0%** |
| **M1 ローカル System 電力量 (J / 成功)** | 1,164.2 J/task | **21,480.8 J/task** ❌ | **137.4 J/task**（Chip **18.3 J/task**） ✅ | **156x 高効率** |

> **\*1 コールドロード注記**: Test B の第 1 問 (`p15-hard-ja-budget-opt`) は M5 Max Ollama のアイドルアンロード後のモデル再ロードを含み `22.19 s`（`7.44 eff tok/s`）となったが、ロード済みとなった第 2〜5 問は **3.20 s / 3.27 s / 5.05 s / 2.36 s**（実効 **87.9〜123.3 tok/s**、Tailscale RTT + プリフィル込み）で完了した。

---

## 3. 詳細実測内訳

### 3.1 Test A: Tier-1 Fast Local（M1 16GB Kapitsa ANE ON `qwen3.5-4b`, 3 タスク）

| Task ID | カテゴリ | ルーティング結果 | Thinking | Tool Coercion | Prompt / Comp tok | TTFT | Decode / Eff tok/s | Wall | 判定 / スコア |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `p1-ja-json-meeting` | `json_schema_ja` | `tier1_local` (`qwen3.5-4b`) | `false` | 0 | 551 / 462 | 5,092.6 ms | 73.05 / 40.38 | 11.44 s | **PASS ✅ (1.00)** |
| `p1-tool-ops-triage` | `tool_call` | `tier1_local` (`qwen3.5-4b`) | `false` | **1** (`notify_oncall: "True"` → `true`) | 823 / 136 | 3,406.1 ms | 69.65 / 25.27 | 5.38 s | **PASS ✅ (1.00)** |
| `p1-en-ja-code-edit` | `coding_automation` | `tier1_local` (`qwen3.5-4b`) | `false` | 0 | 369 / 244 | 1,630.5 ms | 44.39 / 34.11 | 7.15 s | **PASS ✅ (1.00)** |
| **合計 / 要約** | **3 タスク** | **3/3 `tier1_local`** | **3/3 OFF** | **1 field 補正** | — | 中央値 **3.41 s** | 平均 **62.36 tok/s** | **24.50 s** | **3/3 PASS (1.0000)** |

- **M1 `macmon` テレメトリ（Test A, 50 サンプル / 25.0 s）**:
  - ANE 電力: 平均 **0.49 W** / ピーク **3.56 W**（`12.38 J`） — Kapitsa ANE プリフィル稼働を確認
  - GPU 電力: 平均 **6.62 W** / ピーク **9.89 W**（`165.6 J`）、CPU: 平均 **0.97 W**、Chip: **9.95 W**（`248.7 J`）、System: **20.77 W**（`519.3 J` = `173.1 J/task`）
  - Kapitsa `ri_phys_footprint` ピーク: **3,578.6 MiB (3.49 GiB)**、`gpu_mem_in_use` ピーク: **3,498.9 MiB (3.42 GiB)**、メモリ圧迫率: 平均 **68.6%** / ピーク **72.0%**、SSD 書込: **321.6 MB**
- **Phase 1 比較上のポイント**: Phase 1 生 Kapitsa 計測では `p1-tool-ops-triage` が boolean 文字列化バグで失敗していたが、AAR Gateway の `ToolCallCoercer` が透過的に `"True"` → `true` へスキーマ型補正したことで **3/3 100% 合格** となった。

### 3.2 Test B: Tier-2 M5 Max Auto-Escalation（難問 5 タスク別分析）

| Task ID | 検証内容 | M1 4B (Phase 1.5) | M1 Inkling-2-Mini (Phase 1.5) | **M5 Max `qwen3-coder:30b` (Phase 5 Option C)** |
|---|---|---|---|---|
| `p15-hard-ja-budget-opt` | 7 施策・予算 220 万・18 人日・前提/排他・最大価値最適化 | ❌ `q=0.30` (7 s)<br>制約違反解 (280万/24日) | ⚠️ `q=0.083` (**423 s**)<br>最適解導出も末尾 15 tok 切断 | ❌ `q=0.30` (22.19 s \*コールドロード込, 165 tok)<br>制約厳守の実行可能解 `["P2","P3","P5"]` (190万/14日/価値116) を出力。非思考モデルのため全組合せ探索で次点止まり（最適は `P2+P4+P5+P7=122`） |
| `p15-hard-py-async-audit` | `AsyncRequestCoalescer` 4 大非同期バグ修正（5 `asyncio` テスト） | ❌ `q=0.50` (10 s)<br>`TimeoutError`（デッドロック未解消） | ⚠️ `q=0.00` (**402 s**)<br>思考中で上限切れ | ✅ **PASS 1.00** (**3.20 s**, 394 tok, **123.3 eff tok/s**)<br>Single-Flight・セマフォ非占有待機・例外伝播・falsy キャッシュ・TTL 失効の全 5 単体テストを初回一発クリア |
| `p15-hard-dep-triage-plan` | 矛盾 Slack 要望 vs SRE/Sec ポリシー解決・6 手順計画 | ✅ **PASS 1.00** (8.3 s) | ✅ **PASS 1.00** (**163 s**) | ✅ **PASS 1.00** (**3.27 s**, 393 tok, **120.3 eff tok/s**)<br>全 10 制約・依存順序・`restart_workers` 凍結除外を完全クリア |
| `p15-hard-ja-policy-audit` | 日本語 12 条文から隠れ矛盾 3 ペア + 整合 6 条文を誤検知ゼロ抽出 | ❌ `q=0.65` (12 s)<br>見落とし + 誤検知あり | ⚠️ `q=0.083` (**424 s**)<br>3 組抽出も末尾 6 tok 切断 | ✅ **PASS 1.00** (**5.05 s**, 444 tok, **87.9 eff tok/s**)<br>矛盾 3 組 (`第3×9, 第4×10, 第5×11条`)・整合 6 条文・日本語解説を誤検知ゼロで完全一致 |
| `p15-hard-sre-rca-calc` | 6 台クラスタ容量・オフロード費・99.9% SLA 多段計算 | ❌ `q=0.456` (6.9 s)<br>算数破綻 (`211200`) | ✅ **PASS 1.00** (**125 s**) | ❌ `q=0.767` (**2.36 s**, 214 tok, **90.6 eff tok/s**)<br>9 項目中 6 項目完全一致（`active_nodes=5`, SLA `43.2/45.0/-1.8`, `freeze_feature_releases`）。非思考一発出力で `daily_local_capacity` のみ 2 倍ズレ (`19200` vs `9600`) |

**モデル特性に関する重要な発見**:
- `qwen3-coder:30b`（非思考コーダー MoE）は **実務コード監査 (`async`)・SRE 変更計画・日本語規程矛盾監査** の 3 難問を **3.2〜5.0 秒・88〜124 tok/s** で完全制覇し、M1 4B・M1 Inkling-2-Mini のいずれも厳格合格できなかった 2 問（`py-async-audit`, `ja-policy-audit`）を突破した。
- 残る 2 問（組合せ最適化・多段暗算）は「CoT スクラッチパッド（思考トークン）」が効く問題であり、将来 M5 Max 側を **oMLX (`Qwen3.8-Flash-Next-oQ4e-mtp` on `:11435`)** または **Kapitsa (`Inkling-2-Mini:nvfp4` on `:18080`)** へ切り替えることで **4〜5/5 厳格合格** を狙える。AAR 側は既に設定 1 行の切替に対応済みである。

### 3.3 Test C: スリープ / 未到達フェイルオーバ検証（HTTP 502 ゼロ実証）

MacBook Pro (M5 Max) のスリープや Tailscale 断線を模擬し、閉鎖ループバックポート（`http://127.0.0.1:62431/v1`）を `tier2_remote` に設定した隔離ゲートウェイへ 2 パターンのリクエストを送出した結果：

| ケース | リクエスト種別 | HTTP | 実実行 Tier / モデル | `X-AAR-Fallback-From` | `X-AAR-Fallback-Reason` | Wall | 判定 |
|---|---|---:|---|---|---|---|---|
| `failover-explicit-tier2-remote` | 明示ヘッダ `X-AAR-Tier: tier2_remote` | **200** | `tier1_local` (`qwen3.5-4b`) | `tier2_remote` | `tier2_remote_unreachable` | 3.57 s | **PASS ✅** |
| `failover-auto-escalate-deep-reasoning` | 自動昇格（`root cause analysis of a mutex deadlock`） | **200** | `tier1_local` (`qwen3.5-4b`) | `tier2_remote` | `tier2_remote_unreachable` | 2.13 s | **PASS ✅** |

- `GET /aar/status` テレメトリ確認:
  - `routing.remote_fallback_count = 2`
  - `routing.last_remote_error = "tier2_remote_unreachable: Request to http://127.0.0.1:62431/v1/chat/completions failed after 1 attempts: [Errno 61] Connection refused"`
- なお、オフライン単体テスト (`tests/test_phase5_option_c.py`) では **HTTP 401 (未認証 / 鍵不一致)**・**HTTP 503 (上流障害)**・**閉鎖ポート未到達** の全 3 パターンで HTTP 200 自動縮退および秘密鍵非漏洩を自動検証している。

---

## 4. Phase 5 実装のハードニング内容

1. **プライベート API キーファイル読み込み (`src/aar/config.py`, `src/aar/cli.py`)**:
   - `--tier2-remote-api-key-file` / `AAR_TIER2_REMOTE_API_KEY_FILE` を追加。
   - POSIX パーミッション厳格チェック（`0600` / `0400` 必須、`0644` 等は起動時即拒否）を実装。
   - 平文 1 行トークンファイルに加え、`~/.config/omlx/client-auth.json` のような JSON 認証ファイル（`api_key` / `apiKey` / `token` / `key` / `auth.*`）を自動パース。plist や Git リポジトリへシークレットを一切書き込まない設計。
2. **レジリエント自動フェイルオーバ (`src/aar/gateway/server.py`, `src/aar/adapters/openai_compat.py`)**:
   - Tier-2 リモートアダプタに高速接続タイムアウト（`AAR_TIER2_REMOTE_CONNECT_TIMEOUT_SEC`, 既定 `5.0s`）を導入し、スリープ中ピアへの待ち固着を防止。
   - `tier2_remote` で発生した任意の `AdapterError`（接続拒否・タイムアウト・401/403/404・5xx）を捕捉し、HTTP 502 を返さずに `tier1_local`（`qwen3.5-4b` + Tier-1 用 `chat_template_kwargs` 再構成）へ自動縮退。
   - レスポンスヘッダ `X-AAR-Fallback-From` / `X-AAR-Fallback-Reason` と `/aar/status` の `routing.remote_fallback_count` / `routing.last_remote_error` / `tier2_remote` セクションに記録。
3. **Ollama / 汎用 OpenAI 互換ピア対応 & 自動昇格ルーティング (`src/aar/router/policy.py`)**:
   - `tier2_remote` の既定 `thinking_param_mode` を `"none"` に設定し、Ollama や厳格な OpenAI 互換サーバへ Kapitsa 固有の `chat_template_kwargs` を送らないよう自動ストリップ（M5 Max Kapitsa 利用時は `--tier2-remote-thinking-mode chat_template_kwargs` でオプトイン可）。
   - `--auto-escalate-deep-reasoning` / `AAR_AUTO_ESCALATE_DEEP_REASONING=true` を追加。オフィス/JSON/ツールタスクは 100% `tier1_local` に留め、深層推論・難問デバッグ・アーキテクチャ設計・`X-AAR-Tier: tier2_remote`・リモートモデル名直接指定のみ `tier2_remote` へ昇格。
4. **launchd 展開スクリプトの Option C 対応 (`deploy/launchd/com.aoifuture.aar-gateway.plist.template`, `scripts/install-launchd.sh`)**:
   - 既存の Tier-1 単体インストールと 100% 後方互換を維持したまま、`--tier2-remote-url` / `--tier2-remote-model` / `--tier2-remote-api-key-file` / `--tier2-remote-thinking-mode` / `--auto-escalate-deep-reasoning` の各オプションで Option C plist を安全に生成可能とした。

---

## 5. M5 Max ピア切替レシピ（1 行切替ガイド）

既存の本番 `com.aoifuture.aar-gateway` を Option C へ切り替える（または将来 oMLX / Kapitsa へ乗り換える）手順。**すべてシークレットのハードコード不要**で、M5 Max がスリープしても自動で M1 4B へフォールバックする。

### パターン 1: M5 Max Ollama (`:11434`, `qwen3-coder:30b`) — 今すぐ利用可能（本検証構成）

```bash
# CLI 単発起動（テスト用 18091 ポート例）
uv run aar serve --host 127.0.0.1 --port 18091 \
  --upstream http://127.0.0.1:18080 \
  --tier2-remote-url http://<peer-tailscale-ip>:11434/v1 \
  --tier2-remote-model qwen3-coder:30b \
  --auto-escalate-deep-reasoning --request-timeout 180

# launchd 本番反映（任意のタイミングで実行）
./scripts/install-launchd.sh \
  --tier2-remote-url http://<peer-tailscale-ip>:11434/v1 \
  --tier2-remote-model qwen3-coder:30b \
  --auto-escalate-deep-reasoning
```

### パターン 2: M5 Max oMLX (`:11435`, `Qwen3.8-Flash-Next-oQ4e-mtp`) — 認証ファイル配置後に 1 行切替

```bash
# 事前準備（1回のみ）: client-auth.json を 0600 で配置
chmod 600 ~/.config/omlx/client-auth.json

# launchd 切替（plist にはファイルパスのみ記録、鍵本体は書き込まれない）
./scripts/install-launchd.sh \
  --tier2-remote-url http://<peer-tailscale-ip>:11435/v1 \
  --tier2-remote-model Qwen3.8-Flash-Next-oQ4e-mtp \
  --tier2-remote-api-key-file "${HOME}/.config/omlx/client-auth.json" \
  --auto-escalate-deep-reasoning
```

### パターン 3: M5 Max Kapitsa (`:18080`, `inkling-2-mini:nvfp4`) — 将来 Kapitsa 稼働時の 1 行切替

```bash
./scripts/install-launchd.sh \
  --tier2-remote-url http://<peer-tailscale-ip>:18080/v1 \
  --tier2-remote-model inkling-2-mini:nvfp4 \
  --tier2-remote-thinking-mode chat_template_kwargs \
  --auto-escalate-deep-reasoning
```

### Tier-1 ローカル単体へ戻す場合（即時ロールバック）

```bash
./scripts/install-launchd.sh
```

---

## 6. 生成成果物一覧

- **リポジトリ内成果物（`feature/phase5-option-c-m5max-hybrid`）**:
  - `src/aar/config.py` — `load_api_key_file()` (0600 厳格検査 + 平文/JSON 対応)、Tier-2 リモート設定項目追加
  - `src/aar/adapters/openai_compat.py` — `connect_timeout_sec` 対応（スリープピア高速フェイルオーバ）
  - `src/aar/router/policy.py` — `tier2_remote` 既定 `thinking_param_mode="none"`、自動昇格パターン精度向上、モデル名ルーティング修正
  - `src/aar/gateway/server.py` — Tier-2 リモート例外捕捉による Tier-1 自動フェイルオーバ、`X-AAR-Fallback-Reason` ヘッダ、`/aar/status` テレメトリ拡張
  - `src/aar/cli.py` — `--tier2-remote-api-key-file` / `--tier2-remote-thinking-mode` / `--auto-escalate-deep-reasoning` 追加
  - `deploy/launchd/com.aoifuture.aar-gateway.plist.template` & `scripts/install-launchd.sh` — Option C オプション引数・`--dry-run-render` 対応
  - `benchmarks/phase5_option_c_hybrid_eval.py` — Phase 5 実機ハイブリッド検証ランナー（Test A / B / C + `macmon`）
  - `tests/test_phase5_option_c.py` — Phase 5 完全オフライン単体・統合テスト
  - `docs/benchmarks/phase5-option-c-m5max-hybrid-20261127.md` — 本レポート
- **外部 SSD 生データ・テレメトリ**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/phase5_option_c_summary.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/test_a_tier1_{macmon,responses}.jsonl`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/test_b_tier2_m5max_{macmon,responses}.jsonl`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/test_c_failover_responses.jsonl`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127/isolated_gateway_18091.log`
