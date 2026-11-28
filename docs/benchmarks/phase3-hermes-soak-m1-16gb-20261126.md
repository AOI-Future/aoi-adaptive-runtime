# AOI Adaptive Runtime (AAR) Phase 3 実測レポート — Hermes 実負荷ソーク試験 & launchd 常駐配備検証 (Apple M1 16GB)

- **実施日**: 2026-11-26 (JST / UTC)
- **対象ハードウェア**: Mac mini (Apple M1, 8-core CPU / 8-core GPU / 16-core ANE, 16 GiB Unified Memory, 68 GB/s, macOS 27.3 / Darwin 27.3.0)
- **検証構成**:
  - **クライアント**: 実バイナリ `hermes` (`Hermes Agent v0.23.4`, 専用隔離プロファイル `aar-local`, `provider: custom`, `base_url: http://127.0.0.1:18090/v1`, `request_timeout_seconds: 180`, `stale_timeout_seconds: 180`, `model.context_length: 65536`)
    - 既存本番プロファイル（`default`, `engineer`, `research`, `lead`, `loop`, `ops`, `review`, `reviewer`, `writer`）および `ai.hermes.gateway.plist` は**一切無改変・無再起動**。
  - **ゲートウェイ**: `aar serve --managed-kapitsa --dflash none --host 127.0.0.1 --port 18090 --context 65536 --idle-unload 10 --request-timeout 180` (`max_concurrency=1`)
  - **推論バックエンド**: `Kapitsa v0.2.40` (ANE ON, `Qwen3.5-4B` 4-bit, `--private --local --host 127.0.0.1 --port 18080 --disk-cache 0 --context 65536 --slots 1 --mem-budget 6 --dflash none --idle-unload 10`, MTP KFlash 投機デコード)
  - **ストレージ隔離**: 重み・キャッシュ・ベンチマーク成果物は `/Volumes/SSD480/aar-eval/` へ隔離（内蔵 `/` 消費増加なし）。
- **生ログ・テレメトリ保存先（外部 SSD 隔離領域）**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase3-hermes-soak-20261126/`
  - サマリー JSON: `phase3-hermes-soak-20261126T063249Z_summary.json`
  - リクエスト明細 JSONL: `phase3-hermes-soak-20261126T063249Z_records.jsonl`
  - ハードウェアテレメトリ JSONL: `phase3-hermes-soak-20261126T063249Z_macmon.jsonl` (360 サンプル / 500 ms 間隔 / 180.0 秒連続)
  - ゲートウェイ状態スナップショット: `phase3-hermes-soak-20261126T063249Z_status_{before,after}.json`

---

## 1. エグゼクティブサマリー（判定：M1 16GB AAR は Hermes 実負荷に耐えられるか？）

### 総合判定：**条件付き GO（実用可能 — 軽量ツールセット + `--context 65536` + 単一スロット直列化で安定稼働）**

1. **実負荷ソーク全体で HTTP 失敗ゼロ・OOM ゼロ・6 GiB ガードレール完全遵守**:
   - Stage 1〜4 合計 **30 リクエスト（ゲートウェイ処理数 `+30`, 失敗 `+0`, タイムアウト `0`）** を 180.0 秒間連続実行し、**ベンチマーク検証 23/24 合格（95.8%）** を達成。
   - **Kapitsa 実物理メモリ (`ri_phys_footprint`)**: 最大 **4,002.5 MiB (3.91 GiB)** / 平均 **3,964.7 MiB (3.87 GiB)**（6 GiB 上限に対して **2.09 GiB の余裕**）。
   - **GPU メモリ (`gpu_mem_in_use`)**: 最大 **4,331.3 MiB (4.23 GiB)**。
   - **メモリ圧迫率 (`memory_pressure_pct`)**: 平均 **72.1%** / ピーク **78.0%**（80% 警戒線未満）。
   - **ホスト Swap 推移**: `9,970.4 → ピーク 10,319.6 → 終了 10,190.4 MiB`（全体増分 **+220.0 MiB**、C2 バースト **-16.0 MiB**、C3 バースト **+0.0 MiB**、Stage 4 10 連ソーク **-73.3 MiB**）。
   - **SSD 書込量 (`disk_write`)**: 全体 **805.4 MB**（1.5 GB ガードレール以内、Stage 4 単体では **135.4 MB**）。
   - **電力・エネルギー効率**: Chip 平均 **14.49 W**（ピーク 22.51 W）、ANE 平均 **2.96 W**（ピーク **7.99 W**）、System 平均 **26.57 W**（ピーク 33.51 W）、**113.4 J/req (Chip)** / **207.9 J/req (System)**。

2. **Phase 3 で発見・解消した 3 つの決定的ボトルネック（実機検証の成果）**:
   - **発見 A — Hermes の実プロンプト長と 64K コンテキスト下限**:
     - 実 `hermes` のデフォルト構成（19 ツール有効）は **11,303 prompt tokens**（46,161 bytes）に達するため、Phase 1/2 既定の `--context 8192` では **HTTP 400 `context_length_exceeded` で即失敗**する。
     - さらに Hermes v0.23.4 はローカルサーバに対して **`MINIMUM_CONTEXT_LENGTH = 64,000`** を強制検証する。
     - 実測の結果、Qwen3.5-4B はハイブリッド GDN/線形アテンション構造のため KV キャッシュがわずか **36 KB/token** しか消費せず、Kapitsa を **`--context 65536 --mem-budget 6`** で起動しても初期メモリは **3,322.7 MiB (3.24 GiB)** と `--context 8192`（3,323.5 MiB）から **増加ゼロ（0 MiB）** のまま **74,341 トークン分の遅延割当 KV 領域**を確保できることを確認した。
   - **発見 B — AAR Gateway の実 Hermes OpenAI 互換ギャップを修正**:
     - `Message` モデルが 2 ターン目以降の `assistant.tool_calls` および `tool.tool_call_id` / `name` を落としていた問題を修正（`Message.to_openai_dict()` 導入）。あわせて `developer` ロール正規化、`reasoning_effort` → `enable_thinking` マッピング、無指定時 `max_tokens` デフォルト `512 → 2048` 引き上げ、上流 `400` エラーの透過伝搬、`POST /api/show` コンテキスト長通知、SSE `finish_reason="tool_calls"` 正規化、Kapitsa 非ストリーミング `prefill_ms` 抽出を実装し、実 Hermes の `read_file` / `terminal` ツールループと `--continue` 3 ターン継続を **100% 動作**させた。
   - **発見 C — macOS TCC (`kTCCServiceSystemPolicyRemovableVolumes`) と LaunchAgent + 外部 SSD 運用**:
     - 外付け USB SSD（`/Volumes/SSD480`）に `launchd` の `StandardOutPath`/`StandardErrorPath` を直接向けると、`xpcproxy` 自身が macOS TCC に拒否され **exit 78 (`EX_CONFIG`)** で起動不能になる。
     - `StandardOutPath`/`StandardErrorPath` を `~/Library/Logs/com.aoifuture.aar-gateway.{out,err}.log`、軽量 SQLite DB を `~/Library/Application Support/aoi-adaptive-runtime/aar_context.db` へ分離しつつ、全大容量資産（`HF_HOME`, `KAPITSA_HOME`, `UV_CACHE_DIR`, `kapitsa` バイナリ）を `/Volumes/SSD480/aar-eval/` へ厳格隔離する構成へ修正した（初回のみシステム設定で `python3.12` と `kapitsa` へのリムーバブルボリューム許可が必要）。

---

## 2. コンテキスト長 & アイドルアンロード設計実測（8K vs 16K vs 64K）

常駐デーモン設定を決める前に、Kapitsa (`Qwen3.5-4B` 4-bit, `--dflash none --slots 1 --mem-budget 6`) のコンテキスト長別フットプリントを実測した。

| Kapitsa `--context` | 起動時間 | 待機時 RSS (`ri_phys_footprint`) | ロード後 RSS | 9,822 tok 入力時 | Hermes 19 ツール (11,303 tok) | Hermes 64K 下限チェック |
|---|---:|---:|---:|---|---|---|
| `8192` | 9.23 s | 2,432.1 MiB | 3,323.5 MiB (3.25 GiB) | HTTP 400 (`max 8190`) | ❌ 拒否 | ❌ 不適合 |
| `16384` | 8.70 s | 2,503.2 MiB | 3,323.7 MiB (3.25 GiB) | HTTP 200 (3,759.3 MiB, 24.5 s) | ✅ 処理可 | ❌ `/api/show` で拒否 |
| **`65536` (採用)** | **9.56 s** | **2,432.1 MiB** | **3,322.7 MiB (3.24 GiB)** | ✅ 余裕（KV 上限 74,341 tok） | **✅ 処理可 (3.91 GiB)** | **✅ ネイティブ適合** |

- **`--idle-unload 10` の根拠**:
  - ロード済み待機時は **3.24 GiB** を専有する一方、再ロード（コールド起動）は **約 9.5 秒**。
  - `--idle-unload 10`（10 分無通信で GPU 重みを解放）により、アクティブな作業セッション・マルチターン会話中は KV キャッシュと重みを温存しつつ、非利用時は 3.24 GiB を macOS（Chrome / IDE / 本番 Hermes 等）へ返却できる。

---

## 3. 実測結果（Stage 1〜4）

### 3.1 Stage 1: Hermes プロンプト長 & ツールセット別プローブ

| ケース | ツールセット設定 | ツール数 | 実 Prompt Tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Hermes 全体 Wall (ms) | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `default_19tools` | デフォルト（`-t` なし） | 19 | **11,303** | 30,520.5 | 370.3 | 5.1 \*1 | **32,571.7** (32.6 s) | ✅ PASS |
| `terminal_file_8tools` | `-t terminal,file` | 8 | **5,619** | 13,333.3 | 421.4 | 17.9 | **14,881.5** (14.9 s) | ✅ PASS |
| `file_4tools` | `-t file` (コールド) | 4 | **4,316** | 10,362.4 | 416.5 | 17.1 | **11,830.7** (11.8 s) | ✅ PASS |
| `file_4tools_ignore_rules` | `-t file --ignore-rules` (KV ヒット) | 4 | **4,316** | **76.2** | 56,640.4 (cached) | 23.3 | **1,413.3** (1.41 s) | ✅ PASS |
| `gateway_minimal_0tools` | Gateway 直接（ツールなし基準） | 0 | **31** | 201.3 | 154.0 | 25.7 | **295.7** (0.30 s) | ✅ PASS |

> \*1 `default_19tools` は出力がわずか `"OK"`（2 トークン）のため、`wall - prefill` に HTTP/SSE オーバヘッドが含まれ見かけの Decode が低く算出されている（長文デコード時は Stage 2〜4 で 23〜67 tok/s）。
> **重要知見**:
> - デフォルト 19 ツール（11,303 tok）は `-t file`（4,316 tok）の **2.62 倍**のプロンプト長となり、コールドプリフィルが **30.5 秒 vs 10.4 秒** と約 3 倍重い。
> - 同じツールセットを継続使用すれば Kapitsa のスロット内 KV プレフィックスキャッシュが効き、2 回目以降の TTFT は **76.2 ms**（約 **136 倍高速化**）、Hermes CLI 往復全体で **1.41 秒** まで短縮される。

---

### 3.2 Stage 2: 実 Hermes 機能テスト（4/4 PASS — 100%）

すべて実 `hermes -p aar-local chat -t file --format stream-json -Q` 経由で実行。

| ケース | 内容 | 実ツール実行 | 全体 Wall (ms) | 内訳・検証結果 | 判定 |
|---|---|---|---:|---|---|
| `s2_ja_office_qa` | 日本語社内メモの 3 点要約 + 必須事実 4 点確認 | — | 14,192.6 | 直前の 0-tool 直接呼び出し後のコールドプリフィル含む。`AAR-2026`, `佐藤`, `6 GiB`, `12月15日` 全一致 | ✅ PASS |
| `s2_ja_json_extract` | 日本語議事録 → 厳格 JSON 抽出（5 キー型検証） | — | **3,655.6** | KV ヒット。`project`/`owner`/`budget_gib: 6`/`deadline: 2026-12-15`/`risks[]` 完全一致 | ✅ PASS |
| `s2_tool_call_loop` | 実 `read_file` ツール呼び出し → 実行 → 日本語回答 | `read_file` | **3,924.7** | 2 ターン往復で `INC-2026-8841`, `Tanaka`, `MITIGATED` を正確に読み取り回答 | ✅ PASS |
| `s2_multiturn_3turns` | `--continue` による 3 ターン文脈維持（4 事実記憶→統合回答） | — | **5,345.2** (3T 合計) | Turn 1: **2.07 s** / Turn 2: **1.45 s** / Turn 3: **1.83 s**。`ALPHA-77`, `4.2GiB`, `鈴木`, `2026-12-20` 完全再現 | ✅ PASS |

---

### 3.3 Stage 3: 同時バースト負荷試験（C2 & C3 → `max_concurrency=1` 直列キュー）

実 `hermes -p aar-local chat -t file` プロセスを同時に 2 本（C2）、3 本（C3）並列投入。

| バースト条件 | 成功率 | バースト全体完了 (ms) | 個別 Wall (ms) | 観測最大並列数 | 最終 Queue Wait (ms) | エラー / Timeout | Peak RSS (`phys_footprint`) | Swap 増分 (Δ) | 電力 (Chip / Sys) | エネルギー (Sys J/req) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| **C2 Burst (2 同時)** | **2/2 (100%)** | **7,931.6** (7.9 s) | `5,156 / 7,925` | `1` (厳守) | 3,825.3 | `0 / 0` | 3,987.1 MiB | **-16.0 MiB** | 11.26 W / 23.87 W | **95.5 J/req** |
| **C3 Burst (3 同時)** | **3/3 (100%)** | **12,508.8** (12.5 s) | `3,865 / 8,939 / 12,507` | `1` (厳守) | 7,469.7 | `0 / 0` | 3,987.6 MiB | **+0.0 MiB** | 12.01 W / 26.38 W | **110.0 J/req** |

- **ポイント**: `AdaptiveComputeScheduler` が `max_observed_concurrency=1` を厳守したため、C2・C3 ともに **メモリ帯域スラッシング・スワップ増加が一切発生しなかった**（C2 `-16.0 MiB`, C3 `+0.0 MiB`, メモリ圧迫率ピーク `76.0%`）。
- さらに `-t file` の共通プレフィックスが Kapitsa 単一スロットの KV キャッシュに維持されたため、3 同時リクエストでも **12.5 秒で全件完了**した。
- **注意点**: 異なるツールセット（例: `default` 19 ツールと `-t file`）が混在して毎回 KV スロットを追い出す最悪ケースの C3 バーストでは、1 リクエストあたり 10〜30 秒のプリフィルが直列に積み上がり **最大 65〜95 秒** 待機する可能性がある（`request_timeout_seconds: 180` 設定を推奨）。

---

### 3.4 Stage 4: 連続ソーク試験（10 連混合リクエスト — 9/10 検証合格, 10/10 HTTP 200）

| # | ケース | 種類 | Prompt tok | TTFT (ms) | Decode (tok/s) | Wall (ms) | 実ツール / 補正 | 判定 |
|---|---|---|---:|---:|---:|---:|---|---|
| 01 | `soak_01_ja_qa` | Hermes (`-t file`) | 4,338 | 317.1 | 26.3 | 7,325.7 | — | ✅ PASS |
| 02 | `soak_02_ja_json` | Hermes (`-t file`) | 4,362 | 544.3 | 50.2 | 2,418.8 | — | ✅ PASS |
| 03 | `soak_03_read_file_tool` | Hermes (`-t file`, `offset=2, limit=2`) | 4,531 | 929.5 | 51.3 | 4,165.4 | `read_file` | ✅ PASS |
| 04 | `soak_04_search_files_tool` | Hermes (`-t file`) | 4,449 | 791.1 | 30.1 | 5,211.4 | `search_files` | ❌ FAIL \*2 |
| 05 | `soak_05_terminal_readonly` | Hermes (`-t terminal,file`, `uname -m`) | 5,704 | 298.8 \*3 | 31.2 | 16,010.4 | `terminal` (`arm64`) | ✅ PASS |
| 06 | `soak_06_mt_turn1` | Hermes (`--continue` Turn 1) | 4,347 | 10,992.1 | 26.3 | 12,412.1 | — (ツール切替後コールド) | ✅ PASS |
| 07 | `soak_07_mt_turn2` | Hermes (`--continue` Turn 2) | 4,378 | **235.2** | **50.6** | **1,581.0** | — (KV ヒット) | ✅ PASS |
| 08 | `soak_08_mt_turn3` | Hermes (`--continue` Turn 3) | 4,421 | **268.4** | **60.4** | **1,740.0** | — (KV ヒット) | ✅ PASS |
| 09 | `soak_09_gateway_bool_coercion` | Gateway 直接 (bool 引数ツール) | 318 | 1,462.5 | **67.6** | 2,285.3 | `create_incident_ticket` (**coerced=1**) | ✅ PASS |
| 10 | `soak_10_ja_summary` | Hermes (`-t file`) | 4,347 | 10,725.2 | 23.7 | 17,285.4 | — (直接呼び出し後コールド) | ✅ PASS |

- **Stage 4 集計**: 平均 **7.04 秒** / 中央値 **4.69 秒** / 最大 **17.29 秒**。`soak_09` で Kapitsa の文字列化 boolean (`"True"`) が AAR の `tool_coercion` によりライブで JSON `true` へ補正されること（`/aar/status` の `coerced_fields_total: 0 → 1`）も実証した。
- > \*2 **`soak_04_search_files_tool` 不合格の根本原因（4B モデルの引数判断）**: ランタイム・プロトコルエラーではない。Hermes は `search_files` を正常に呼び出し正常実行したが、日本語プロンプト「〜内の `'INC-2026-8841'` を検索し、一致したファイル名を答えて」に対し、4B モデルが本文検索（`target="content"`）ではなく**ファイル名検索（`target="files"`）**を選んで実行したため「該当ファイル名なし」と応答した。4B 級モデルに多モードツールを使わせる際の典型的な能力境界を示す重要な実測知見である。
- > \*3 `soak_05_terminal_readonly` の `ttft=298.8 ms` は 2 ターン目（`terminal` 実行結果を受け取った後の最終応答）の値。1 ターン目のツール切替（`-t file` → `-t terminal,file`, 5,704 tok）コールドプリフィルを含めた往復全体が `16.01 s`。

---

### 3.5 `macmon` ハードウェアテレメトリ総合表（全 4 ステージ・360 サンプル連続計測）

| 指標 | Stage 1 (Probe) | Stage 2 (Functional) | Stage 3 (C2) | Stage 3 (C3) | Stage 4 (10-Req Soak) | **全体 (180.0 s)** |
|---|---:|---:|---:|---:|---:|---:|
| 計測時間 / サンプル数 | 61.0 s / 122 | 27.0 s / 54 | 8.0 s / 16 | 12.5 s / 25 | 70.5 s / 141 | **180.0 s / 360** |
| Peak Kapitsa RSS (`ri_phys_footprint`) | 3,947.0 MiB | 3,986.7 MiB | 3,987.1 MiB | 3,987.6 MiB | **4,002.5 MiB** | **4,002.5 MiB (3.91 GiB)** |
| Peak `gpu_mem_in_use` | 4,111.9 MiB | 4,085.2 MiB | 3,788.5 MiB | 3,957.7 MiB | **4,331.3 MiB** | **4,331.3 MiB (4.23 GiB)** |
| メモリ圧迫率 (平均 / ピーク) | 71.0% / 77.0% | 72.2% / 77.0% | 72.8% / 75.0% | 74.1% / 76.0% | 72.6% / **78.0%** | **72.1% / 78.0%** |
| Host Swap 増分 (`end - start`) | +270.4 MiB | +62.8 MiB | **-16.0 MiB** | **+0.0 MiB** | **-73.3 MiB** | **+220.0 MiB** |
| SSD 書込量 (`disk_write`) | 447.1 MB | 150.1 MB | 7.3 MB | 63.1 MB | **135.4 MB** | **805.4 MB** |
| CPU 電力 (平均 / ピーク) | 2.17 W / 8.83 W | 1.97 W / 6.44 W | 2.19 W / 8.83 W | 2.37 W / 12.89 W | 1.70 W / 8.32 W | **1.98 W / 12.89 W** |
| GPU 電力 (平均 / ピーク) | 8.10 W / 10.05 W | 7.27 W / 9.87 W | 6.85 W / 8.17 W | 7.23 W / 8.11 W | 7.81 W / 10.12 W | **7.70 W / 10.12 W** |
| ANE 電力 (平均 / ピーク) | **4.60 W / 7.85 W** | 2.16 W / 7.58 W | 0.04 W / 0.26 W | 0.08 W / 0.40 W | 2.72 W / **7.99 W** | **2.96 W / 7.99 W** |
| Chip 電力 (平均 / ピーク) | 16.68 W / 22.51 W | 13.05 W / 21.56 W | 11.26 W / 14.58 W | 12.01 W / 17.58 W | 14.08 W / 22.35 W | **14.49 W / 22.51 W** |
| System 電力 (平均 / ピーク) | 28.09 W / 33.51 W | 25.09 W / 31.01 W | 23.87 W / 26.44 W | 26.38 W / 29.95 W | 26.28 W / 31.53 W | **26.57 W / 33.51 W** |
| エネルギー効率 (Chip / Sys J/成功) | 203.5 / 342.7 J | 88.2 / 169.4 J | 45.1 / 95.5 J | 50.1 / 110.0 J | 110.3 / 205.9 J | **113.4 / 207.9 J** |

---

## 4. Phase 3 で発見・修正した実運用課題まとめ

### 4.1 Hermes ↔ AAR Gateway OpenAI 互換性修正（`src/aar/` に実装・単体テスト済）
1. **マルチターン・ツール実行履歴の欠落修正** (`src/aar/adapters/base.py`, `src/aar/gateway/server.py`, `src/aar/adapters/openai_compat.py`):
   - 従来の `Message` モデルが `assistant.tool_calls` および `tool.tool_call_id` / `name` を保持しておらず、2 ターン目のツール結果返送時に文脈が失われる問題を `Message.to_openai_dict()` で解消。
2. **`developer` ロール & `reasoning_effort` 対応**:
   - `developer` ロールを `system` へ正規化し、`reasoning_effort: "none"` 等を `chat_template_kwargs.enable_thinking` へ自動マッピング。`tool_choice` / `stop` / `top_p` も安全に転送。
3. **無指定時 `max_tokens` デフォルト引き上げ (`512 → 2048`)**:
   - Hermes は既定で `max_tokens` を送らないため、512 トークン上限による日本語要約・JSON 出力の途中切れを防止。
4. **上流 4xx エラー透過伝搬 (`400 context_length_exceeded` を `502` に隠蔽しない)**:
   - `AdapterError.status_code` を導入し、上流 4xx は 4xx のまま返却して Hermes の自動コンテキスト圧縮を起動可能にした。
5. **Ollama 互換 `POST /api/show` + Kapitsa `--context 65536` 対応 + `prefill_ms` 抽出**:
   - Hermes 起動時のローカルコンテキスト長探索へ実設定値（`65536`）を返し、非ストリーミング時も `usage.kapitsa.prefill_ms` から正確な `ttft_ms` / 純粋 `decode_tok_s` を算出するよう改善。SSE ツール呼び出し時の `finish_reason="tool_calls"` 正規化も追加。

### 4.2 macOS TCC (`kTCCServiceSystemPolicyRemovableVolumes`) の運用知見（Mac mini + 外付け USB SSD）
実機検証で以下の macOS 固有挙動を確認した：
1. **`xpcproxy` の `StandardOutPath` / `StandardErrorPath` 制約**:
   - LaunchAgent plist の `StandardOutPath`/`StandardErrorPath` を外付け USB ボリューム（`/Volumes/SSD480/...`）に向けると、プロセス起動前の `xpcproxy` が `kTCCServiceSystemPolicyRemovableVolumes` で即拒否され **exit 78 (`EX_CONFIG`)** となる。
   - **対策**: `deploy/launchd/com.aoifuture.aar-gateway.plist.template` では軽量ログのみ `~/Library/Logs/com.aoifuture.aar-gateway.{out,err}.log`、軽量 SQLite DB を `~/Library/Application Support/aoi-adaptive-runtime/aar_context.db` へ配置し、GB 級のモデル重み・キャッシュ（`HF_HOME`, `KAPITSA_HOME`, `UV_CACHE_DIR`, `kapitsa` バイナリ）は `/Volumes/SSD480/aar-eval/` へ厳格隔離した。
2. **LaunchAgent 配下バイナリの初回 TCC 許可**:
   - `launchd` から起動された `python3.12`（`~/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/bin/python3.12`）および `kapitsa` が `/Volumes/SSD480/aar-eval/` を読む際、macOS TCC が初回のみ `AUTHREQ_PROMPTING`（リムーバブルボリューム許可ダイアログ）で一時停止する。
   - **運用手順**: 初回のみ macOS の許可ダイアログで「許可」をクリックするか、「システム設定 → プライバシーとセキュリティ → ファイルとフォルダ（またはフルディスクアクセス）」で両バイナリを許可してから `./scripts/install-launchd.sh` を実行する。
3. **Hermes マルチプレックスゲートウェイ (`ai.hermes.gateway`) 側の外付け SSD 制約**:
   - `ai.hermes.gateway.plist` も LaunchAgent として稼働しているため、`hermes` の `read_file` ツールで `/Volumes/SSD480/` を読むと同一の TCC 許可待ちが発生する。ローカルワークスペース（`/Users/<user>/...`）配下のファイル読み取りは即座に完了する（実測 3.9 秒）。

---

## 5. 運用者向け推奨運用ガイド & フォールバック戦略

### 5.1 得意な用途（M1 16GB AAR に寄せて良い Hermes 負荷）
- **補助タスク・定型オフィス処理**（日本語要約、議事録→JSON 構造化、定型ドラフト作成、分類・タグ付け）
- **軽量ツールセット (`-t file`, `-t terminal,file`) でのファイル閲覧・単発チェック・マルチターン対話**（ウォーム KV 時 **1.4〜4.2 秒**、完全ローカル・API コスト 0 円・0 OOM）
- **軽度な並列バースト（C2〜C3）**（同一ツールセットなら 8〜13 秒で安全直列処理）

### 5.2 避けるべき用途 & フォールバック戦略
- **常時フル 19 ツール + 頻繁なツールセット切替**: コールドプリフィル 30.5 秒が頻発するため、定常プロファイルでは `-t file` または `-t terminal,file` を基本にする。
- **高難度設計・複雑な多段階デバッグ・大規模リファクタリング・曖昧な多機能ツール連鎖**（`soak_04` のような 4B 引数解釈ミスが起き得る領域）:
  - **ADR-001 Option C** に従い、AAR 側は `--tier2-remote-url` で高 RAM ピア（M5 Max）またはクラウドへオフロードする。
  - 既存の本番 Hermes プロファイル（`default` / `engineer` / `ops` 等）は現行クラウドモデルを維持し、**ローカル試行・オフライン補助・定型バッチ用途は専用プロファイル `aar-local`（`hermes -p aar-local chat -t file ...`）へ分離運用**することを推奨する。

### 5.3 すぐ使える実行コマンド例

```bash
# 1. 初回のみ: macOS システム設定で uv python3.12 と kapitsa にリムーバブルボリューム許可を付与後、LaunchAgent を導入
./scripts/install-launchd.sh

# 2. 稼働確認
curl -fsS http://127.0.0.1:18090/health
curl -fsS http://127.0.0.1:18090/aar/status | jq '{active_tier, tier1_context_tokens, requests, memory}'

# 3. 専用 Hermes プロファイル 'aar-local' で実行（推奨: 軽量ツールセット -t file / -t terminal,file）
hermes -p aar-local chat -t file -q "この議事録を日本語3行で要約してください。"
hermes -p aar-local chat -t terminal,file -c daily-ops --create-if-missing

# 4. 停止・アンインストールが必要な場合
./scripts/uninstall-launchd.sh
```
