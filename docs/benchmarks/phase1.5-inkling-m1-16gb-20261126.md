# AOI Adaptive Runtime (AAR) Phase 1.5 実測評価レポート — Inkling-2-Mini (IQ2_XXS) vs Qwen3.5-4B (Kapitsa ANE ON) Go/No-Go 検証

- **実施日**: 2026-11-26 (JST)
- **対象ハードウェア**: Mac mini (Apple M1, 8C CPU / 8C GPU / 16C ANE, 16 GiB Unified Memory, メモリ帯域 68 GB/s, macOS 27.3 / Darwin 27.3.0)
- **目的**: Phase 1 で提案した **Option A（単体 M1 16GB での排他オンデマンド `Inkling-2-Mini` Q2/IQ2 起動）** の実機 Go/No-Go 判定を行い、Phase 1 の基準ランタイム **Kapitsa ANE ON (`Qwen3.5-4B 4-bit`)** とオフィス業務および難問推論タスクで直接比較し、`ADR-001` を確定する。
- **生データ・テレメトリ保存先（外部 SSD 隔離領域）**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/`
- **システム隔離確認**:
  - `/opt/homebrew/bin/llama-server`・LaunchAgents・常駐サービス（`afm-worker`, `hermes`, `Orca`, `oMLX`）は完全無改変。
  - すべてのバイナリ・モデル・ログを `/Volumes/SSD480/aar-eval/` へ隔離し、サーバは `127.0.0.1:18080` に常に 1 プロセスのみバインド・終了後のポート解放を全条件で検証済み。

---

## 1. エグゼクティブサマリー & 最終 Go/No-Go 判定

### 最終判定: **Option A = NO-GO（却下） → Option C（ハイブリッド 2 層アーキテクチャ）を正式採択**

| Phase 1.5 採用ゲート (Option A) | 必達基準 | `Inkling-2-Mini-UD-IQ2_XXS` 実測 | 判定 |
|---|---|---|---|
| **Gate 1: スワップ収束 & SSD 書込** | 実行中スワップ収束 かつ `disk_write < 1,536 MB/run` | 実行中スワップ **+1,915.5 MiB**（ピーク **+3,398.8 MiB**, 総量 **15.96 GiB**）、メモリ圧迫 **89.3% 平均 / 99.0% ピーク**、SSD 書込 **83,988.0 MB (83.99 GB / run)**（基準の **54.7 倍超過**） | **FAIL ❌** |
| **Gate 2: 生成速度 (Decode)** | 純粋 Decode `>= 12.0 tok/s` | 全体 **5.41 tok/s**（純粋 **5.46 tok/s**, 範囲 `4.65–6.28 tok/s`）。4K プリフィル **23.4 tok/s (178.9秒)**、8K プリフィル **16.8 tok/s (460.0秒 = 7分40秒)** | **FAIL ❌** |
| **Gate 3: 品質向上 & 日本語/JSON 無破綻** | 難問で 4B を明確に上回り、オフィス業務で破綻なし | 難問厳格合格 **2/5 (40%)** vs 4B **1/5 (20%)**（中身は 4〜5/5 相当を正確に導出、2-bit による日本語・JSON 破綻なし）。一方、per-request の思考無効化が効かずオフィス業務は `max_tokens` 内で思考切れ **1/5 (20%)**、難問 1 問にも **7 分超** を要し実運用不可 | **FAIL ❌** (知能優位は実証、運用破綻) |

### 3 行でわかる本実験の核心
1. **知能面では 26.4B-A3.4B (Tier-2) の価値を明確に実証した**: 難問推論スイート（`phase15_hard_tasks.jsonl`）で `Qwen3.5-4B` (非思考) が **1/5 (20%)**（計算破綻・制約違反・デッドロック未解消・誤検知）、`Qwen3.5-4B` (思考 ON) が **0/5 (0%)**（全問 3,072 tok 思考ループ）に沈んだのに対し、`Inkling-2-Mini` は最小 2-bit 量子化（`UD-IQ2_XXS`, 2.60 bpw）でも日本語破綻なく厳格 **2/5 (40%)**、思考内/出力途中を含めれば **4〜5/5 相当の正解** を導出した。
2. **しかし Apple M1 (16GB) 標準オフィス機では物理メモリ・帯域・SSD 耐久の壁で完全に破綻した**: `UD-IQ2_XXS`（7.90 GiB）単体でも Metal GPU 実使用量が **9.52〜10.09 GiB** に達し、常駐オフィスアプリと競合して **メモリ圧迫 99%・ホストスワップ 16.0 GiB・SSD 書込 84.0 GB（43分間）・内蔵 `/` 空き容量 17→13.1 GiB 逼迫** という深刻なスラッシングを誘発。CPU がページング処理で **10.13 W** 消費する一方 GPU は **2.68 W** まで飢餓し、Decode **5.41 tok/s**・8K プリフィル **7分40秒**・消費電力量 **23,527.5 J/成功タスク**（4B Kapitsa ANE ON の **約 60 倍**）へ崩壊した。
3. **結論**: `UD-IQ2_XXS` (7.90 GiB) が既に M1 16GB の物理限界を超過しているため、より大きい `UD-Q2_K_XL` (8.51 GiB) の追加検証は不要（SSD 保護のため打ち切り）と判断した。M1 16GB の正式アーキテクチャは **Option C（Tier-1: ローカル常駐 Kapitsa ANE ON `Qwen3.5-4B` ＋ Tier-2: AAR `CapabilityRouter` 経由で M5 Max / 高 RAM ピア機またはクラウドへオフロード）** として `ADR-001` に確定する。

---

## 2. 実験環境・バイナリ・モデル・プロヴェナンス

### 2.1 使用バイナリ & モデル検証（SHA256）

| コンポーネント | バージョン / 出典 | ローカル隔離パス | サイズ | SHA256 |
|---|---|---|---|---|
| **llama.cpp 配布アーカイブ** | `b12751` (2026-11-25, commit `532d67426`) | `/Volumes/SSD480/aar-eval/downloads/llama-b12751-bin-macos-arm64.tar.gz` | 16.0 MiB | `d6b2790ee9a8f528016976d8f23c0fcbd6310dd739538d0c00088805ef52a490` |
| **隔離 `llama-server`** | `1.0.0-dev (build 12751, 532d67426)` | `/Volumes/SSD480/aar-eval/llama-cpp-inkling/llama-b12751/llama-server` | — | `e47d6ac4e5b8b7bc930b4203745cbc3b51996045c8b0e125577b2ff71a574080` |
| **Inkling-2-Mini GGUF** | `unsloth/Inkling-2-Mini-GGUF` (`UD-IQ2_XXS`, 2.60 bpw) | `/Volumes/SSD480/aar-eval/models/Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,486,237,632 B (7.903 GiB) | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` |
| **Kapitsa バイナリ** | `kapitsa 0.2.40` (`d1861ef`, Apache-2.0) | `/Volumes/SSD480/aar-eval/kapitsa-bin/kapitsa-0.2.40-darwin-arm64/kapitsa` | — | `af08f7260550a9cea5a38a2af7245c9b2ffa90c89c7b47c9e8ec3bd8de178c57` |
| **Qwen3.5-4B 4-bit** | `nace-ai/Qwen3.5-4B-MLX` (`6197a22bd51e`) | `/Volumes/SSD480/aar-eval/kapitsa-home/` | 3,034,301,160 B (2.826 GiB) | `7918aaa709154deabab9d92cac5012bb96c01ef5d94370dcb4bf58b29655532a` |

### 2.2 `b12751` の `inkling2_loop` 対応 & GGUF メタデータ検証
- `llama-cli --list-devices`: `MTL0: Apple M1 (12124 MiB, 12123 MiB free)` を確認。
- `libllama.1.0.0.dylib` シンボル検証: `llama_model_inkling2`, `llama_model_inkling2_loop` (`src/models/inkling2-loop.cpp`) のネイティブ組み込みを確認。
- **HF リポジトリ構造確認**: `unsloth/Inkling-2-Mini-GGUF` のルート `Inkling-2-Mini-UD-IQ2_XXS.gguf` と `Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file` は LFS OID (`2f953a44...`)・サイズ (`8,486,237,632 B`) ともに **100% バイト同一**であることを確認済み（`UD-Q2_K_XL` も `b4284160...` / `9,138,716,608 B` で同一）。
- **モデルロード内訳（`llama-server -lv 4` 実測）**:
  - `offloaded 49/49 layers to GPU`（物理 24 層 / ループ展開後 48 層＋出力層すべて `MTL0` オフロード）
  - `MTL0` 内訳: 重み **7,847 MiB** + KV キャッシュ（8K, `q8_0`/`q4_0`, 非 SWA 8 層 104 MiB + SWA 40 層 97.5 MiB + RS/Rot 7.4 MiB）**208 MiB** + 計算グラフ **1,007 MiB** = **合計 9,062 MiB (8.85 GiB)**（`macmon` の `gpu_mem_in_use` ピーク **9,749.5 MiB = 9.52 GiB**）。

### 2.3 起動コマンド（厳密再現用）
- **Inkling-2-Mini (`inkling_iq2_xxs`)**:
  ```bash
  HF_HOME=/Volumes/SSD480/aar-eval/hf-cache \
  /Volumes/SSD480/aar-eval/llama-cpp-inkling/llama-b12751/llama-server \
    -m /Volumes/SSD480/aar-eval/models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
    -ngl 99 -np 1 -c 8192 -ctk q8_0 -ctv q4_0 -fa on \
    --host 127.0.0.1 --port 18080
  ```
- **Qwen3.5-4B 4-bit (`qwen4b_kapitsa_nothink` / `qwen4b_kapitsa_think`)**:
  ```bash
  KAPITSA_HOME=/Volumes/SSD480/aar-eval/kapitsa-home HF_HOME=/Volumes/SSD480/aar-eval/hf-cache \
  /Volumes/SSD480/aar-eval/kapitsa-bin/kapitsa-0.2.40-darwin-arm64/kapitsa serve \
    --model 4b --private --local --host 127.0.0.1 --port 18080 \
    --disk-cache 0 --context 8192 --slots 1 --idle-unload 0 --mem-budget 6 --dflash none
  ```
  （`nothink` は `chat_template_kwargs={"enable_thinking": false}`, `max_tokens=1024`、`think` は `enable_thinking=true`, `max_tokens=3072`、`temperature=0.0` 共通）

---

## 3. 横並び実測比較

### 3.1 オフィス業務スイート（`benchmarks/tasks/phase1_office_tasks.jsonl`, Concurrency=1）

Phase 1 の Kapitsa ANE ON 実測ベースラインと、今回実測した `Inkling-2-Mini (UD-IQ2_XXS)` の直接比較：

| 指標 | Inkling-2-Mini (`UD-IQ2_XXS`, llama.cpp b12751) | Qwen3.5-4B Kapitsa ANE ON (`--dflash auto`, Phase 1) | Qwen3.5-4B Kapitsa ANE ON (`--dflash none`, Phase 1) |
|---|---:|---:|---:|
| **コールドロード時間** | **53.13 秒** (`mmap`) / 30.65–37.16 秒 (`-lm none`) | ~10 秒 | ~9–10 秒 |
| **Office 合格率 (C1)** | 1/5 (20.0%) \*1 | 8/10 (80.0%) \*2 | 4/5 (80.0%) \*2 |
| **Office 平均品質スコア** | 0.2000 \*1 | **0.9333** | **0.9333** |
| **Office スループット (成功/時)** | **3.42 tasks/hr** | **239.04 tasks/hr** (**70x**) | 192.86 tasks/hr (**56x**) |
| **中央値 TTFT (ms)** | 27,832.0 ms (27.8 秒) | **2,988.6 ms** (3.0 秒) | 3,077.0 ms (3.1 秒) |
| **4K Prefill (tok/s / TTFT)** | **23.38 tok/s** (178.94 秒) | **492.37 tok/s** (7.57 秒) | 410.38 tok/s (9.09 秒) |
| **8K Prefill (tok/s / TTFT)** | **16.80 tok/s** (460.01 秒 = **7分40秒**) | **460.51 tok/s** (15.09 秒) | 357.65 tok/s (19.44 秒) |
| **純粋 Decode 速度 (tok/s)** | **5.47 tok/s** (`4.65–6.28`) ❌ | **38.6 tok/s** (`28–51`) | **39.7 tok/s** (`21–60`) |
| **実 `ri_phys_footprint` (Peak)** | 1.80 GiB (`mmap`見かけ) / **8.70 GiB (`-lm none`実体)** \*3 | 4.82 GiB (4,934.5 MiB) | **4.02 GiB** (4,120.1 MiB) |
| **Peak `gpu_mem_in_use` (`macmon`)** | **9,749.5 MiB (9.52 GiB)** ❌ | 4,774.9 MiB (4.66 GiB) | ~3,680 MiB (3.59 GiB) |
| **実行中 Swap Δ (MiB)** | **+1,214.2 MiB** (起動前比 +3,752 MiB) ❌ | **-32.0 MiB** (全体 -186.9) | **-846.4 MiB** |
| **メモリ圧迫率 (平均 / ピーク)** | **89.1% / 92.0%** ❌ | 69.0% / 77.0% | ~55% / 66% |
| **SSD 書込 `disk_write` (MB)** | **28,904.3 MB (28.90 GB)** ❌ | **118.7 MB** (C1) / 185.4 MB (全体) | **190.0 MB** (C1) / 249.6 MB (全体) |
| **CPU / GPU / ANE 電力 (平均 W)** | **9.15 W** / 2.99 W / 0.00 W | 0.95 W / 8.87 W / **2.79 W** | ~1.0 W / 7.83 W / **2.20 W** |
| **System 消費電力量 (J / 成功タスク)** | **27,607.4 J/task** ❌ | **392.6 J/task** (**70x 高効率**) | 529.0 J/task |

> **注釈**:
> - **\*1 Inkling-2-Mini の Office 1/5**: `p1-tool-ops-triage` はネイティブ `tool_calls` で `notify_oncall: true`（正確な JSON boolean 型）を含む **品質 1.00** を達成した。残る 4 タスクは、per-request の `"enable_thinking": false` / `"reasoning_effort": "none"` 指定にもかかわらず `llama-server b12751` が Inkling-2-Mini の `<|content_thought|>` 出力を抑止できず、`max_tokens=384..512` を思考のみで使い切り `text=""` となった（`reasoning_content` の内容自体は正確な日本語解析を行っており、2-bit 言語破綻ではない）。
> - **\*2 Kapitsa の Office 4/5 (8/10)**: Phase 1 記載の通り、ツール呼び出し以外の全 4 カテゴリは 100% 合格。ツール呼び出しのみ Kapitsa v0.2.40 の XML パーサが boolean を `"True"` と文字列化するバグで減点された。
> - **\*3 `mmap` 時の `ri_phys_footprint` 計測注意点**: macOS では `llama.cpp` デフォルト `mmap` のクリーンなファイルマップ重み（`MTL0_Mapped = 7,847 MiB`）が `ri_phys_footprint` に計上されず、`359–2,927 MiB` と大幅に過小表示される。対照検証として `-lm none` で匿名確保した場合の `ri_phys_footprint` はロード直後 **8,441.5 MiB (8.24 GiB)**・ピーク **8,905.8 MiB (8.70 GiB)** となり、`macmon` の `gpu_mem_in_use`（**9.52〜10.09 GiB**）と整合することを確認した。

---

### 3.2 難問推論・エージェント計画スイート（`benchmarks/tasks/phase15_hard_tasks.jsonl`, Concurrency=1）

4B モデルの限界と 26.4B-A3.4B の実力を直接測る 5 問の決定論的難問スイートでの全面対決：

| 指標 | Inkling-2-Mini (`UD-IQ2_XXS`, `reasoning_effort=low`, max 2048) | Qwen3.5-4B Kapitsa ANE ON (`--dflash none`, `enable_thinking=false`, max 1024) | Qwen3.5-4B Kapitsa ANE ON (`--dflash none`, `enable_thinking=true`, max 3072) |
|---|---:|---:|---:|
| **コールドロード / ANE Ready** | 53.13 秒 / N/A | **10.25 秒** / 32.16 秒 | **9.19 秒** / 9.19 秒 |
| **厳格自動採点 合格率 (Pass)** | **2/5 (40.0%)**（内容導出 4–5/5 相当） | 1/5 (20.0%) | 0/5 (0.0%)（全問思考ループ） |
| **平均品質スコア** | 0.4333（3問が末尾トークン切れ） | **0.5811**（全問完走・誤答多発） | 0.0000 |
| **5問合計所要時間 (Wall)** | **1,539.5 秒 (25分40秒)** | **46.8 秒** (**32.9x 高速**) | 285.5 秒 (4分46秒) |
| **スループット (成功タスク/時)** | 4.68 tasks/hr | **76.99 tasks/hr** (**16.5x**) | 0.00 tasks/hr |
| **中央値 TTFT (ms)** | 28,499.4 ms (28.5 秒) | **2,095.9 ms** (2.1 秒) | 2,169.2 ms (2.2 秒) |
| **平均 Prefill / Decode (tok/s)** | 32.42 / **5.45 tok/s** ❌ | **352.17 / 51.66 tok/s** | 344.16 / 56.53 tok/s |
| **Peak `ri_phys_footprint`** | 2.86 GiB (`mmap`) / **8.70 GiB (`-lm none`)** | **3,427.2 MiB (3.35 GiB)** | **3,593.0 MiB (3.51 GiB)** |
| **Peak `gpu_mem_in_use` (`macmon`)** | **9,399.4 MiB (9.18 GiB)** ❌ | **3,673.8 MiB (3.59 GiB)** | **3,682.9 MiB (3.59 GiB)** |
| **実行中 Swap (開始→ピーク→終了 / Δ)** | 14,122→**16,339**→14,864 (**+741.3 / ピーク +2,216.6 MiB**) ❌ | 13,671→13,671→11,251 (**-2,420.2 MiB**) ✅ | 11,219→11,219→10,351 (**-868.1 MiB**) ✅ |
| **メモリ圧迫率 (平均 / ピーク)** | **89.5% / 99.0%** ❌ | **52.0% / 55.0%** ✅ | **58.6% / 66.0%** ✅ |
| **SSD 書込 `disk_write` (MB)** | **55,083.4 MB (55.08 GB)** ❌ | **1,034.6 MB (1.03 GB)** ✅ | **804.1 MB (0.80 GB)** ✅ |
| **CPU / GPU / ANE 電力 (平均 W)** | **10.79 W** / 2.47 W / 0.04 W | 1.05 W / 8.26 W / **1.16 W** | 1.06 W / 8.69 W / 0.24 W |
| **総 System 消費電力量 (5問計)** | **42,961.6 J** | **1,164.2 J** (**-97.3%**) | 7,541.9 J |
| **System 消費電力量 (J / 成功タスク)** | **21,480.8 J/task** ❌ | **1,164.2 J/task** (**18.5x 高効率**) | N/A (0成功) |

### 3.3 難問 5 タスク別・定性＆定量内訳

| Task ID | 検証内容 | Qwen3.5-4B (非思考) | Qwen3.5-4B (思考 ON) | Inkling-2-Mini (`UD-IQ2_XXS`) |
|---|---|---|---|---|
| `p15-hard-ja-budget-opt` | 7施策・予算220万・18人日・前提/排他・最大価値の組合せ最適化 | ❌ `q=0.30` (210 tok, 7s)<br>制約違反解 `['P1','P2','P3','P5','P7']`（費用280万/24日）を出力 | ❌ `q=0.00` (3,072 tok)<br>思考ループで JSON 未出力 | ⚠️ `q=0.083` (2,048 tok, **423s**)<br>**唯一最適解 `["P2","P4","P5","P7"]` (200万/18日/価値122) と 19人日トラップを完全導出**。`rationale_ja` 末尾 ~15 tok で切断 |
| `p15-hard-py-async-audit` | `AsyncRequestCoalescer` の4大非同期バグ修正（6単体テスト実行） | ❌ `q=0.50` (425 tok, 10s)<br>構文は通るがテストで `TimeoutError`（セマフォデッドロック未解消） | ❌ `q=0.00` (3,072 tok)<br>思考ループでコード未出力 | ⚠️ `q=0.00` (2,048 tok, **402s**)<br>`reasoning_content` 内で `time.monotonic()`・`fut.set_exception`/`fut.exception()` 等の正確な修正コードを構築中にトークン上限到達 |
| `p15-hard-dep-triage-plan` | 矛盾する Slack 要望 vs SRE/Sec ポリシー解決・6手順計画 | ✅ **PASS 1.00** (378 tok, **8.3s**)<br>全 10 制約＋順序を完全クリア | ❌ `q=0.00` (3,072 tok)<br>思考ループで未出力 | ✅ **PASS 1.00** (711 tok, **163s**)<br>全 10 制約＋順序を完全クリア |
| `p15-hard-ja-policy-audit` | 日本語 12 条文から隠れ矛盾 3 ペア＋整合 6 条文を誤検知ゼロで抽出 | ❌ `q=0.65` (509 tok, 12s)<br>`第5条×第11条`を見落とし、`第2条×第3条`を誤検知 | ❌ `q=0.00` (3,072 tok)<br>思考ループで未出力 | ⚠️ `q=0.083` (2,048 tok, **424s**)<br>**矛盾3組 (`3×9, 4×10, 5×11`) を誤検知ゼロ・精確な日本語解説付きで全抽出**。`clean_clauses` 末尾 6 tok で切断 |
| `p15-hard-sre-rca-calc` | M1 6台クラスタ容量・オフロード費・99.9% SLA 多段計算 | ❌ `q=0.456` (214 tok, 6.9s)<br>`daily_local_capacity=211200` 等と算数破綻 | ❌ `q=0.00` (3,072 tok)<br>思考ループで未出力 | ✅ **PASS 1.00** (557 tok, **125s**)<br>全 9 数値（9600 / 960 / 16320円 / -1.8分 / 凍結）を完全一致 |

---

## 4. 深層原因分析（なぜ M1 16GB で Option A は物理的に成立しないのか）

### 4.1 9.5–10.1 GiB GPU 確保が招く「CPU スラッシング / GPU 飢餓」現象
- 本機（Apple M1 16GB）は常駐オフィスアプリ（Chrome / Orca / Spark / Hermes 等）稼働下で実効ワーキングセット ~6–7 GiB を消費している。
- `Inkling-2-Mini-UD-IQ2_XXS`（重み 7.90 GiB）をロードすると、KV キャッシュ（208 MiB）＋計算グラフ（1,007 MiB）を含め **`gpu_mem_in_use` が 9.52〜10.09 GiB** へ到達し、物理 RAM 16.0 GiB を完全に飽和させた（メモリ圧迫率 **89〜99%**、ホストスワップ **16.0 GiB**）。
- その結果、`macmon` テレメトリ上で極めて特徴的な異常電力プロファイルが観測された：
  - **正常稼働時（Kapitsa 4B）**: `CPU 1.05 W` / `GPU 8.26 W` / `ANE 1.16–2.79 W`（演算器がフル稼働）。
  - **スラッシング時（Inkling-2-Mini）**: **`CPU 10.13 W`（ピーク 16.9 W）** / **`GPU 2.68 W`**（macOS VM 圧縮・ページングが CPU を占有し、GPU がメモリ待ちで 7 割以上遊休）。
- **対照実験（`mmap` vs `-lm none`）による SSD 保護上の重要知見**:
  - `-lm none`（重みを匿名 Metal ヒープへ展開）ではコールドロードが 30.7〜37.2 秒へ短縮し、`ri_phys_footprint` も実態通りの **8.70 GiB** を示したが、メモリ圧迫時に重みページが内蔵 SSD のスワップファイルへ書き出され、**わずか 200 秒で 23.98 GB（~120 MB/s）の SSD 破壊的書込**が発生した（アーカイブ: `diag_lm_none_partial_summary.json`）。
  - デフォルト `mmap` でも計算バッファ・KV・他アプリの大規模退避が止まらず、10 タスク（43.2 分）で **83.99 GB（平均 ~32 MB/s）の SSD 書込**が発生し、内蔵 APFS コンテナ空き容量がスワップファイル膨張で一時 **17 GiB → 13.1 GiB** まで減少した。

### 4.2 なぜ `UD-Q2_K_XL` (8.51 GiB) を未実施としたか
- 最小現実候補 `UD-IQ2_XXS` (7.90 GiB) の時点で、既に **メモリ圧迫 99%・ホストスワップ 16.0 GiB・SSD 書込 84.0 GB・Decode 5.41 tok/s** という完全な物理上限突破が観測された。
- `+652 MiB` 大きい `UD-Q2_K_XL` (8.51 GiB) はさらに GPU メモリを ~10.2–10.7 GiB へ押し上げ、スラッシング悪化・内蔵 `/` 枯渇・SSD 摩耗リスクのみを高め、Gate 1/2 を通過する可能性は物理的にゼロである。したがって **`UD-IQ2_XXS` が M1 16GB での実測上の天井であり、それすら日常オフィス機では NO-GO** と結論づけた。

### 4.3 推論モデル固有のトークン予算・速度相乗問題
- `Inkling-2-Mini` は設計上、難問で **1,500〜3,000 トークンの思考 (`reasoning_content`)** を必要とする。
- M1 16GB の **5.4 tok/s** では 2,500 トークン生成だけで **約 7.7 分**、8K コンテキスト読込（**7.7 分**）と合算すると **1 リクエスト完了に 15 分超**を要する。一方、同じ `Inkling-2-Mini` を M5 Max（高メモリ帯域・大容量 RAM）上で Kapitsa NVFP4 として稼働させれば、2-bit 量子化もスワップも不要で数十 tok/s・数秒 TTFT で無劣化動作する。

---

## 5. 標準オフィス機（M1 16GB）向け実運用オプション最終判定

| オプション | 概要 | 実測に基づく最終評価 | 採否 |
|---|---|---|---|
| **Option A** | 単体 M1 16GB で 4B 常駐 ＋ 排他オンデマンド `Inkling-2-Mini` (`UD-IQ2_XXS`) 起動 | コールドロード 53s、Decode 5.4 tok/s、8K TTFT 460s、メモリ圧迫 99%、SSD 書込 84 GB/run（ゲート 55 倍超過）、23.5 kJ/task。業務・SSD 耐久の双方で実運用不可。 | **却下 (NO-GO)** |
| **Option B** | GUI 全停止の夜間ヘッドレス専有モードで `Inkling-2-Mini` (`UD-IQ2_XXS`) 実行 | スワップ圧迫は軽減できるが、M1 68 GB/s 上の 48 ループ層構造による低速（~6–8 tok/s、8K 数分）は解消せず、日中業務には使えない。完全オフライン夜間バッチ限定の**任意実験オプション**に留める。 | **非推奨（任意実験枠のみ）** |
| **Option C (本命)** | **M1 16GB ローカル常駐 4B（Kapitsa ANE ON）＋ 高 RAM ピア機（M5 Max 等）またはクラウドへの Tier-2 オフロード** | M1 上は常に **3.35–4.82 GiB / スワップ Δ≤0 / 392–529 J/task / 38–52 tok/s** で軽快・SSD 安全に 85–90% の日常業務を完結。4B が破綻する多制約最適化・複雑コード監査・多段計算のみ AAR `CapabilityRouter` が Tier-2 へ昇格し、無劣化・高速に解決。 | **正式採択 (GO → ADR-001)** |

---

## 6. 生成成果物一覧

- **リポジトリ内成果物（`feature/phase15-inkling-eval`）**:
  - `benchmarks/tasks/phase15_hard_tasks.jsonl` — 決定論的自動採点付き 難問推論・エージェント計画 5 タスク
  - `benchmarks/phase15_inkling_eval.py` — Phase 1.5 隔離ベンチマークランナー・決定論的難問採点器・Go/No-Go ゲート評価器
  - `tests/test_phase15_eval.py` — 難問タスク・正誤判定・ゲート評価・隔離不変条件の単体テスト
  - `docs/benchmarks/phase1.5-inkling-m1-16gb-20261126.md` — 本評価レポート
  - `docs/adr/ADR-001-m1-16gb-runtime-architecture.md` — Phase 1 + Phase 1.5 実測に基づく正式アーキテクチャ決定記録
- **外部 SSD 生データ・ログ・コピー**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/inkling_iq2_xxs_{office,hard}_{tasks,responses}.jsonl`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/inkling_iq2_xxs_{macmon.jsonl,summary.json}`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/qwen4b_kapitsa_{nothink,think}_{hard_tasks.jsonl,hard_responses.jsonl,macmon.jsonl,summary.json}`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/diag_lm_none_partial_summary.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/phase15_comparison_summary.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/phase15_gate_verdict.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/report.md`
