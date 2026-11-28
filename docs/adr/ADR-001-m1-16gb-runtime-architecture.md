# ADR-001: Apple M1 (16GB) 向け AAR 推論ランタイム・2 層ルーティングアーキテクチャ

- **Status**: Accepted
- **Date**: 2026-11-26
- **Owner**: AOI Adaptive Runtime (AAR) Engineering
- **Related**:
  - [Phase 0 Checklist](../phase0-checklist.md)
  - [Phase 1 Baseline Report (4-Runtime Comparison)](../benchmarks/phase1-m1-16gb-20261126.md)
  - [Phase 1.5 Go/No-Go Report (Inkling-2-Mini vs Qwen3.5-4B)](../benchmarks/phase1.5-inkling-m1-16gb-20261126.md)

---

## Context

AOI Adaptive Runtime (AAR) は、常駐オフィスアプリ（Chrome / Orca / Spark / Hermes 等）が稼働中の **Mac mini (Apple M1, 8C CPU / 8C GPU / 16C ANE, 16 GiB Unified Memory, 帯域 68 GB/s)** を初期ターゲットとして、以下の厳格なハードウェア・運用制約下でローカル AI エージェントを安定稼働させる必要がある。

1. **メモリガードレール**: 推論関連物理フットプリント `<= 6.0 GiB`（6,144 MiB）、および実行中の**持続的スワップ増加なし**（`swap_delta_mib <= 256 MiB`, SSD スラッシングゼロ）。
2. **ストレージ隔離**: 内蔵 `/` 空き容量が ~13–23 GiB と逼迫しているため、全モデル重み・ランタイムキャッシュ・ベンチマークログは外部 SSD（`/Volumes/SSD480/aar-eval/`）へ完全隔離する。
3. **ネットワーク・セキュリティ**: ローカル推論エンドポイントは `127.0.0.1` のみにバインドし、機密データ（L2 社外秘）は未承認の外部送信を行わない。
4. **業務品質とエネルギー効率の両立**: 日本語 JSON 構造化抽出・ツール呼び出し・コード修正・4K/8K 長文要約を実用速度で処理しつつ、難問推論（多制約最適化・複雑な非同期デバッグ・多条文監査・多段計算）にも対応できる拡張性を持つこと。

Phase 1（4 ランタイム × `Qwen3.5-4B 4-bit`）および Phase 1.5（隔離 `llama.cpp b12751` × `Inkling-2-Mini-UD-IQ2_XXS` vs `Qwen3.5-4B`）の実機計測により、M1 16GB の物理境界が完全に定量化された。

---

## Decision

Apple M1 (16GB) 標準オフィス機における AAR の正式ランタイムアーキテクチャとして、**Option C（ローカル 4B 常駐 Tier-1 ＋ 高 RAM ピア機 / 承認クラウドへの Tier-2 ハイブリッド・オフロード）** を採択する。

### 1. Tier-1（M1 16GB ローカル常駐・プライマリランタイム）
- **採用ランタイム**: **Kapitsa (`v0.2.40+`, Apache-2.0, ANE ON)**
- **標準モデル**: **`Qwen3.5-4B` 4-bit**（デフォルト `chat_template_kwargs={"enable_thinking": false}`, `temperature=0.0`）
- **標準起動プロファイル（M1 16GB 規定値）**:
  - ネットワーク: `--private --local --host 127.0.0.1 --port 18080`
  - メモリ・ディスク保護: `--disk-cache 0 --context 8192 --slots 1 --mem-budget 6`
  - スロット制御: AAR `AdaptiveComputeScheduler` は M1 16GB で **`max_concurrency = 1`（単一アクティブスロット＋キュー制御）** を既定とする（C2 並列時の 68 GB/s 帯域競合による Decode 低下を防止）。
  - ドラフタ選択ポリシー:
    - **省メモリ常駐優先（推奨標準）**: `--dflash none`（ロード直後 **2.45 GiB**、ピーク **3.35–4.14 GiB**、実行中スワップ Δ ≤ 0 MiB、4K プリフィル **410 tok/s**、Decode **40–52 tok/s**）。
    - **C1 最高スループット / 最小 J/task 優先**: `--dflash auto`（ピーク **4.82 GiB**、4K **492 tok/s**、8K **461 tok/s**、**392.6 J/task**）。
- **既知ギャップの吸収（AAR アダプタ層）**:
  - Kapitsa v0.2.40 の XML ツールパーサが `boolean`/`integer` 引数を文字列化する挙動（例: `notify_oncall: "True"`）は、AAR `OpenAICompatAdapter` 側のスキーマ準拠・安全型正規化レイヤーで吸収し、同時に上流報告する（Phase 2）。
- **思考モード制御ポリシー**:
  - `Qwen3.5-4B` では `enable_thinking=true` が難問 5/5 すべてで 3,072 トークン思考ループに陥り 0% 合格となったため、**4B では原則 `enable_thinking=false` を固定**し、深い多段推論が必要なタスクは 4B で思考させず Tier-2 へ昇格させる。

### 2. Tier-1 フォールバックランタイム（Kapitsa 非対応環境・障害時）
- **採用フォールバック**: **`llama.cpp` (`llama-server`, `-ngl 99 -np 1 -c 8192`) + `Qwen3.5-4B-Q4_K_M.gguf`**
  - ピーク RSS **3.27 GiB**・スワップ Δ=0 MiB・品質 100%（単一スロット 8K 時は `-c 8192 -np 1`、2 スロット 8K が必要な場合は `-c 16384 -np 2` を明示）。
  - **MLX-LM のデフォルト起動は禁止**: 無制限 Prompt Cache により 7.84 GiB 膨張・+2.4 GiB スワップ・4.9 GB SSD スラッシングが発生したため、使用する場合は `--prompt-cache-size 2 --prompt-cache-bytes 536870912` および `max_concurrency = 1` の厳格適用を必須条件とする。

### 3. Tier-2（難問推論・複雑設計・多制約計画・長期コード監査のエスカレーション）
- **採用方式（Option C）**: **AAR `CapabilityRouter` によるハイブリッド・オフロード**
  - M1 16GB のローカル推論は Tier-1（4B）に専念させ、常に `<= 4.8 GiB`・スワップ Δ ≤ 0・低 SSD 書込を維持する。
  - 以下に該当するタスクは `CapabilityRouter` が Tier-2 へ昇格する：
    1. 多制約組合せ最適化・多段算術 / SLA 計算・多条文クロスチェック監査
    2. 並行処理・複雑なアーキテクチャ設計・広域コードベース監査
    3. Tier-1（4B）の検証ループ（`AgentEngine`）が既定リトライ回数内で失敗した場合
  - **Tier-2 実行先（優先順）**:
    1. **プライベート高 RAM ピア機（LAN / Tailscale 経由）**: 例として M5 Max（大容量 Unified Memory・高帯域）上で稼働する Kapitsa `--peer`（`Inkling-2-Mini:nvfp4` 18.89 GB 無劣化稼働、社外秘 L2 データも LAN 内完結）。
    2. **承認済みクラウド LLM API**: 機密区分が外部送信許可（L1 公開または社内契約済み API）かつピア機が利用不可の場合のみ昇格。

---

## Alternatives Considered

1. **Option A（単体 M1 16GB での排他オンデマンド `Inkling-2-Mini` Q2/IQ2 起動） — 却下（Phase 1.5 NO-GO）**
   - *利点*: 単体 M1 16GB のみでローカル完結でき、`Inkling-2-Mini-UD-IQ2_XXS` (2.60 bpw) でも 26.4B-A3.4B の推論力自体は 4B を明確に上回る（難問 4–5/5 相当の正解導出を確認）。
   - *却下理由（実測による物理破綻）*:
     - Metal GPU 使用量 **9.52〜10.09 GiB**（`-lm none` 実 `ri_phys_footprint` **8.70 GiB**）により、16 GiB ホストで **メモリ圧迫 99%・ホストスワップ 16.0 GiB・SSD 書込 83.99 GB / run（1.5 GB ゲートの 54.7 倍）** の壊滅的スラッシングが発生。
     - CPU が VM ページングで **10.13 W** 張り付く一方 GPU は **2.68 W** まで飢餓し、Decode **5.41 tok/s**（12 tok/s ゲート未達）・4K プリフィル **178.9 秒**・8K プリフィル **460.0 秒 (7分40秒)**・消費電力量 **23,527.5 J/task**（4B 比 60 倍）へ劣化。
     - 内蔵 APFS コンテナ空き容量がスワップ膨張で一時 **17→13.1 GiB** まで逼迫し、SSD 耐久およびホスト安定性に対する重大なリスクとなる。
2. **Option B（GUI 全停止の夜間ヘッドレス専有モードで `Inkling-2-Mini` Q2/IQ2 実行） — 非推奨（標準構成外）**
   - *利点*: GUI アプリ停止によりスワップ圧迫を軽減できる。
   - *却下理由*: 日中業務エージェントには利用不能であり、かつ M1 の 68 GB/s 帯域 × 48 ループ層構造に起因する低速（~6–8 tok/s、8K 数分）は残存する。完全オフライン環境での非対話夜間バッチに限った任意の実験オプション扱いとし、標準アーキテクチャには含めない。
3. **MLX-LM / llama.cpp を M1 16GB のプライマリランタイムとする案 — 却下**
   - *却下理由*: Phase 1 実測で Kapitsa ANE ON が 4K/8K プリフィル **2.50–2.78 倍高速**、Decode **2.1–2.3 倍高速**（DFlash2 / MTP 投機デコード）、消費電力量 **-33.9〜-47.0%** と全方位で圧勝したため。`llama.cpp` は省メモリフォールバックとして位置づける。

---

## Consequences & Risk Guardrails

- **Positive（期待効果）**:
  - M1 16GB 上の日常エージェント処理の 85〜90% を **3.35–4.82 GiB / 38–52 tok/s / 4K TTFT 7.6–9.1s / 392–529 J/task / 実行中スワップ Δ ≤ 0** で完結できる。
  - 4B の知能限界を超える難問タスクは、2-bit 劣化や 7 分待ち・84 GB SSD 摩耗を強いられることなく、M5 Max ピア機（`Inkling-2-Mini:nvfp4`）やクラウド Tier-2 で高速・無劣化に処理できる。
  - Phase 2 以降の開発リソースを、ローカル大型モデルの無理な押し込みではなく、`OpenAICompatAdapter` のツール型正規化、`CapabilityRouter` の自動昇格判定、`ContextStore` + `CacheCoordinator` の最適化へ集中できる。
- **Trade-offs / Risks**:
  - 完全オフラインかつ単体 M1 16GB 環境では、難問推論を Tier-2 へオフロードできない（4B 非思考＋タスク分解での最善努力動作となる）。
  - Kapitsa は急速に開発が進む Apache-2.0 ランタイムであり、XML ツールパーサや CLI フラグ仕様の変更リスクがある → `llama.cpp` フォールバックアダプタと回帰テストで常時代替可能に保つ。
- **Memory & Swap Impact**:
  - M1 16GB での実測フットプリントは **3.35–4.14 GiB**（`--dflash none`）〜 **4.82 GiB**（`--dflash auto`）。常駐アプリ稼働下でも実行中のスワップ純増 **0 MiB**、SSD 書込 **< 250 MB / run** を維持し、`<= 6.0 GiB` ゲートに十分な安全余裕を持つ。
  - `MemoryGovernor` はプロセス計測において `max(rss, ri_phys_footprint)` に加え、`macmon` の `gpu_mem_in_use` と `pressure_percent` を監視指標へ組み込む（`mmap` ランタイムで `ri_phys_footprint` が重みを過小表示する落とし穴を防止）。
- **Rollback / Exit Criteria（再評価条件）**:
  - 以下のいずれかが発生した場合、本 ADR を再評価（Supersede）する：
    1. Kapitsa が将来的に 6–9B 級モデルの ANE 波形分割＋超省メモリ量子化（実使用 `< 5.5 GiB`・Decode `>= 20 tok/s`・スワップ Δ ≤ 256 MiB）を達成した場合。
    2. 対象標準ハードウェアの最低仕様が 24 GiB〜32 GiB RAM（M4/M5 世代）へ引き上げられた場合。
    3. Kapitsa のライセンス変更または重大な保守停止が発生した場合（即時 `llama.cpp` プライマリへ切替）。

---

## Verification Evidence

- **Phase 1 実測データ**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1-m1-16gb-20261126/comparison_summary.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1-m1-16gb-20261126/supplementary/kapitsa_ane_on_dflash_none_summary.json`
  - レポート: `docs/benchmarks/phase1-m1-16gb-20261126.md`
- **Phase 1.5 実測データ（本 ADR 決定の直接根拠）**:
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/phase15_comparison_summary.json`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/phase15_gate_verdict.json` (`verdict = "NO_GO_OPTION_A_CHOOSE_OPTION_C"`)
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/inkling_iq2_xxs_{summary.json,macmon.jsonl,office_responses.jsonl,hard_responses.jsonl}`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/qwen4b_kapitsa_{nothink,think}_{summary.json,macmon.jsonl,hard_responses.jsonl}`
  - `/Volumes/SSD480/aar-eval/benchmarks/phase1.5-inkling-m1-16gb-20261126/diag_lm_none_partial_summary.json`
  - レポート: `docs/benchmarks/phase1.5-inkling-m1-16gb-20261126.md`
- **自動テスト**:
  - `tests/test_phase15_eval.py` および全リポジトリテストスイート（`uv run ruff check .` / `uv run pytest`）
