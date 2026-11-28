"""Tests for dual Japanese/English FTS5 ContextCompiler and CacheCoordinator."""

from __future__ import annotations

from aar.adapters.base import Message
from aar.cache_coordinator import CacheCoordinator, sanitize_prefix
from aar.context_compiler import ContextCompiler, ContextStore


def test_dual_fts5_retrieves_japanese_and_english_accurately() -> None:
    with ContextStore(":memory:") as store:
        store.add_document(
            "ja-budget",
            "プロジェクトAARの予算上限は6GiBで、納期は2026年12月15日です。担当は佐藤チーム。",
        )
        store.add_document(
            "ja-incident",
            "本番APIで遅延スパイクが発生。オンコール担当の鈴木がロールバックを実施済み。",
        )
        store.add_document(
            "en-arch",
            "Kapitsa ANE waveform splitting accelerates 8K prefill by 2.1x on Apple M1.",
        )
        store.add_document(
            "ja-distractor",
            "社内カフェの新しいコーヒー豆はエチオピア産で毎週金曜に補充されます。",
        )

        # 2-character & multi-character Japanese queries rank the right doc #1 via FTS5 BM25
        hits_budget = store.search("佐藤チームの予算上限と納期", limit=2)
        assert hits_budget
        assert hits_budget[0].doc_key == "ja-budget"
        assert hits_budget[0].score is not None and hits_budget[0].score > 0

        hits_inc = store.search("遅延スパイクのロールバック担当", limit=2)
        assert hits_inc
        assert hits_inc[0].doc_key == "ja-incident"

        # English query
        hits_en = store.search("Kapitsa ANE prefill Apple M1", limit=2)
        assert hits_en
        assert hits_en[0].doc_key == "en-arch"

        # Mixed Japanese + English query
        hits_mixed = store.search("AAR 6GiB 納期", limit=2)
        assert hits_mixed
        assert hits_mixed[0].doc_key == "ja-budget"


def test_cache_coordinator_scrubs_volatile_timestamps_and_tracks_invalidations() -> None:
    coord = CacheCoordinator(max_entries=16)

    sys_turn1 = (
        "You are AOI Adaptive Runtime (AAR), a local office agent.\n"
        "Current time: 2026-11-26T09:00:01Z\n"
        "Request-ID: req-1111aaaa\n"
        "Rule: Keep memory <= 6 GiB."
    )
    sys_turn2 = (
        "You are AOI Adaptive Runtime (AAR), a local office agent.\n"
        "Current time: 2026-11-26T09:05:42Z\n"
        "Request-ID: req-2222bbbb\n"
        "Rule: Keep memory <= 6 GiB."
    )

    stable1, extracted1 = sanitize_prefix(sys_turn1)
    assert "2026-11-26" not in stable1
    assert "req-1111aaaa" not in stable1
    assert len(extracted1) == 2

    d1 = coord.compute_prefix_hash(sys_turn1, sanitize=True)
    d2 = coord.compute_prefix_hash(sys_turn2, sanitize=True)
    assert d1.prefix_hash == d2.prefix_hash

    hit1, inv1 = coord.track_prefix(d1.prefix_hash, session_id="sess-kv")
    hit2, inv2 = coord.track_prefix(d2.prefix_hash, session_id="sess-kv")
    assert hit1 is False and inv1 is False
    assert hit2 is True and inv2 is False

    # Changing actual system rules triggers invalidation tracking
    d3 = coord.compute_prefix_hash("Completely different system rules.", sanitize=True)
    hit3, inv3 = coord.track_prefix(d3.prefix_hash, session_id="sess-kv")
    assert hit3 is False and inv3 is True
    assert coord.stats()["invalidations"] == 1
    assert coord.stats()["volatile_extractions"] >= 4


def test_context_compiler_achieves_over_50_percent_prefill_token_reduction_bilingual() -> None:
    store = ContextStore(":memory:")
    cache = CacheCoordinator()
    compiler = ContextCompiler(store=store, cache_coordinator=cache)

    try:
        system_msg_t1 = Message(
            role="system",
            content=(
                "You are AOI Adaptive Runtime (AAR) bilingual office assistant.\n"
                "Current time: 2026-11-26T10:00:00Z\n"
                "Always preserve exact IDs, deadlines, and budgets."
            ),
        )

        # Build a realistic 18-message bilingual history with early facts + routine turns
        history: list[Message] = [
            system_msg_t1,
            Message(
                role="user",
                content=(
                    "重要メモ: プロジェクトAARの承認コードは AAR-2026-Q4、予算上限は 6GiB、"
                    "最終納期は 2026年12月15日、責任者は佐藤チームです。"
                ),
            ),
            Message(
                role="assistant",
                content=(
                    "了解しました。承認コード AAR-2026-Q4・予算 6GiB・"
                    "納期 2026年12月15日・担当 佐藤チームを記録しました。"
                ),
            ),
        ]

        # Add 14 verbose routine turns to simulate realistic multi-turn replay bloat
        for idx in range(1, 8):
            history.append(
                Message(
                    role="user",
                    content=(
                        f"定例ログ #{idx}: 今日の社内設備点検レポートを確認してください。"
                        "空調フィルター清掃、会議室Aプロジェクター輝度チェック、トナー残量85%、"
                        "スイッチ稼働率99.98%、バックアップ検証正常終了、来客用Wi-Fi更新完了。"
                        f"Routine facility audit entry {idx}: HVAC filter clean, lumens nominal, "
                        "toner healthy, switch uptime stable, backup checksum verified."
                    ),
                )
            )
            history.append(
                Message(
                    role="assistant",
                    content=(
                        f"定例ログ #{idx} を受領しました。設備点検項目に異常はありません。"
                        "引き続き週次スケジュールに従って監視を継続します。"
                        f"Acknowledged facility audit entry {idx}; all checks nominal."
                    ),
                )
            )

        # Final user query referencing the early Japanese fact
        history.append(
            Message(
                role="user",
                content="最初に共有したプロジェクトAARの承認コードと最終納期、責任者を教えてください。",
            )
        )

        compiled1 = compiler.compile_messages(
            history,
            session_id="office-multi-turn",
            max_context_tokens=450,
            keep_recent_messages=2,
            max_retrieved=3,
        )

        # Must achieve >= 50% prefill token reduction vs naive full-history replay!
        assert compiled1.original_tokens > 0
        assert compiled1.reduction_ratio >= 0.50, (
            f"Expected >=50% token reduction, got {compiled1.reduction_ratio:.2%} "
            f"({compiled1.original_tokens} -> {compiled1.compiled_tokens})"
        )
        assert compiled1.compiled_tokens < compiled1.original_tokens * 0.50
        assert compiled1.compacted_turn_count >= 14

        # Must retain the exact early facts via Japanese FTS5 retrieval
        joined = "\n".join(m.content for m in compiled1.messages)
        assert "AAR-2026-Q4" in joined
        assert "2026年12月15日" in joined
        assert "佐藤チーム" in joined

        # Volatile timestamp was moved out of the pinned system message
        assert compiled1.messages[0].role == "system"
        assert "2026-11-26T10:00:00Z" not in compiled1.messages[0].content
        assert "2026-11-26T10:00:00Z" in joined

        # Next turn with a new timestamp in system prompt MUST still hit KV prefix cache!
        history_next = list(history)
        history_next[0] = Message(
            role="system",
            content=(
                "You are AOI Adaptive Runtime (AAR) bilingual office assistant.\n"
                "Current time: 2026-11-26T10:15:30Z\n"
                "Always preserve exact IDs, deadlines, and budgets."
            ),
        )
        compiled2 = compiler.compile_messages(
            history_next,
            session_id="office-multi-turn",
            max_context_tokens=450,
            keep_recent_messages=2,
            max_retrieved=3,
        )
        assert compiled2.prefix_hash == compiled1.prefix_hash
        assert compiled2.prefix_cache_hit is True
        assert compiled2.prefix_invalidated is False
        assert compiled2.reduction_ratio >= 0.50
    finally:
        store.close()
