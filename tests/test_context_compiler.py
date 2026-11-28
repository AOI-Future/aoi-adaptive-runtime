"""Tests for SQLite + FTS5 Context Compiler store."""

from __future__ import annotations

from pathlib import Path

from aar.context_compiler.store import ContextStore


def test_pinned_prefix_ordering_and_deterministic_hash() -> None:
    with ContextStore(":memory:") as store:
        store.pin_prefix("policy-low", "Low priority rule", priority=10)
        store.pin_prefix("policy-high", "High priority invariant", priority=100)

        first = store.compile_context("anything", max_tokens=512)
        second = store.compile_context("different query", max_tokens=512)

        assert [c.doc_key for c in first.prefix_chunks] == ["policy-high", "policy-low"]
        assert first.prefix_hash == second.prefix_hash
        assert "High priority invariant" in first.render_system_prefix()


def test_fts5_search_and_upsert_sync() -> None:
    with ContextStore(":memory:") as store:
        store.add_document("doc-kv", "KV cache reuse reduces TTFT across repeated agent steps.")
        store.add_document("doc-swap", "Memory Governor prevents sustained swap growth on M1 16GB.")

        hits = store.search("KV cache TTFT", limit=3)
        assert hits
        assert hits[0].doc_key == "doc-kv"

        # Update existing document and verify FTS5 trigger reflects new content
        store.add_document("doc-kv", "Audio DSP pipeline unrelated content.")
        assert store.count() == 2
        hits_after = store.search("TTFT", limit=3)
        assert all(h.doc_key != "doc-kv" for h in hits_after)


def test_search_handles_special_chars_and_japanese_fallback() -> None:
    with ContextStore(":memory:") as store:
        store.add_document(
            "ja-mem",
            "Mac mini M1 16GB環境ではスワップ増加を監視し、推論メモリを6GiB以下に保ちます。",
        )
        store.add_document("en-net", "Loopback binding on 127.0.0.1:18080 only.")

        # FTS5 punctuation / operators must not raise sqlite3.OperationalError
        punct_hits = store.search('127.0.0.1:18080 "loopback" AND/OR *test*', limit=3)
        assert any(h.doc_key == "en-net" for h in punct_hits)

        # Unspaced Japanese substring query should still retrieve via CJK fallback
        ja_hits = store.search("スワップ増加", limit=3)
        assert any(h.doc_key == "ja-mem" for h in ja_hits)


def test_compile_context_respects_token_budget_and_persists_file(tmp_path: Path) -> None:
    db_file = tmp_path / "context.sqlite3"
    with ContextStore(db_file) as store:
        store.pin_prefix("sys", "Fixed system prefix.", priority=100)
        store.add_document("big-1", "alpha " * 300, priority=10)
        store.add_document("big-2", "alpha " * 300, priority=5)

        compiled = store.compile_context("alpha", max_tokens=200, max_retrieved=5)
        assert compiled.total_tokens <= 200
        assert compiled.truncated is True

    # Reopen persisted database and verify data survives
    with ContextStore(db_file) as reopened:
        assert reopened.count() == 3
        assert len(reopened.get_pinned_prefix()) == 1
