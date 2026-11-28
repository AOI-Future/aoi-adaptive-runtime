"""SQLite + FTS5 local context store with dual English/CJK indexing and prefix pinning."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from aar.adapters.mock import estimate_tokens

_TOKEN_EXTRACT_RE = re.compile(r"[\w\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_BASE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_key TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'context',
    pinned INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 0,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    cjk_ngrams TEXT NOT NULL DEFAULT ''
);
"""

_FTS_SCHEMA_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    doc_key,
    content,
    content='documents',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts(rowid, doc_key, content)
    VALUES (new.id, new.doc_key, new.content);
END;

CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, doc_key, content)
    VALUES ('delete', old.id, old.doc_key, old.content);
END;

CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, doc_key, content)
    VALUES ('delete', old.id, old.doc_key, old.content);
    INSERT INTO documents_fts(rowid, doc_key, content)
    VALUES (new.id, new.doc_key, new.content);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts_cjk USING fts5(
    doc_key,
    cjk_ngrams,
    content='documents',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS documents_cjk_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts_cjk(rowid, doc_key, cjk_ngrams)
    VALUES (new.id, new.doc_key, new.cjk_ngrams);
END;

CREATE TRIGGER IF NOT EXISTS documents_cjk_ad AFTER DELETE ON documents BEGIN
    INSERT INTO documents_fts_cjk(documents_fts_cjk, rowid, doc_key, cjk_ngrams)
    VALUES ('delete', old.id, old.doc_key, old.cjk_ngrams);
END;

CREATE TRIGGER IF NOT EXISTS documents_cjk_au AFTER UPDATE ON documents BEGIN
    INSERT INTO documents_fts_cjk(documents_fts_cjk, rowid, doc_key, cjk_ngrams)
    VALUES ('delete', old.id, old.doc_key, old.cjk_ngrams);
    INSERT INTO documents_fts_cjk(rowid, doc_key, cjk_ngrams)
    VALUES (new.id, new.doc_key, new.cjk_ngrams);
END;
"""


def build_cjk_ngrams(text: str) -> str:
    """Build space-separated CJK character bigrams plus ASCII tokens for FTS5 indexing."""
    if not text:
        return ""
    tokens: list[str] = []
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
    for ascii_tok in _ASCII_TOKEN_RE.findall(text):
        tokens.append(ascii_tok.lower())
    return " ".join(tokens)


class ContextChunk(BaseModel):
    """Single stored document or retrieved context snippet."""

    doc_key: str
    content: str
    role: str = "context"
    pinned: bool = False
    priority: int = 0
    token_estimate: int = 0
    score: float | None = None
    session_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompiledContext(BaseModel):
    """Compiled prompt context split into stable pinned prefix + dynamic retrieved chunks."""

    prefix_chunks: list[ContextChunk] = Field(default_factory=list)
    retrieved_chunks: list[ContextChunk] = Field(default_factory=list)
    prefix_hash: str
    prefix_tokens: int = 0
    retrieved_tokens: int = 0
    total_tokens: int = 0
    truncated: bool = False

    def render_system_prefix(self) -> str:
        """Render the immutable pinned prefix deterministically for KV cache reuse."""
        return "\n\n".join(chunk.content for chunk in self.prefix_chunks)

    def render_retrieved_context(self) -> str:
        """Render dynamically retrieved context chunks."""
        return "\n\n".join(f"[{chunk.doc_key}]\n{chunk.content}" for chunk in self.retrieved_chunks)


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression."""
    tokens = _TOKEN_EXTRACT_RE.findall(query)
    if not tokens:
        return ""
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        lowered = tok.lower()
        if lowered not in seen:
            seen.add(lowered)
            unique_tokens.append(tok)
    return " OR ".join(f'"{tok}"' for tok in unique_tokens[:16])


def _build_cjk_fts_query(query: str) -> str:
    """Convert a Japanese/English query into a safe CJK-bigram + ASCII FTS5 MATCH expression."""
    raw = build_cjk_ngrams(query)
    if not raw:
        return ""
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw.split():
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)
    if not unique_tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in unique_tokens[:28])


class ContextStore:
    """Thread-safe local SQLite + dual English/CJK FTS5 store for AAR Context Compiler."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_BASE_SCHEMA_SQL)
            existing_cols = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "session_id" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE documents ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"
                )
            if "cjk_ngrams" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE documents ADD COLUMN cjk_ngrams TEXT NOT NULL DEFAULT ''"
                )
            self._conn.executescript(_FTS_SCHEMA_SQL)

            # Backfill CJK n-grams for any pre-existing rows created by Phase 0/1 schema
            rows_to_backfill = self._conn.execute(
                "SELECT id, doc_key, content FROM documents WHERE cjk_ngrams = '' AND content != ''"
            ).fetchall()
            for row in rows_to_backfill:
                ngrams = build_cjk_ngrams(f"{row['doc_key']} {row['content']}")
                self._conn.execute(
                    "UPDATE documents SET cjk_ngrams = ? WHERE id = ?",
                    (ngrams, int(row["id"])),
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ContextStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def add_document(
        self,
        doc_key: str,
        content: str,
        *,
        role: str = "context",
        pinned: bool = False,
        priority: int = 0,
        session_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ContextChunk:
        """Insert or update a document in both English and CJK FTS5 indexes."""
        token_est = estimate_tokens(content)
        meta = metadata or {}
        now = datetime.now(UTC).isoformat()
        ngrams = build_cjk_ngrams(f"{doc_key} {content}")

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_key, content, role, pinned, priority, token_estimate,
                    metadata_json, created_at, session_id, cjk_ngrams
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_key) DO UPDATE SET
                    content = excluded.content,
                    role = excluded.role,
                    pinned = excluded.pinned,
                    priority = excluded.priority,
                    token_estimate = excluded.token_estimate,
                    metadata_json = excluded.metadata_json,
                    created_at = excluded.created_at,
                    session_id = excluded.session_id,
                    cjk_ngrams = excluded.cjk_ngrams
                """,
                (
                    doc_key,
                    content,
                    role,
                    1 if pinned else 0,
                    priority,
                    token_est,
                    json.dumps(meta, ensure_ascii=False),
                    now,
                    session_id,
                    ngrams,
                ),
            )
            self._conn.commit()

        return ContextChunk(
            doc_key=doc_key,
            content=content,
            role=role,
            pinned=pinned,
            priority=priority,
            token_estimate=token_est,
            session_id=session_id,
            metadata=meta,
        )

    def pin_prefix(
        self,
        doc_key: str,
        content: str,
        *,
        priority: int = 100,
        session_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ContextChunk:
        """Pin a fixed prefix block (system rules, invariants) for KV cache stability."""
        return self.add_document(
            doc_key=doc_key,
            content=content,
            role="system",
            pinned=True,
            priority=priority,
            session_id=session_id,
            metadata=metadata,
        )

    def get_pinned_prefix(self, *, session_id: str | None = None) -> list[ContextChunk]:
        """Return all pinned prefix chunks in deterministic priority order."""
        with self._lock:
            if session_id is None:
                rows = self._conn.execute(
                    """
                    SELECT doc_key, content, role, pinned, priority, token_estimate,
                           session_id, metadata_json
                    FROM documents
                    WHERE pinned = 1
                    ORDER BY priority DESC, id ASC
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT doc_key, content, role, pinned, priority, token_estimate,
                           session_id, metadata_json
                    FROM documents
                    WHERE pinned = 1 AND (session_id = '' OR session_id = ?)
                    ORDER BY priority DESC, id ASC
                    """,
                    (session_id,),
                ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        include_pinned: bool = False,
        session_id: str | None = None,
    ) -> list[ContextChunk]:
        """Search documents via fused English (`unicode61`) + Japanese/CJK bigram FTS5 BM25."""
        if limit <= 0:
            return []

        pin_filter = "" if include_pinned else "AND d.pinned = 0"
        session_filter = ""
        session_params: list[Any] = []
        if session_id is not None:
            session_filter = "AND d.session_id = ?"
            session_params = [session_id]

        candidate_limit = max(limit * 3, 12)
        fused: dict[str, tuple[float, int, int, sqlite3.Row]] = {}

        with self._lock:
            # 1. English / exact-word FTS5 BM25
            fts_expr = _sanitize_fts_query(query)
            if fts_expr:
                rows_en = self._conn.execute(
                    f"""
                    SELECT
                        d.id, d.doc_key, d.content, d.role, d.pinned, d.priority,
                        d.token_estimate, d.session_id, d.metadata_json,
                        bm25(documents_fts) AS rank
                    FROM documents_fts
                    JOIN documents d ON d.id = documents_fts.rowid
                    WHERE documents_fts MATCH ? {pin_filter} {session_filter}
                    ORDER BY rank ASC, d.priority DESC, d.id DESC
                    LIMIT ?
                    """,
                    [fts_expr, *session_params, candidate_limit],
                ).fetchall()
                for pos, row in enumerate(rows_en):
                    key = str(row["doc_key"])
                    rrf = 1.0 / (60.0 + pos + 1.0)
                    prev = fused.get(key)
                    score = (prev[0] if prev else 0.0) + rrf
                    fused[key] = (score, int(row["priority"]), int(row["id"]), row)

            # 2. CJK character-bigram + ASCII FTS5 BM25
            cjk_expr = _build_cjk_fts_query(query)
            if cjk_expr:
                rows_cjk = self._conn.execute(
                    f"""
                    SELECT
                        d.id, d.doc_key, d.content, d.role, d.pinned, d.priority,
                        d.token_estimate, d.session_id, d.metadata_json,
                        bm25(documents_fts_cjk) AS rank
                    FROM documents_fts_cjk
                    JOIN documents d ON d.id = documents_fts_cjk.rowid
                    WHERE documents_fts_cjk MATCH ? {pin_filter} {session_filter}
                    ORDER BY rank ASC, d.priority DESC, d.id DESC
                    LIMIT ?
                    """,
                    [cjk_expr, *session_params, candidate_limit],
                ).fetchall()
                for pos, row in enumerate(rows_cjk):
                    key = str(row["doc_key"])
                    rrf = 1.0 / (60.0 + pos + 1.0)
                    prev = fused.get(key)
                    score = (prev[0] if prev else 0.0) + rrf
                    fused[key] = (score, int(row["priority"]), int(row["id"]), row)

            if fused:
                ranked = sorted(
                    fused.values(),
                    key=lambda item: (item[0], item[1], item[2]),
                    reverse=True,
                )[:limit]
                return [
                    self._row_to_chunk(row, score=round(score, 6))
                    for score, _prio, _doc_id, row in ranked
                ]

            # 3. Safety-net LIKE fallback (e.g. single-char query or unusual punctuation)
            if query.strip():
                tokens = _TOKEN_EXTRACT_RE.findall(query)
                terms = [t for t in tokens if len(t) >= 2] or [query.strip()]
                plain_pin_filter = "" if include_pinned else "AND pinned = 0"
                plain_session_filter = "AND session_id = ?" if session_id is not None else ""
                like_clauses = " OR ".join("content LIKE ? OR doc_key LIKE ?" for _ in terms[:6])
                params: list[Any] = []
                for term in terms[:6]:
                    pattern = f"%{term}%"
                    params.extend([pattern, pattern])
                if session_id is not None:
                    params.append(session_id)
                params.append(limit)
                rows = self._conn.execute(
                    f"""
                    SELECT doc_key, content, role, pinned, priority, token_estimate,
                           session_id, metadata_json
                    FROM documents
                    WHERE ({like_clauses}) {plain_pin_filter} {plain_session_filter}
                    ORDER BY priority DESC, id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                return [self._row_to_chunk(row, score=0.0) for row in rows]

        return []

    def compile_context(
        self,
        query: str,
        *,
        max_tokens: int = 4096,
        max_retrieved: int = 5,
        session_id: str | None = None,
    ) -> CompiledContext:
        """Compile pinned prefix + bounded retrieved chunks within ``max_tokens``."""
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        pinned = self.get_pinned_prefix(session_id=session_id)
        selected_prefix: list[ContextChunk] = []
        used_tokens = 0
        truncated = False

        for chunk in pinned:
            if used_tokens + chunk.token_estimate <= max_tokens:
                selected_prefix.append(chunk)
                used_tokens += chunk.token_estimate
            else:
                truncated = True

        prefix_tokens = used_tokens
        prefix_payload = "\n\n".join(f"{c.doc_key}:{c.content}" for c in selected_prefix)
        prefix_hash = hashlib.sha256(prefix_payload.encode("utf-8")).hexdigest()[:16]

        candidates = self.search(
            query,
            limit=max_retrieved,
            include_pinned=False,
            session_id=session_id,
        )
        selected_retrieved: list[ContextChunk] = []
        retrieved_tokens = 0

        for chunk in candidates:
            if used_tokens + chunk.token_estimate <= max_tokens:
                selected_retrieved.append(chunk)
                used_tokens += chunk.token_estimate
                retrieved_tokens += chunk.token_estimate
            else:
                truncated = True

        return CompiledContext(
            prefix_chunks=selected_prefix,
            retrieved_chunks=selected_retrieved,
            prefix_hash=prefix_hash,
            prefix_tokens=prefix_tokens,
            retrieved_tokens=retrieved_tokens,
            total_tokens=used_tokens,
            truncated=truncated,
        )

    def count(self, *, session_id: str | None = None) -> int:
        with self._lock:
            if session_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            return int(row["cnt"]) if row else 0

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row, *, score: float | None = None) -> ContextChunk:
        return ContextChunk(
            doc_key=str(row["doc_key"]),
            content=str(row["content"]),
            role=str(row["role"]),
            pinned=bool(row["pinned"]),
            priority=int(row["priority"]),
            token_estimate=int(row["token_estimate"]),
            score=score,
            session_id=str(row["session_id"]),
            metadata=json.loads(str(row["metadata_json"])),
        )


__all__ = [
    "CompiledContext",
    "ContextChunk",
    "ContextStore",
    "build_cjk_ngrams",
]
