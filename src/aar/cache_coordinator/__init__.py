"""Cache Coordinator — KV prefix hash stability, volatile scrubbing, and LRU tracking."""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Any

from pydantic import BaseModel, Field

_VOLATILE_LINE_RE = re.compile(
    r"^\s*(?:current\s*time|timestamp|date|now|request[-_\s]?id|trace[-_\s]?id|"
    r"session[-_\s]?time|現在時刻|タイムスタンプ|日時)\s*[:：].*$",
    re.I,
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_UUID_TAG_RE = re.compile(
    r"\b(?:request[_-]?id|trace[_-]?id)\s*[=:]\s*[0-9a-fA-F-]{8,36}\b",
    re.I,
)


class PrefixDigest(BaseModel):
    """Deterministic prefix digest produced after optional volatile scrubbing."""

    prefix_hash: str
    stable_prefix: str
    extracted_volatile: list[str] = Field(default_factory=list)


def sanitize_prefix(prefix_text: str) -> tuple[str, list[str]]:
    """Strip volatile timestamps and request IDs from a pinned system prefix.

    Moving volatile metadata out of the system prefix prevents accidental KV
    cache busting across turns while preserving the extracted values so the
    caller can place them in the dynamic suffix.
    """
    if not prefix_text:
        return "", []

    extracted: list[str] = []
    stable_lines: list[str] = []

    for raw_line in prefix_text.splitlines():
        if _VOLATILE_LINE_RE.match(raw_line):
            cleaned = raw_line.strip()
            if cleaned:
                extracted.append(cleaned)
            continue

        line = raw_line
        for match in _ISO_TS_RE.findall(line):
            extracted.append(f"timestamp={match}")
        line = _ISO_TS_RE.sub("<timestamp>", line)

        for match in _UUID_TAG_RE.findall(line):
            extracted.append(match)
        line = _UUID_TAG_RE.sub("request_id=<redacted>", line)

        stable_lines.append(line)

    # Collapse trailing/duplicate blank lines created by line removal
    collapsed: list[str] = []
    prev_blank = False
    for line in stable_lines:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        collapsed.append(line)
        prev_blank = is_blank

    stable_text = "\n".join(collapsed).strip()
    return stable_text, extracted


class CacheCoordinator:
    """Thread-safe bounded LRU tracker of compiled prefix hashes for KV cache reuse."""

    def __init__(self, max_entries: int = 32) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, int] = OrderedDict()
        self._session_prefixes: dict[str, str] = {}
        self.hits = 0
        self.misses = 0
        self.invalidations = 0
        self.volatile_extractions = 0

    def compute_prefix_hash(
        self,
        prefix_text: str,
        *,
        sanitize: bool = True,
    ) -> PrefixDigest:
        """Compute a deterministic 16-char SHA-256 prefix hash with optional volatile scrubbing."""
        if sanitize:
            stable, extracted = sanitize_prefix(prefix_text)
        else:
            stable, extracted = prefix_text, []
        if extracted:
            with self._lock:
                self.volatile_extractions += len(extracted)
        digest = hashlib.sha256(stable.encode("utf-8")).hexdigest()[:16]
        return PrefixDigest(
            prefix_hash=digest,
            stable_prefix=stable,
            extracted_volatile=extracted,
        )

    def lookup_or_register(self, prefix_hash: str) -> bool:
        """Return True on prefix cache hit; otherwise register the prefix and return False."""
        with self._lock:
            if prefix_hash in self._entries:
                self._entries.move_to_end(prefix_hash)
                self._entries[prefix_hash] += 1
                self.hits += 1
                return True

            self._entries[prefix_hash] = 1
            self.misses += 1
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return False

    def track_prefix(
        self,
        prefix_hash: str,
        *,
        session_id: str | None = None,
    ) -> tuple[bool, bool]:
        """Track a prefix lookup and detect unexpected per-session invalidations.

        Returns ``(cache_hit, invalidated_previous)``.
        """
        cache_hit = self.lookup_or_register(prefix_hash)
        invalidated = False
        if session_id:
            with self._lock:
                prev = self._session_prefixes.get(session_id)
                if prev is not None and prev != prefix_hash:
                    self.invalidations += 1
                    invalidated = True
                self._session_prefixes[session_id] = prefix_hash
        return cache_hit, invalidated

    def invalidate(self, prefix_hash: str | None = None) -> None:
        """Invalidate a specific prefix hash or clear all cached entries."""
        with self._lock:
            if prefix_hash is None:
                if self._entries:
                    self.invalidations += len(self._entries)
                self._entries.clear()
                self._session_prefixes.clear()
            else:
                removed = self._entries.pop(prefix_hash, None)
                if removed is not None:
                    self.invalidations += 1
                stale_sessions = [
                    sid for sid, h in self._session_prefixes.items() if h == prefix_hash
                ]
                for sid in stale_sessions:
                    self._session_prefixes.pop(sid, None)

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self.hits + self.misses
            return round(self.hits / total, 4) if total > 0 else 0.0

    def stats(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of KV prefix cache statistics."""
        with self._lock:
            total = self.hits + self.misses
            rate = round(self.hits / total, 4) if total > 0 else 0.0
            return {
                "hits": self.hits,
                "misses": self.misses,
                "invalidations": self.invalidations,
                "hit_rate": rate,
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "volatile_extractions": self.volatile_extractions,
            }


__all__ = ["CacheCoordinator", "PrefixDigest", "sanitize_prefix"]
