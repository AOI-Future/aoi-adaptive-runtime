"""Session Context Compiler — prefix pinning, history compaction, and FTS5 retrieval.

Compiles multi-turn agent message lists into a compact, KV-cache-friendly
representation:
1. Pins the stable system prefix and relocates volatile timestamps/request-IDs
   out of the pinned prefix via ``CacheCoordinator`` so KV cache hits survive
   across turns.
2. Stores older conversation turns into SQLite with dual English + Japanese
   (CJK bigram) FTS5 indexing, deduplicated per session.
3. Retrieves only the top-K relevant older facts within a strict token budget,
   achieving >= 50% prefill token reduction on multi-turn agent sessions while
   retaining task-relevant facts.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pydantic import BaseModel, Field

from aar.adapters.base import Message
from aar.adapters.mock import estimate_tokens
from aar.cache_coordinator import CacheCoordinator
from aar.context_compiler.store import ContextStore


class CompiledSessionMessages(BaseModel):
    """Result of compiling a multi-turn conversation for a session."""

    session_id: str
    messages: list[Message]
    prefix_hash: str
    prefix_cache_hit: bool
    prefix_invalidated: bool = False
    extracted_volatile: list[str] = Field(default_factory=list)
    original_tokens: int = Field(ge=0)
    compiled_tokens: int = Field(ge=0)
    tokens_saved: int = Field(ge=0)
    reduction_ratio: float = Field(ge=0.0, le=1.0)
    retrieved_doc_keys: list[str] = Field(default_factory=list)
    compacted_turn_count: int = Field(default=0, ge=0)


class ContextCompiler:
    """High-level coordinator uniting ``ContextStore`` and ``CacheCoordinator``."""

    def __init__(
        self,
        store: ContextStore | None = None,
        cache_coordinator: CacheCoordinator | None = None,
    ) -> None:
        self.store = store or ContextStore(":memory:")
        self.cache_coordinator = cache_coordinator or CacheCoordinator()
        self.sessions_compiled = 0
        self.total_tokens_saved = 0

    def compile_messages(
        self,
        messages: Sequence[Message],
        *,
        session_id: str,
        max_context_tokens: int = 1024,
        keep_recent_messages: int = 2,
        max_retrieved: int = 4,
        sanitize_system_prefix: bool = True,
    ) -> CompiledSessionMessages:
        """Compact a multi-turn conversation into pinned prefix + FTS5 memory + recent tail."""
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if keep_recent_messages < 1:
            raise ValueError("keep_recent_messages must be >= 1")

        msg_list = list(messages)
        original_tokens = sum(estimate_tokens(m.content) for m in msg_list)

        system_parts: list[str] = []
        convo_messages: list[Message] = []
        for msg in msg_list:
            if msg.role == "system":
                if msg.content.strip():
                    system_parts.append(msg.content.strip())
            else:
                convo_messages.append(msg)

        raw_system = "\n\n".join(system_parts)
        digest = self.cache_coordinator.compute_prefix_hash(
            raw_system,
            sanitize=sanitize_system_prefix,
        )
        prefix_hit, prefix_invalidated = self.cache_coordinator.track_prefix(
            digest.prefix_hash,
            session_id=session_id,
        )

        # Pin stable system prefix in store when present
        if digest.stable_prefix:
            self.store.pin_prefix(
                f"session:{session_id}:system",
                digest.stable_prefix,
                priority=100,
                session_id=session_id,
            )

        # Split conversation into older turns (to compact & index) and recent tail
        if len(convo_messages) > keep_recent_messages:
            older = convo_messages[:-keep_recent_messages]
            recent = convo_messages[-keep_recent_messages:]
        else:
            older = []
            recent = convo_messages

        # Index older messages idempotently by content hash within the session
        for msg in older:
            content_hash = hashlib.sha256(
                f"{msg.role}:{msg.content}".encode()
            ).hexdigest()[:12]
            doc_key = f"session:{session_id}:turn:{content_hash}"
            self.store.add_document(
                doc_key=doc_key,
                content=f"[{msg.role}] {msg.content}",
                role=msg.role,
                pinned=False,
                priority=10,
                session_id=session_id,
            )

        # Determine latest user query for FTS5 retrieval
        latest_query = ""
        for msg in reversed(recent):
            if msg.role == "user" and msg.content.strip():
                latest_query = msg.content.strip()
                break
        if not latest_query and recent:
            latest_query = recent[-1].content.strip()

        prefix_tokens = estimate_tokens(digest.stable_prefix) if digest.stable_prefix else 0
        recent_tokens = sum(estimate_tokens(m.content) for m in recent)
        volatile_block = (
            "Runtime Metadata: " + " | ".join(digest.extracted_volatile)
            if digest.extracted_volatile
            else ""
        )
        volatile_tokens = estimate_tokens(volatile_block) if volatile_block else 0

        remaining_budget = max(
            0,
            max_context_tokens - prefix_tokens - recent_tokens - volatile_tokens,
        )

        retrieved_lines: list[str] = []
        retrieved_keys: list[str] = []
        used_retrieved_tokens = 0
        if latest_query and remaining_budget > 0:
            hits = self.store.search(
                latest_query,
                limit=max_retrieved,
                include_pinned=False,
                session_id=session_id,
            )
            for hit in hits:
                if used_retrieved_tokens + hit.token_estimate <= remaining_budget:
                    retrieved_lines.append(hit.content)
                    retrieved_keys.append(hit.doc_key)
                    used_retrieved_tokens += hit.token_estimate

        compiled: list[Message] = []
        if digest.stable_prefix:
            compiled.append(Message(role="system", content=digest.stable_prefix))

        # Place dynamic retrieved facts and relocated volatile metadata AFTER the
        # pinned system prefix so the KV prefix cache remains intact across turns.
        dynamic_sections: list[str] = []
        if volatile_block:
            dynamic_sections.append(volatile_block)
        if retrieved_lines:
            dynamic_sections.append("Retrieved Session Memory:\n" + "\n".join(retrieved_lines))

        if dynamic_sections and recent:
            dynamic_prefix = "\n\n".join(dynamic_sections)
            # Attach dynamic context right before the final user message to keep
            # strict user/assistant alternation friendly for local chat templates.
            last_user_idx = -1
            for idx in range(len(recent) - 1, -1, -1):
                if recent[idx].role == "user":
                    last_user_idx = idx
                    break
            if last_user_idx >= 0:
                for idx, msg in enumerate(recent):
                    if idx == last_user_idx:
                        compiled.append(
                            Message(
                                role="user",
                                content=f"{dynamic_prefix}\n\n{msg.content}",
                            )
                        )
                    else:
                        compiled.append(msg)
            else:
                compiled.append(Message(role="user", content=dynamic_prefix))
                compiled.extend(recent)
        else:
            compiled.extend(recent)

        compiled_tokens = sum(estimate_tokens(m.content) for m in compiled)
        tokens_saved = max(0, original_tokens - compiled_tokens)
        reduction_ratio = (
            round(tokens_saved / original_tokens, 4) if original_tokens > 0 else 0.0
        )

        self.sessions_compiled += 1
        self.total_tokens_saved += tokens_saved

        return CompiledSessionMessages(
            session_id=session_id,
            messages=compiled,
            prefix_hash=digest.prefix_hash,
            prefix_cache_hit=prefix_hit,
            prefix_invalidated=prefix_invalidated,
            extracted_volatile=digest.extracted_volatile,
            original_tokens=original_tokens,
            compiled_tokens=compiled_tokens,
            tokens_saved=tokens_saved,
            reduction_ratio=reduction_ratio,
            retrieved_doc_keys=retrieved_keys,
            compacted_turn_count=len(older),
        )

    def record_turn(
        self,
        session_id: str,
        *,
        user_text: str,
        assistant_text: str,
    ) -> None:
        """Persist a completed user/assistant turn into the session store."""
        for role, text in (("user", user_text), ("assistant", assistant_text)):
            if not text.strip():
                continue
            content_hash = hashlib.sha256(f"{role}:{text}".encode()).hexdigest()[:12]
            self.store.add_document(
                doc_key=f"session:{session_id}:turn:{content_hash}",
                content=f"[{role}] {text}",
                role=role,
                pinned=False,
                priority=10,
                session_id=session_id,
            )


__all__ = ["CompiledSessionMessages", "ContextCompiler"]
