"""Thinking-mode classifier and 3-tier Capability Router for AAR.

Grounded in Phase 1 empirical findings on Apple M1 16GB:
- Qwen3.5 wastes latency/tokens in default thinking mode on deterministic
  tasks (JSON extraction, tool-calling, classification, short transforms).
- Tier-1 local (Kapitsa ANE ON, Qwen3.5-4B 4-bit, ``--dflash none --slots 1
  --mem-budget 6 --private --local --disk-cache 0``) handles 85-90% of daily
  office-agent tasks at 4.14 GiB / 0 swap / 2.1x ANE prefill speedup.
- Tier-2 local burst (exclusive on-demand ``llama-cpp-inkling`` with
  ``Inkling-2-Mini`` Q2/IQ2) is strictly gated by ``MemoryGovernor`` headroom.
- Tier-2 remote (e.g. M5 Max Kapitsa ``--peer`` or external OpenAI-compatible
  endpoint) serves as a clean fallback when local burst is disabled or refused.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from aar.adapters.base import Message
from aar.memory_governor.governor import HeadroomDecision, MemoryGovernor

RoutingTier = Literal["tier1_local", "tier2_local_burst", "tier2_remote"]
ThinkingParamMode = Literal["chat_template_kwargs", "none"]
TaskKind = Literal[
    "tool_call",
    "structured_extraction",
    "classification",
    "short_transform",
    "deep_reasoning",
    "planning",
    "debugging",
    "general",
]

_DEEP_REASONING_CATEGORIES = frozenset(
    {
        "deep_reasoning",
        "reasoning",
        "hard_reasoning",
        "hard_coding",
        "code_audit",
        "planning",
        "plan",
        "debug",
        "debugging",
        "architecture",
        "design_review",
        "root_cause",
        "proof",
        "audit",
    }
)

_DETERMINISTIC_CATEGORIES = frozenset(
    {
        "tool",
        "tool_call",
        "structured_extraction",
        "json",
        "json_extract",
        "extract",
        "extraction",
        "classification",
        "classify",
        "short_transform",
        "transform",
        "format",
        "translate",
        "smoke",
    }
)

_DEEP_REASONING_PATTERNS: tuple[tuple[TaskKind, re.Pattern[str]], ...] = (
    (
        "debugging",
        re.compile(
            r"(root\s*cause|debug|stack\s*trace|deadlock|race\s+condition|memory\s+leak|"
            r"code\s+audit|concurrency\s+bug|"
            r"根本原因|原因調査|デバッグ|障害原因|不具合解析|デッドロック|競合状態|メモリリーク|コード監査)",
            re.I,
        ),
    ),
    (
        "planning",
        re.compile(
            r"(architecture|design\s+review|migration\s+plan|step-by-step\s+plan|"
            r"roadmap|trade-?off|設計レビュー|アーキテクチャ|計画立案|移行計画|トレードオフ)",
            re.I,
        ),
    ),
    (
        "deep_reasoning",
        re.compile(
            r"(deep\s+reasoning|prove\s+that|formal\s+verification|multi-step\s+reasoning|"
            r"compare\s+and\s+evaluate|hard\s+coding|complex\s+algorithm|"
            r"詳細に分析|多段推論|比較検証|論理的に証明|制約最適化|組合せ最適化|全体制約|"
            r"最大となる.{0,20}組み合わせ|論理矛盾|エラーバジェット)",
            re.I,
        ),
    ),
)

_DETERMINISTIC_PATTERNS: tuple[tuple[TaskKind, re.Pattern[str]], ...] = (
    (
        "structured_extraction",
        re.compile(
            r"(return\s+(only\s+)?valid\s+json|extract\s+.{0,30}json|json\s*schema|"
            r"json形式|jsonで出力|議事録.*抽出|フィールドを抽出)",
            re.I,
        ),
    ),
    (
        "classification",
        re.compile(
            r"(classify|categorize|label\s+this|sentiment\s+of|"
            r"分類して|カテゴリ判定|ラベル付け)",
            re.I,
        ),
    ),
)


class TierSpec(BaseModel):
    """Static profile describing a routing tier."""

    tier: RoutingTier
    model: str
    backend: str
    thinking_param_mode: ThinkingParamMode = "chat_template_kwargs"
    enabled: bool = True
    notes: str = ""


class RouteDecision(BaseModel):
    """Model, tier, and thinking-mode routing decision produced by CapabilityRouter."""

    tier: str
    model: str
    escalated: bool = False
    reason: str = "default-local"
    task_kind: TaskKind = "general"
    enable_thinking: bool = False
    thinking_overridden: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)
    fallback_from: str | None = None
    memory_headroom_ok: bool = True
    headroom_reasons: list[str] = Field(default_factory=list)


def classify_task(
    *,
    prompt: str = "",
    messages: Sequence[Message | dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
    category: str | None = None,
) -> tuple[TaskKind, bool]:
    """Classify a request into ``(task_kind, recommended_enable_thinking)``.

    Deterministic tasks (tool calls, structured JSON extraction, classification,
    short transforms) default to ``enable_thinking=False`` to avoid Qwen3.5
    thinking-token waste. Deep reasoning / planning / debugging tasks default
    to ``enable_thinking=True``.
    """
    if tools:
        return "tool_call", False

    if response_format and response_format.get("type") in {"json_object", "json_schema"}:
        return "structured_extraction", False

    norm_cat = (category or "").strip().lower()
    if norm_cat in _DEEP_REASONING_CATEGORIES or norm_cat.startswith("hard_"):
        if (
            norm_cat in {"debug", "debugging", "root_cause", "code_audit"}
            or "async_code" in norm_cat
        ):
            return "debugging", True
        if (
            norm_cat in {"planning", "plan", "architecture", "design_review"}
            or "triage" in norm_cat
        ):
            return "planning", True
        return "deep_reasoning", True

    if norm_cat in _DETERMINISTIC_CATEGORIES:
        if norm_cat in {"tool", "tool_call"}:
            return "tool_call", False
        if norm_cat in {"classification", "classify"}:
            return "classification", False
        if norm_cat in {"short_transform", "transform", "format", "translate"}:
            return "short_transform", False
        return "structured_extraction", False

    # Inspect latest user prompt text (or full prompt if passed directly)
    text = prompt.strip()
    if not text and messages:
        user_chunks: list[str] = []
        for msg in messages:
            if isinstance(msg, Message):
                role, content = msg.role, msg.content
            else:
                role = str(msg.get("role", ""))
                content = str(msg.get("content", ""))
            if role == "user" and content:
                user_chunks.append(content)
        text = user_chunks[-1].strip() if user_chunks else ""

    for kind, pattern in _DETERMINISTIC_PATTERNS:
        if pattern.search(text):
            return kind, False

    for kind, pattern in _DEEP_REASONING_PATTERNS:
        if pattern.search(text):
            return kind, True

    if text and len(text) <= 240:
        return "short_transform", False

    return "general", False


def build_thinking_extra_body(
    *,
    enable_thinking: bool,
    thinking_param_mode: ThinkingParamMode = "chat_template_kwargs",
    base_extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a fresh ``extra_body`` dict with backend-specific thinking parameters."""
    merged = dict(base_extra_body) if base_extra_body else {}
    if thinking_param_mode == "chat_template_kwargs":
        existing_ctk = merged.get("chat_template_kwargs")
        ctk = dict(existing_ctk) if isinstance(existing_ctk, dict) else {}
        ctk["enable_thinking"] = enable_thinking
        merged["chat_template_kwargs"] = ctk
    elif thinking_param_mode == "none":
        merged.pop("chat_template_kwargs", None)
    return merged


class CapabilityRouter:
    """Three-tier capability and thinking-mode router for AAR.

    Tiers:
    - ``tier1_local``: Kapitsa ANE ON (``Qwen3.5-4B 4-bit``, ``--dflash none
      --slots 1 --mem-budget 6 --private --local --disk-cache 0``).
    - ``tier2_local_burst``: Exclusive on-demand local heavyweight runtime
      (e.g. ``llama-cpp-inkling`` with ``Inkling-2-Mini`` Q2/IQ2), strictly
      gated by ``MemoryGovernor`` headroom checks.
    - ``tier2_remote``: Remote OpenAI-compatible peer (e.g. M5 Max Kapitsa
      ``--peer`` or cloud API), clean fallback when local burst is disabled or
      refused by ``MemoryGovernor``.
    """

    def __init__(
        self,
        *,
        primary_model: str = "qwen3.5-4b",
        escalation_model: str | None = None,
        tier2_local_enabled: bool = False,
        tier2_local_model: str = "inkling-2-mini-iq2",
        tier2_remote_enabled: bool = False,
        tier2_remote_model: str | None = None,
        thinking_param_modes: dict[str, ThinkingParamMode] | None = None,
        memory_governor: MemoryGovernor | None = None,
        tier2_max_pressure_pct: float = 80.0,
        tier2_min_free_swap_mib: float = 512.0,
        auto_escalate_deep_reasoning: bool = False,
    ) -> None:
        self.primary_model = primary_model
        self.escalation_model = escalation_model
        self.tier2_local_enabled = tier2_local_enabled
        self.tier2_local_model = tier2_local_model
        self.tier2_remote_enabled = tier2_remote_enabled or bool(tier2_remote_model)
        self.tier2_remote_model = tier2_remote_model or escalation_model
        self.memory_governor = memory_governor
        self.tier2_max_pressure_pct = tier2_max_pressure_pct
        self.tier2_min_free_swap_mib = tier2_min_free_swap_mib
        self.auto_escalate_deep_reasoning = auto_escalate_deep_reasoning

        default_modes: dict[str, ThinkingParamMode] = {
            "tier1_local": "chat_template_kwargs",
            "tier2_local_burst": "chat_template_kwargs",
            "tier2_remote": "none",
            "primary": "chat_template_kwargs",
            "escalated": "chat_template_kwargs",
        }
        if thinking_param_modes:
            default_modes.update(thinking_param_modes)
        self.thinking_param_modes = default_modes

    def tier_specs(self) -> dict[RoutingTier, TierSpec]:
        """Return descriptive specs for all 3 AAR routing tiers."""
        return {
            "tier1_local": TierSpec(
                tier="tier1_local",
                model=self.primary_model,
                backend="kapitsa-ane",
                thinking_param_mode=self.thinking_param_modes.get(
                    "tier1_local", "chat_template_kwargs"
                ),
                enabled=True,
                notes=(
                    "Kapitsa ANE ON (Qwen3.5-4B 4-bit, --dflash none --slots 1 "
                    "--mem-budget 6 --private --local --disk-cache 0)"
                ),
            ),
            "tier2_local_burst": TierSpec(
                tier="tier2_local_burst",
                model=self.tier2_local_model,
                backend="llama-cpp-inkling",
                thinking_param_mode=self.thinking_param_modes.get(
                    "tier2_local_burst", "chat_template_kwargs"
                ),
                enabled=self.tier2_local_enabled,
                notes=(
                    "Exclusive on-demand local burst (Inkling-2-Mini Q2/IQ2, "
                    "-ngl 99 -np 1 -c 8192 -ctk q8_0 -ctv q4_0), MemoryGovernor-gated"
                ),
            ),
            "tier2_remote": TierSpec(
                tier="tier2_remote",
                model=self.tier2_remote_model or "",
                backend="openai-remote-peer",
                thinking_param_mode=self.thinking_param_modes.get(
                    "tier2_remote", "chat_template_kwargs"
                ),
                enabled=self.tier2_remote_enabled and bool(self.tier2_remote_model),
                notes="Remote OpenAI-compatible peer (M5 Max Kapitsa --peer or cloud API)",
            ),
        }

    def select(
        self,
        *,
        attempt: int = 1,
        last_score: float | None = None,
        prompt: str = "",
        messages: Sequence[Message | dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        category: str | None = None,
        requested_tier: str | None = None,
        explicit_enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        requested_model: str | None = None,
    ) -> RouteDecision:
        """Select routing tier, model, and ``enable_thinking`` policy for a request."""
        # Backward-compatible escalation path when only escalation_model is set
        # and no Phase 2 tier routing was requested.
        if (
            requested_tier is None
            and self.escalation_model
            and not self.tier2_local_enabled
            and not self.tier2_remote_enabled
            and attempt >= 3
            and (last_score is None or last_score < 0.5)
        ):
            task_kind, recommended_thinking = classify_task(
                prompt=prompt,
                messages=messages,
                tools=tools,
                response_format=response_format,
                category=category,
            )
            enable_thinking, overridden = self._resolve_thinking(
                recommended=recommended_thinking,
                explicit_enable_thinking=explicit_enable_thinking,
                extra_body=extra_body,
            )
            mode = self.thinking_param_modes.get("escalated", "chat_template_kwargs")
            return RouteDecision(
                tier="escalated",
                model=self.escalation_model,
                escalated=True,
                reason=f"attempt={attempt}, last_score={last_score}",
                task_kind=task_kind,
                enable_thinking=enable_thinking,
                thinking_overridden=overridden,
                extra_body=build_thinking_extra_body(
                    enable_thinking=enable_thinking,
                    thinking_param_mode=mode,
                    base_extra_body=extra_body,
                ),
            )

        return self.route_request(
            prompt=prompt,
            messages=messages,
            tools=tools,
            response_format=response_format,
            category=category,
            requested_tier=requested_tier,
            explicit_enable_thinking=explicit_enable_thinking,
            extra_body=extra_body,
            requested_model=requested_model,
            attempt=attempt,
            last_score=last_score,
        )

    def route_request(
        self,
        *,
        prompt: str = "",
        messages: Sequence[Message | dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        category: str | None = None,
        requested_tier: str | None = None,
        explicit_enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        requested_model: str | None = None,
        attempt: int = 1,
        last_score: float | None = None,
    ) -> RouteDecision:
        """Full 3-tier + thinking-mode policy routing."""
        task_kind, recommended_thinking = classify_task(
            prompt=prompt,
            messages=messages,
            tools=tools,
            response_format=response_format,
            category=category,
        )
        enable_thinking, overridden = self._resolve_thinking(
            recommended=recommended_thinking,
            explicit_enable_thinking=explicit_enable_thinking,
            extra_body=extra_body,
        )

        retry_escalation = attempt >= 3 and (last_score is None or last_score < 0.5)
        explicit_remote_model = (
            requested_tier is None
            and self._has_remote()
            and requested_model is not None
            and requested_model == self.tier2_remote_model
            and self.tier2_remote_model != self.primary_model
        )
        wants_tier2 = (
            requested_tier in {"tier2", "tier2_local_burst", "tier2_remote"}
            or explicit_remote_model
            or retry_escalation
            or (
                self.auto_escalate_deep_reasoning
                and task_kind in {"deep_reasoning", "planning", "debugging"}
                and (self.tier2_local_enabled or self._has_remote())
            )
        )

        if not wants_tier2 or requested_tier == "tier1_local":
            return self._build_decision(
                tier="tier1_local",
                model=requested_model or self.primary_model,
                escalated=False,
                reason="local-first" if requested_tier != "tier1_local" else "explicit-tier1_local",
                task_kind=task_kind,
                enable_thinking=enable_thinking,
                overridden=overridden,
                extra_body=extra_body,
            )

        # Explicit remote tier request (or direct selection of the configured remote model)
        if requested_tier == "tier2_remote" or explicit_remote_model:
            if self._has_remote():
                remote_model = str(self.tier2_remote_model)
                if (
                    requested_model
                    and requested_model != self.primary_model
                    and requested_model not in {"auto", "default"}
                ):
                    remote_model = requested_model
                return self._build_decision(
                    tier="tier2_remote",
                    model=remote_model,
                    escalated=True,
                    reason=(
                        "explicit-tier2_remote"
                        if requested_tier == "tier2_remote"
                        else "explicit-remote-model"
                    ),
                    task_kind=task_kind,
                    enable_thinking=enable_thinking,
                    overridden=overridden,
                    extra_body=extra_body,
                )
            return self._build_decision(
                tier="tier1_local",
                model=requested_model or self.primary_model,
                escalated=False,
                reason="tier2_remote_unconfigured -> fallback_tier1_local",
                task_kind=task_kind,
                enable_thinking=enable_thinking,
                overridden=overridden,
                extra_body=extra_body,
                fallback_from="tier2_remote",
            )

        # Tier-2 local burst candidate (explicit or automatic escalation)
        if self.tier2_local_enabled:
            headroom = self._check_headroom()
            if headroom is None or headroom.allowed:
                return self._build_decision(
                    tier="tier2_local_burst",
                    model=self.tier2_local_model,
                    escalated=True,
                    reason="tier2_local_burst_admitted",
                    task_kind=task_kind,
                    enable_thinking=enable_thinking,
                    overridden=overridden,
                    extra_body=extra_body,
                    memory_headroom_ok=True,
                )
            # Refused by MemoryGovernor -> clean fallback
            if self._has_remote():
                return self._build_decision(
                    tier="tier2_remote",
                    model=str(self.tier2_remote_model),
                    escalated=True,
                    reason="memory_governor_refused_tier2_local -> fallback_tier2_remote",
                    task_kind=task_kind,
                    enable_thinking=enable_thinking,
                    overridden=overridden,
                    extra_body=extra_body,
                    fallback_from="tier2_local_burst",
                    memory_headroom_ok=False,
                    headroom_reasons=headroom.reasons,
                )
            return self._build_decision(
                tier="tier1_local",
                model=requested_model or self.primary_model,
                escalated=False,
                reason="memory_governor_refused_tier2_local -> fallback_tier1_local",
                task_kind=task_kind,
                enable_thinking=enable_thinking,
                overridden=overridden,
                extra_body=extra_body,
                fallback_from="tier2_local_burst",
                memory_headroom_ok=False,
                headroom_reasons=headroom.reasons,
            )

        # Tier-2 local disabled -> use remote peer if available
        if self._has_remote():
            remote_reason = (
                f"auto_escalate_{task_kind} -> tier2_remote"
                if (
                    self.auto_escalate_deep_reasoning
                    and requested_tier is None
                    and not retry_escalation
                )
                else "tier2_local_disabled -> fallback_tier2_remote"
            )
            return self._build_decision(
                tier="tier2_remote",
                model=str(self.tier2_remote_model),
                escalated=True,
                reason=remote_reason,
                task_kind=task_kind,
                enable_thinking=enable_thinking,
                overridden=overridden,
                extra_body=extra_body,
                fallback_from="tier2_local_burst"
                if requested_tier == "tier2_local_burst"
                else None,
            )

        return self._build_decision(
            tier="tier1_local",
            model=requested_model or self.primary_model,
            escalated=False,
            reason="tier2_unavailable -> fallback_tier1_local",
            task_kind=task_kind,
            enable_thinking=enable_thinking,
            overridden=overridden,
            extra_body=extra_body,
            fallback_from=requested_tier if requested_tier != "tier1_local" else None,
        )

    def _has_remote(self) -> bool:
        return self.tier2_remote_enabled and bool(self.tier2_remote_model)

    def _check_headroom(self) -> HeadroomDecision | None:
        if self.memory_governor is None:
            return None
        return self.memory_governor.check_tier2_headroom(
            max_pressure_pct=self.tier2_max_pressure_pct,
            min_free_swap_mib=self.tier2_min_free_swap_mib,
            remote_available=self._has_remote(),
        )

    @staticmethod
    def _resolve_thinking(
        *,
        recommended: bool,
        explicit_enable_thinking: bool | None,
        extra_body: dict[str, Any] | None,
    ) -> tuple[bool, bool]:
        if explicit_enable_thinking is not None:
            return bool(explicit_enable_thinking), True
        if extra_body:
            ctk = extra_body.get("chat_template_kwargs")
            if isinstance(ctk, dict) and isinstance(ctk.get("enable_thinking"), bool):
                return bool(ctk["enable_thinking"]), True
        return recommended, False

    def _build_decision(
        self,
        *,
        tier: RoutingTier,
        model: str,
        escalated: bool,
        reason: str,
        task_kind: TaskKind,
        enable_thinking: bool,
        overridden: bool,
        extra_body: dict[str, Any] | None,
        fallback_from: str | None = None,
        memory_headroom_ok: bool = True,
        headroom_reasons: list[str] | None = None,
    ) -> RouteDecision:
        mode = self.thinking_param_modes.get(tier, "chat_template_kwargs")
        return RouteDecision(
            tier=tier,
            model=model,
            escalated=escalated,
            reason=reason,
            task_kind=task_kind,
            enable_thinking=enable_thinking,
            thinking_overridden=overridden,
            extra_body=build_thinking_extra_body(
                enable_thinking=enable_thinking,
                thinking_param_mode=mode,
                base_extra_body=extra_body,
            ),
            fallback_from=fallback_from,
            memory_headroom_ok=memory_headroom_ok,
            headroom_reasons=list(headroom_reasons) if headroom_reasons else [],
        )


__all__ = [
    "CapabilityRouter",
    "RouteDecision",
    "RoutingTier",
    "TaskKind",
    "ThinkingParamMode",
    "TierSpec",
    "build_thinking_extra_body",
    "classify_task",
]
