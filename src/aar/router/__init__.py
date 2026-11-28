"""Capability Router — thinking-mode policy and 3-tier local-first routing."""

from aar.router.policy import (
    CapabilityRouter,
    RouteDecision,
    RoutingTier,
    TaskKind,
    ThinkingParamMode,
    TierSpec,
    build_thinking_extra_body,
    classify_task,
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
