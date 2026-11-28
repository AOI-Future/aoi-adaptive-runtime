"""Tests for CapabilityRouter (enable_thinking + 3 tiers) and AdaptiveComputeScheduler."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from aar.adapters.base import Message
from aar.memory_governor import MemoryGovernor
from aar.router import CapabilityRouter
from aar.scheduler import (
    AdaptiveComputeScheduler,
    QueueFullError,
    QueueTimeoutError,
)


def test_router_auto_thinking_mode_and_caller_override() -> None:
    router = CapabilityRouter(primary_model="qwen3.5-4b")

    # Tool-calling -> thinking OFF
    d_tool = router.route_request(
        messages=[Message(role="user", content="Create a ticket")],
        tools=[{"type": "function", "function": {"name": "ticket", "parameters": {}}}],
    )
    assert d_tool.task_kind == "tool_call"
    assert d_tool.enable_thinking is False
    assert d_tool.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    # JSON schema extraction -> thinking OFF
    d_json = router.route_request(
        messages=[Message(role="user", content="議事録からアクション項目をJSONで抽出して")],
        response_format={"type": "json_object"},
    )
    assert d_json.task_kind == "structured_extraction"
    assert d_json.enable_thinking is False
    assert d_json.extra_body["chat_template_kwargs"]["enable_thinking"] is False

    # Deep debugging / architecture review -> thinking ON
    d_debug = router.route_request(
        messages=[
            Message(
                role="user",
                content="Investigate the root cause of this deadlock and propose a migration plan.",
            )
        ]
    )
    assert d_debug.task_kind in {"debugging", "planning"}
    assert d_debug.enable_thinking is True
    assert d_debug.extra_body["chat_template_kwargs"]["enable_thinking"] is True

    # Japanese design review -> thinking ON
    d_ja_plan = router.route_request(
        messages=[
            Message(role="user", content="このシステムの設計レビューとトレードオフを分析して")
        ]
    )
    assert d_ja_plan.enable_thinking is True

    # Explicit caller override ALWAYS wins (via explicit param or chat_template_kwargs)
    d_override_on = router.route_request(
        messages=[Message(role="user", content="Create a ticket")],
        tools=[{"type": "function", "function": {"name": "ticket", "parameters": {}}}],
        explicit_enable_thinking=True,
    )
    assert d_override_on.enable_thinking is True
    assert d_override_on.thinking_overridden is True
    assert d_override_on.extra_body["chat_template_kwargs"]["enable_thinking"] is True

    d_override_off = router.route_request(
        messages=[Message(role="user", content="Root cause analysis of deadlock")],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert d_override_off.enable_thinking is False
    assert d_override_off.thinking_overridden is True


def test_router_three_tier_policy_and_memory_governor_fallback() -> None:
    # Healthy headroom -> tier2_local_burst admitted
    healthy_gov = MemoryGovernor(
        sampler=lambda: (2000.0, 2000.0),
        pressure_sampler=lambda: (62.0, 2048.0),
    )
    router_ok = CapabilityRouter(
        primary_model="qwen3.5-4b",
        tier2_local_enabled=True,
        tier2_local_model="inkling-2-mini-iq2",
        tier2_remote_enabled=True,
        tier2_remote_model="inkling-2-mini:nvfp4",
        memory_governor=healthy_gov,
        tier2_max_pressure_pct=80.0,
    )
    d_burst = router_ok.route_request(
        messages=[Message(role="user", content="Deep architecture review")],
        requested_tier="tier2_local_burst",
    )
    assert d_burst.tier == "tier2_local_burst"
    assert d_burst.model == "inkling-2-mini-iq2"
    assert d_burst.memory_headroom_ok is True

    # High memory pressure (88% > 80%) -> refuses tier2_local_burst, falls back to tier2_remote
    pressured_gov = MemoryGovernor(
        sampler=lambda: (4500.0, 7800.0),
        pressure_sampler=lambda: (88.0, 256.0),
    )
    router_fallback_remote = CapabilityRouter(
        primary_model="qwen3.5-4b",
        tier2_local_enabled=True,
        tier2_local_model="inkling-2-mini-iq2",
        tier2_remote_enabled=True,
        tier2_remote_model="inkling-2-mini:nvfp4",
        memory_governor=pressured_gov,
        tier2_max_pressure_pct=80.0,
    )
    d_fb_remote = router_fallback_remote.route_request(
        messages=[Message(role="user", content="Deep architecture review")],
        requested_tier="tier2_local_burst",
    )
    assert d_fb_remote.tier == "tier2_remote"
    assert d_fb_remote.model == "inkling-2-mini:nvfp4"
    assert d_fb_remote.fallback_from == "tier2_local_burst"
    assert d_fb_remote.memory_headroom_ok is False
    assert d_fb_remote.headroom_reasons

    # High pressure with no remote peer -> clean fallback to tier1_local
    router_fallback_t1 = CapabilityRouter(
        primary_model="qwen3.5-4b",
        tier2_local_enabled=True,
        tier2_local_model="inkling-2-mini-iq2",
        tier2_remote_enabled=False,
        memory_governor=pressured_gov,
        tier2_max_pressure_pct=80.0,
    )
    d_fb_t1 = router_fallback_t1.route_request(
        messages=[Message(role="user", content="Deep architecture review")],
        requested_tier="tier2_local_burst",
    )
    assert d_fb_t1.tier == "tier1_local"
    assert d_fb_t1.fallback_from == "tier2_local_burst"
    assert d_fb_t1.memory_headroom_ok is False


def test_scheduler_enforces_max_concurrency_1_and_priority_order() -> None:
    sched = AdaptiveComputeScheduler(
        hardware_profile="m1_16gb",
        max_queue_depth=8,
        default_timeout_sec=5.0,
    )
    assert sched.max_concurrency == 1

    active_now = 0
    max_seen = 0
    order: list[str] = []
    lock = threading.Lock()
    first_started = threading.Event()
    release_first = threading.Event()

    def run_first() -> str:
        nonlocal active_now, max_seen
        with lock:
            active_now += 1
            max_seen = max(max_seen, active_now)
            order.append("first")
        first_started.set()
        release_first.wait(timeout=2.0)
        with lock:
            active_now -= 1
        return "first"

    def make_worker(label: str) -> callable:
        def _work() -> str:
            nonlocal active_now, max_seen
            with lock:
                active_now += 1
                max_seen = max(max_seen, active_now)
                order.append(label)
            time.sleep(0.01)
            with lock:
                active_now -= 1
            return label

        return _work

    t1 = threading.Thread(target=lambda: sched.execute(run_first, priority=0))
    t1.start()
    assert first_started.wait(timeout=1.0)

    # Enqueue low priority first, then high priority while slot 0 is occupied
    t_low = threading.Thread(target=lambda: sched.execute(make_worker("low"), priority=-2))
    t_high = threading.Thread(target=lambda: sched.execute(make_worker("high"), priority=5))
    t_low.start()
    time.sleep(0.02)
    t_high.start()
    time.sleep(0.02)

    release_first.set()
    t1.join(timeout=2.0)
    t_low.join(timeout=2.0)
    t_high.join(timeout=2.0)

    assert max_seen == 1
    assert order == ["first", "high", "low"]
    stats = sched.stats()
    assert stats.max_observed_concurrency == 1
    assert stats.total_completed == 3
    assert stats.max_queue_wait_ms > 0.0


def test_scheduler_enforces_queue_depth_and_timeout() -> None:
    sched = AdaptiveComputeScheduler(max_concurrency=1, max_queue_depth=1, default_timeout_sec=5.0)
    started = threading.Event()
    release = threading.Event()

    def blocker() -> None:
        started.set()
        release.wait(timeout=2.0)

    t1 = threading.Thread(target=lambda: sched.execute(blocker))
    t1.start()
    assert started.wait(timeout=1.0)

    # Occupy the single waiting queue slot
    t2_errors: list[Exception] = []

    def waiter_one() -> None:
        try:
            sched.execute(lambda: None, timeout_sec=0.05)
        except Exception as exc:  # noqa: BLE001
            t2_errors.append(exc)

    t2 = threading.Thread(target=waiter_one)
    t2.start()
    time.sleep(0.01)

    # Second waiter must immediately fail with QueueFullError
    with pytest.raises(QueueFullError):
        sched.execute(lambda: "never", timeout_sec=1.0)

    # Wait for t2 to hit its per-request timeout while blocker is still running
    t2.join(timeout=1.0)
    assert len(t2_errors) == 1
    assert isinstance(t2_errors[0], QueueTimeoutError)

    release.set()
    t1.join(timeout=2.0)

    stats = sched.stats()
    assert stats.total_rejected_full == 1
    assert stats.total_timed_out == 1


def test_scheduler_execute_async_serializes_correctly() -> None:
    sched = AdaptiveComputeScheduler(hardware_profile="m1_16gb")

    async def _run() -> list[int]:
        results = await asyncio.gather(
            sched.execute_async(lambda: 1),
            sched.execute_async(lambda: 2),
        )
        return [val for val, _metrics in results]

    out = asyncio.run(_run())
    assert sorted(out) == [1, 2]
    assert sched.stats().max_observed_concurrency == 1
