"""Tests for MemoryGovernor RSS budget and swap-delta guardrails."""

from __future__ import annotations

from aar.memory_governor.governor import MemoryGovernor


def _make_sampler(sequence: list[tuple[float, float | None]]):
    it = iter(sequence)

    def _sample() -> tuple[float, float | None]:
        return next(it)

    return _sample


def test_preexisting_host_swap_does_not_false_positive() -> None:
    # Even if host already uses 7400 MiB swap at baseline, stable swap delta=0 is OK.
    sampler = _make_sampler(
        [
            (250.0, 7400.0),  # baseline
            (260.0, 7400.0),
            (265.0, 7400.5),  # sub-MiB noise
            (262.0, 7400.0),
        ]
    )
    gov = MemoryGovernor(memory_budget_gib=6.0, max_swap_delta_mib=256.0, sampler=sampler)
    gov.record_baseline()

    for _ in range(3):
        decision = gov.sample()
        assert decision.action == "ok"
        assert decision.sustained_swap_growth is False
        assert decision.budget_breached is False


def test_sustained_swap_growth_triggers_shed_load() -> None:
    # 3 consecutive increases >= 1 MiB should flag sustained swap growth
    sampler = _make_sampler(
        [
            (300.0, 1000.0),  # baseline
            (310.0, 1010.0),  # +10
            (320.0, 1025.0),  # +25
            (330.0, 1045.0),  # +45 -> 3rd consecutive growth step
        ]
    )
    gov = MemoryGovernor(
        memory_budget_gib=6.0,
        max_swap_delta_mib=256.0,
        sustained_growth_samples=3,
        sampler=sampler,
    )
    gov.record_baseline()

    d1 = gov.sample()
    d2 = gov.sample()
    d3 = gov.sample()

    assert d1.action == "ok"
    assert d2.action == "ok"
    assert d3.action == "shed_load"
    assert d3.sustained_swap_growth is True
    assert gov.summary().sustained_swap_growth is True


def test_swap_delta_limit_and_rss_budget_guard() -> None:
    # Test throttle at >=85% RSS budget, then shed_load on RSS > budget
    budget_mib = 1024.0  # 1 GiB
    sampler = _make_sampler(
        [
            (400.0, 500.0),   # baseline
            (900.0, 500.0),   # 87.9% of 1024 -> throttle
            (1100.0, 500.0),  # > 1024 -> shed_load (budget breach)
            (400.0, 800.0),   # swap delta +300 > 200 -> shed_load
        ]
    )
    gov = MemoryGovernor(
        memory_budget_gib=1.0,
        max_swap_delta_mib=200.0,
        sustained_growth_samples=3,
        sampler=sampler,
    )
    gov.record_baseline()
    assert budget_mib == gov.budget_mib

    d_throttle = gov.sample()
    assert d_throttle.action == "throttle"
    assert d_throttle.budget_breached is False

    d_rss_breach = gov.sample()
    assert d_rss_breach.action == "shed_load"
    assert d_rss_breach.budget_breached is True

    d_swap_breach = gov.sample()
    assert d_swap_breach.action == "shed_load"
    assert d_swap_breach.swap_delta_mib == 300.0

    summary = gov.summary()
    assert summary.peak_rss_mib == 1100.0
    assert summary.max_swap_delta_mib == 300.0
    assert summary.budget_breached is True
