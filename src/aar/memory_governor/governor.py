"""Memory Governor — tracks RSS budgets and swap deltas to prevent sustained swap growth."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from aar.telemetry.metrics import read_process_rss_mib, read_swapusage

GovernorAction = Literal["ok", "throttle", "shed_load"]
MemorySamplerFn = Callable[[], tuple[float, float | None]]
PressureSamplerFn = Callable[[], tuple[float | None, float | None]]


def default_memory_sampler() -> tuple[float, float | None]:
    """Read current process RSS (MiB) and host swap used (MiB)."""
    rss_mib = read_process_rss_mib()
    swap = read_swapusage()
    swap_used_mib = swap.used_mib if swap is not None else None
    return rss_mib, swap_used_mib


def default_pressure_sampler() -> tuple[float | None, float | None]:
    """Read host memory utilization (%) and free swap (MiB)."""
    pressure_pct: float | None = None
    try:
        pressure_pct = round(float(psutil.virtual_memory().percent), 2)
    except Exception:
        pressure_pct = None
    swap = read_swapusage()
    free_swap_mib = swap.free_mib if swap is not None else None
    return pressure_pct, free_swap_mib


class HeadroomDecision(BaseModel):
    """Result of evaluating host memory/swap headroom before a Tier-2 local burst."""

    allowed: bool
    memory_pressure_pct: float | None = None
    free_swap_mib: float | None = None
    max_pressure_pct: float = 80.0
    min_free_swap_mib: float = 512.0
    reasons: list[str] = Field(default_factory=list)
    recommended_fallback: Literal["tier2_local_burst", "tier2_remote", "tier1_local"] = (
        "tier2_local_burst"
    )


class MemorySample(BaseModel):
    """Single point-in-time memory & swap observation."""

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    rss_mib: float
    swap_used_mib: float | None = None
    swap_delta_mib: float = 0.0


class GovernorDecision(BaseModel):
    """Actionable control decision returned after sampling memory/swap state."""

    action: GovernorAction
    rss_mib: float
    budget_mib: float
    swap_used_mib: float | None = None
    swap_delta_mib: float = 0.0
    sustained_swap_growth: bool = False
    budget_breached: bool = False
    reasons: list[str] = Field(default_factory=list)


class GovernorSummary(BaseModel):
    """Summary statistics over a MemoryGovernor monitoring window."""

    sample_count: int
    budget_mib: float
    peak_rss_mib: float
    baseline_swap_mib: float | None
    latest_swap_mib: float | None
    max_swap_delta_mib: float
    sustained_swap_growth: bool
    budget_breached: bool


class MemoryGovernor:
    """Monitors process RSS and host swap deltas against AAR memory guardrails.

    Target on M1 Mac mini 16GB:
    - Inference-related memory <= 6 GiB (configurable via ``memory_budget_gib``)
    - No sustained swap growth during a run (tracks swap deltas relative to baseline
      so pre-existing host swap does not trigger false positives)
    """

    def __init__(
        self,
        *,
        memory_budget_gib: float = 6.0,
        max_swap_delta_mib: float = 256.0,
        sustained_growth_samples: int = 3,
        min_swap_step_mib: float = 1.0,
        throttle_ratio: float = 0.85,
        sampler: MemorySamplerFn | None = None,
        pressure_sampler: PressureSamplerFn | None = None,
    ) -> None:
        if memory_budget_gib <= 0:
            raise ValueError("memory_budget_gib must be positive")
        if max_swap_delta_mib < 0:
            raise ValueError("max_swap_delta_mib must be non-negative")
        if sustained_growth_samples < 2:
            raise ValueError("sustained_growth_samples must be at least 2")

        self.budget_mib = memory_budget_gib * 1024.0
        self.max_swap_delta_mib = max_swap_delta_mib
        self.sustained_growth_samples = sustained_growth_samples
        self.min_swap_step_mib = min_swap_step_mib
        self.throttle_ratio = throttle_ratio
        self._sampler: MemorySamplerFn = sampler or default_memory_sampler
        self._pressure_sampler: PressureSamplerFn = pressure_sampler or default_pressure_sampler

        self._baseline_swap_mib: float | None = None
        self._samples: list[MemorySample] = []
        self._sustained_growth_seen = False
        self._budget_breach_seen = False

    @property
    def samples(self) -> list[MemorySample]:
        return list(self._samples)

    def record_baseline(self) -> MemorySample:
        """Capture baseline RSS and swap usage before workload execution starts."""
        rss_mib, swap_used_mib = self._sampler()
        self._baseline_swap_mib = swap_used_mib
        sample = MemorySample(
            rss_mib=round(rss_mib, 2),
            swap_used_mib=round(swap_used_mib, 2) if swap_used_mib is not None else None,
            swap_delta_mib=0.0,
        )
        self._samples = [sample]
        self._sustained_growth_seen = False
        self._budget_breach_seen = rss_mib > self.budget_mib
        return sample

    def sample(self) -> GovernorDecision:
        """Take a new memory/swap observation and evaluate guardrails."""
        if not self._samples:
            self.record_baseline()

        rss_mib, swap_used_mib = self._sampler()
        if self._baseline_swap_mib is None and swap_used_mib is not None:
            self._baseline_swap_mib = swap_used_mib

        swap_delta_mib = 0.0
        if swap_used_mib is not None and self._baseline_swap_mib is not None:
            swap_delta_mib = round(swap_used_mib - self._baseline_swap_mib, 2)

        sample = MemorySample(
            rss_mib=round(rss_mib, 2),
            swap_used_mib=round(swap_used_mib, 2) if swap_used_mib is not None else None,
            swap_delta_mib=swap_delta_mib,
        )
        self._samples.append(sample)

        reasons: list[str] = []
        action: GovernorAction = "ok"

        budget_breached = rss_mib > self.budget_mib
        if budget_breached:
            self._budget_breach_seen = True
            action = "shed_load"
            reasons.append(f"RSS {rss_mib:.1f} MiB exceeds budget {self.budget_mib:.1f} MiB")
        elif rss_mib >= self.budget_mib * self.throttle_ratio:
            action = "throttle"
            reasons.append(
                f"RSS {rss_mib:.1f} MiB reached >= {int(self.throttle_ratio * 100)}% of budget"
            )

        if swap_delta_mib > self.max_swap_delta_mib:
            action = "shed_load"
            reasons.append(
                f"Swap delta +{swap_delta_mib:.1f} MiB exceeds "
                f"limit {self.max_swap_delta_mib:.1f} MiB"
            )
        elif self.max_swap_delta_mib > 0 and swap_delta_mib >= self.max_swap_delta_mib * 0.75:
            if action == "ok":
                action = "throttle"
            reasons.append(
                f"Swap delta +{swap_delta_mib:.1f} MiB approaching "
                f"limit {self.max_swap_delta_mib:.1f} MiB"
            )

        sustained_growth = self._detect_sustained_swap_growth()
        if sustained_growth:
            self._sustained_growth_seen = True
            action = "shed_load"
            reasons.append(
                f"Sustained swap growth across {self.sustained_growth_samples} consecutive samples"
            )

        return GovernorDecision(
            action=action,
            rss_mib=sample.rss_mib,
            budget_mib=round(self.budget_mib, 2),
            swap_used_mib=sample.swap_used_mib,
            swap_delta_mib=swap_delta_mib,
            sustained_swap_growth=sustained_growth,
            budget_breached=budget_breached,
            reasons=reasons,
        )

    def _detect_sustained_swap_growth(self) -> bool:
        """Return True if the last N consecutive swap transitions all increased meaningfully."""
        needed_points = self.sustained_growth_samples + 1
        swap_points = [s.swap_used_mib for s in self._samples if s.swap_used_mib is not None]
        if len(swap_points) < needed_points:
            return False
        window = swap_points[-needed_points:]
        return all(
            (window[i + 1] - window[i]) >= self.min_swap_step_mib
            for i in range(len(window) - 1)
        )

    def check_tier2_headroom(
        self,
        *,
        max_pressure_pct: float = 80.0,
        min_free_swap_mib: float = 512.0,
        remote_available: bool = False,
    ) -> HeadroomDecision:
        """Check whether host memory pressure & swap headroom safely allow Tier-2 burst."""
        pressure_pct, free_swap_mib = self._pressure_sampler()
        reasons: list[str] = []

        if pressure_pct is not None and pressure_pct > max_pressure_pct:
            reasons.append(
                f"Host memory pressure {pressure_pct:.1f}% exceeds threshold "
                f"{max_pressure_pct:.1f}%"
            )

        if free_swap_mib is not None and free_swap_mib < min_free_swap_mib:
            reasons.append(
                f"Free swap {free_swap_mib:.1f} MiB is below safety floor "
                f"{min_free_swap_mib:.1f} MiB"
            )

        if self._sustained_growth_seen:
            reasons.append("Sustained swap growth was already observed in this session")

        allowed = len(reasons) == 0
        fallback: Literal["tier2_local_burst", "tier2_remote", "tier1_local"] = (
            "tier2_local_burst"
            if allowed
            else ("tier2_remote" if remote_available else "tier1_local")
        )
        return HeadroomDecision(
            allowed=allowed,
            memory_pressure_pct=pressure_pct,
            free_swap_mib=free_swap_mib,
            max_pressure_pct=max_pressure_pct,
            min_free_swap_mib=min_free_swap_mib,
            reasons=reasons,
            recommended_fallback=fallback,
        )

    def read_pressure_snapshot(self) -> tuple[float | None, float | None]:
        """Return ``(memory_pressure_pct, free_swap_mib)`` from the configured sampler."""
        return self._pressure_sampler()

    def summary(self) -> GovernorSummary:
        """Return aggregate memory & swap metrics for the monitored period."""
        if not self._samples:
            return GovernorSummary(
                sample_count=0,
                budget_mib=round(self.budget_mib, 2),
                peak_rss_mib=0.0,
                baseline_swap_mib=None,
                latest_swap_mib=None,
                max_swap_delta_mib=0.0,
                sustained_swap_growth=False,
                budget_breached=False,
            )
        return GovernorSummary(
            sample_count=len(self._samples),
            budget_mib=round(self.budget_mib, 2),
            peak_rss_mib=max(s.rss_mib for s in self._samples),
            baseline_swap_mib=self._baseline_swap_mib,
            latest_swap_mib=self._samples[-1].swap_used_mib,
            max_swap_delta_mib=max(s.swap_delta_mib for s in self._samples),
            sustained_swap_growth=self._sustained_growth_seen,
            budget_breached=self._budget_breach_seen,
        )
