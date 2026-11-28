"""Adaptive Compute Scheduler — bounded priority queue & concurrency serialization.

Phase 1 benchmarks on Apple M1 16GB (68 GB/s memory bandwidth) proved that
``concurrency=2`` at 8K context degrades decode speed sharply (38 -> 10 tok/s)
and doubles TTFT. This scheduler enforces ``max_concurrency=1`` by default on
M1 16GB (configurable by hardware profile), bounds queue depth to protect host
RAM, enforces per-request queue wait deadlines, and tracks queue telemetry.
"""

from __future__ import annotations

import asyncio
import heapq
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

ComputeBackend = Literal["auto", "ane", "gpu", "cpu", "mock"]
T = TypeVar("T")

HARDWARE_PROFILE_DEFAULTS: dict[str, tuple[int, ComputeBackend]] = {
    "m1_16gb": (1, "ane"),
    "apple_high_ram": (2, "ane"),
    "x86_cpu": (1, "cpu"),
    "auto": (1, "auto"),
}


class SchedulerError(RuntimeError):
    """Base error raised by AdaptiveComputeScheduler."""


class QueueFullError(SchedulerError):
    """Raised when the scheduler waiting queue has reached ``max_queue_depth``."""


class QueueTimeoutError(SchedulerError):
    """Raised when a request exceeds its queue wait deadline before getting a slot."""


class ComputeAllocation(BaseModel):
    """Target compute allocation policy for a single inference step."""

    backend: ComputeBackend = "auto"
    max_concurrency: int = Field(default=1, ge=1, le=16)
    priority: int = Field(default=0, ge=-10, le=10)


class ScheduleMetrics(BaseModel):
    """Per-request scheduling telemetry returned alongside execution."""

    queue_wait_ms: float = Field(ge=0.0)
    run_time_ms: float = Field(ge=0.0)
    priority: int = 0
    active_at_start: int = 1


class SchedulerStats(BaseModel):
    """Live telemetry snapshot for ``AdaptiveComputeScheduler``."""

    hardware_profile: str
    default_backend: ComputeBackend
    max_concurrency: int
    max_queue_depth: int
    active_count: int
    queued_count: int
    max_observed_concurrency: int
    total_admitted: int
    total_completed: int
    total_rejected_full: int
    total_timed_out: int
    last_queue_wait_ms: float
    avg_queue_wait_ms: float
    max_queue_wait_ms: float


@dataclass(order=True)
class _Waiter:
    neg_priority: int
    seq: int
    cancelled: bool = False


class AdaptiveComputeScheduler:
    """Thread-safe & async-compatible priority queue scheduler with strict slot caps."""

    def __init__(
        self,
        *,
        default_backend: ComputeBackend | None = None,
        max_concurrency: int | None = None,
        max_queue_depth: int = 16,
        hardware_profile: str = "m1_16gb",
        default_timeout_sec: float = 30.0,
    ) -> None:
        prof_conc, prof_backend = HARDWARE_PROFILE_DEFAULTS.get(
            hardware_profile, HARDWARE_PROFILE_DEFAULTS["m1_16gb"]
        )
        effective_conc = prof_conc if max_concurrency is None else max_concurrency
        effective_backend = prof_backend if default_backend is None else default_backend

        if effective_conc < 1:
            raise ValueError("max_concurrency must be >= 1")
        if max_queue_depth < 0:
            raise ValueError("max_queue_depth must be >= 0")
        if default_timeout_sec <= 0:
            raise ValueError("default_timeout_sec must be positive")

        self.hardware_profile = hardware_profile
        self.default_backend: ComputeBackend = effective_backend
        self.max_concurrency = effective_conc
        self.max_queue_depth = max_queue_depth
        self.default_timeout_sec = default_timeout_sec

        self._cond = threading.Condition()
        self._active = 0
        self._throttled = False
        self._seq = 0
        self._heap: list[_Waiter] = []

        self._max_observed_concurrency = 0
        self._total_admitted = 0
        self._total_completed = 0
        self._total_rejected_full = 0
        self._total_timed_out = 0
        self._total_queue_wait_ms = 0.0
        self._last_queue_wait_ms = 0.0
        self._max_queue_wait_ms = 0.0

    def set_throttled(self, throttled: bool) -> None:
        """Dynamically clamp concurrency to 1 when under memory pressure."""
        with self._cond:
            self._throttled = throttled
            self._cond.notify_all()

    def allocate(self, *, throttled: bool = False, priority: int = 0) -> ComputeAllocation:
        """Return a safe allocation; clamps concurrency to 1 under memory pressure."""
        eff_conc = 1 if (throttled or self._throttled) else self.max_concurrency
        clamped_prio = max(-10, min(10, priority))
        return ComputeAllocation(
            backend=self.default_backend,
            max_concurrency=eff_conc,
            priority=clamped_prio,
        )

    def _effective_limit_locked(self) -> int:
        return 1 if self._throttled else self.max_concurrency

    def _prune_cancelled_locked(self) -> None:
        while self._heap and self._heap[0].cancelled:
            heapq.heappop(self._heap)

    def _live_queued_locked(self) -> int:
        return sum(1 for w in self._heap if not w.cancelled)

    def _acquire_slot(
        self,
        *,
        priority: int,
        timeout_sec: float | None,
    ) -> tuple[float, int]:
        clamped_prio = max(-10, min(10, priority))
        wait_timeout = self.default_timeout_sec if timeout_sec is None else timeout_sec
        if wait_timeout <= 0:
            raise ValueError("timeout_sec must be positive")

        enqueue_ts = time.perf_counter()
        deadline = enqueue_ts + wait_timeout

        with self._cond:
            self._prune_cancelled_locked()
            limit = self._effective_limit_locked()

            # Fast path: slot free and nobody waiting
            if self._active < limit and not self._heap:
                self._active += 1
                self._total_admitted += 1
                self._max_observed_concurrency = max(
                    self._max_observed_concurrency, self._active
                )
                self._last_queue_wait_ms = 0.0
                return 0.0, self._active

            # Bounded queue depth check
            if self._live_queued_locked() >= self.max_queue_depth:
                self._total_rejected_full += 1
                raise QueueFullError(
                    f"Scheduler queue full ({self.max_queue_depth} waiting, "
                    f"{self._active}/{limit} active)"
                )

            self._seq += 1
            waiter = _Waiter(neg_priority=-clamped_prio, seq=self._seq)
            heapq.heappush(self._heap, waiter)

            try:
                while True:
                    self._prune_cancelled_locked()
                    limit = self._effective_limit_locked()
                    if (
                        self._active < limit
                        and self._heap
                        and self._heap[0] is waiter
                    ):
                        heapq.heappop(self._heap)
                        self._active += 1
                        self._total_admitted += 1
                        self._max_observed_concurrency = max(
                            self._max_observed_concurrency, self._active
                        )
                        wait_ms = round((time.perf_counter() - enqueue_ts) * 1000.0, 3)
                        self._last_queue_wait_ms = wait_ms
                        self._total_queue_wait_ms += wait_ms
                        self._max_queue_wait_ms = max(self._max_queue_wait_ms, wait_ms)
                        return wait_ms, self._active

                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        waiter.cancelled = True
                        self._prune_cancelled_locked()
                        self._total_timed_out += 1
                        self._cond.notify_all()
                        raise QueueTimeoutError(
                            "Request timed out waiting in scheduler queue after "
                            f"{wait_timeout:.2f}s"
                        )
                    self._cond.wait(timeout=remaining)
            except BaseException:
                if not waiter.cancelled:
                    waiter.cancelled = True
                    self._prune_cancelled_locked()
                    self._cond.notify_all()
                raise

    def _release_slot(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._total_completed += 1
            self._prune_cancelled_locked()
            self._cond.notify_all()

    def execute_with_metrics(
        self,
        fn: Callable[[], T],
        *,
        priority: int = 0,
        timeout_sec: float | None = None,
    ) -> tuple[T, ScheduleMetrics]:
        """Run ``fn`` under scheduler concurrency control and return ``(result, metrics)``."""
        wait_ms, active_at_start = self._acquire_slot(
            priority=priority,
            timeout_sec=timeout_sec,
        )
        run_start = time.perf_counter()
        try:
            result = fn()
        finally:
            self._release_slot()
        run_ms = round((time.perf_counter() - run_start) * 1000.0, 3)
        return result, ScheduleMetrics(
            queue_wait_ms=wait_ms,
            run_time_ms=run_ms,
            priority=max(-10, min(10, priority)),
            active_at_start=active_at_start,
        )

    def execute(
        self,
        fn: Callable[[], T],
        *,
        priority: int = 0,
        timeout_sec: float | None = None,
    ) -> T:
        """Run ``fn`` under scheduler concurrency control and return its result."""
        result, _ = self.execute_with_metrics(
            fn,
            priority=priority,
            timeout_sec=timeout_sec,
        )
        return result

    async def execute_async(
        self,
        fn: Callable[[], T],
        *,
        priority: int = 0,
        timeout_sec: float | None = None,
    ) -> tuple[T, ScheduleMetrics]:
        """Async wrapper executing ``fn`` through the same bounded priority queue."""
        return await asyncio.to_thread(
            self.execute_with_metrics,
            fn,
            priority=priority,
            timeout_sec=timeout_sec,
        )

    def stats(self) -> SchedulerStats:
        """Return a thread-safe snapshot of scheduler counters and wait telemetry."""
        with self._cond:
            self._prune_cancelled_locked()
            queued = self._live_queued_locked()
            avg_wait = (
                round(self._total_queue_wait_ms / self._total_admitted, 3)
                if self._total_admitted > 0
                else 0.0
            )
            return SchedulerStats(
                hardware_profile=self.hardware_profile,
                default_backend=self.default_backend,
                max_concurrency=self._effective_limit_locked(),
                max_queue_depth=self.max_queue_depth,
                active_count=self._active,
                queued_count=queued,
                max_observed_concurrency=self._max_observed_concurrency,
                total_admitted=self._total_admitted,
                total_completed=self._total_completed,
                total_rejected_full=self._total_rejected_full,
                total_timed_out=self._total_timed_out,
                last_queue_wait_ms=self._last_queue_wait_ms,
                avg_queue_wait_ms=avg_wait,
                max_queue_wait_ms=self._max_queue_wait_ms,
            )


__all__ = [
    "AdaptiveComputeScheduler",
    "ComputeAllocation",
    "ComputeBackend",
    "HARDWARE_PROFILE_DEFAULTS",
    "QueueFullError",
    "QueueTimeoutError",
    "ScheduleMetrics",
    "SchedulerError",
    "SchedulerStats",
]
