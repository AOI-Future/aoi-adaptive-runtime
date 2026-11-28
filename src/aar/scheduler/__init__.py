"""Adaptive Compute Scheduler — bounded priority queue and contention control."""

from aar.scheduler.scheduler import (
    HARDWARE_PROFILE_DEFAULTS,
    AdaptiveComputeScheduler,
    ComputeAllocation,
    ComputeBackend,
    QueueFullError,
    QueueTimeoutError,
    ScheduleMetrics,
    SchedulerError,
    SchedulerStats,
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
