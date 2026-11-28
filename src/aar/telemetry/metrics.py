"""Host telemetry collection and structured benchmark metrics for AAR.

Reads real macOS memory/swap telemetry (``sysctl vm.swapusage``, ``vm_stat``),
process RSS via ``psutil``, disk capacity checks, and exposes a pluggable energy
measurement hook for ``macmon`` / ``powermetrics``.
"""

from __future__ import annotations

import platform
import re
import subprocess
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Protocol

import psutil
from pydantic import BaseModel, Field

_SWAP_PAIR_RE = re.compile(r"(total|used|free)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", re.I)
_VM_STAT_PAGE_SIZE_RE = re.compile(r"page size of\s+(\d+)\s+bytes", re.I)
_VM_STAT_LINE_RE = re.compile(r'^"?([^":]+)"?:\s*([0-9]+)\.?$')


def _to_mib(value: float, unit: str) -> float:
    unit_upper = unit.upper()
    multipliers = {
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
        "": 1.0 / (1024.0 * 1024.0),
    }
    return value * multipliers.get(unit_upper, 1.0)


class SwapUsage(BaseModel):
    """Parsed snapshot from macOS ``sysctl vm.swapusage``."""

    total_mib: float
    used_mib: float
    free_mib: float
    encrypted: bool = False


class VmStatSnapshot(BaseModel):
    """Parsed snapshot from macOS ``vm_stat``."""

    page_size_bytes: int = 16384
    pages_free: int = 0
    pages_active: int = 0
    pages_inactive: int = 0
    pages_speculative: int = 0
    pages_wired: int = 0
    pages_compressed: int = 0
    pages_occupied_by_compressor: int = 0
    pageins: int = 0
    pageouts: int = 0
    swapins: int = 0
    swapouts: int = 0

    @property
    def wired_mib(self) -> float:
        return (self.pages_wired * self.page_size_bytes) / (1024.0 * 1024.0)

    @property
    def compressor_mib(self) -> float:
        return (self.pages_occupied_by_compressor * self.page_size_bytes) / (1024.0 * 1024.0)

    @property
    def free_mib(self) -> float:
        return (self.pages_free * self.page_size_bytes) / (1024.0 * 1024.0)


class DiskSnapshot(BaseModel):
    """Disk free/used snapshot for a mount point or directory."""

    path: str
    exists: bool
    total_gib: float | None = None
    used_gib: float | None = None
    free_gib: float | None = None


class EnergySample(BaseModel):
    """Optional energy sample from ``macmon`` / ``powermetrics``."""

    joules: float | None = None
    avg_power_watts: float | None = None
    sys_joules: float | None = None
    sys_avg_power_watts: float | None = None
    ane_avg_power_watts: float | None = None
    gpu_avg_power_watts: float | None = None
    source: str = "none"
    available: bool = False
    note: str | None = None


class EnergySampler(Protocol):
    """Hook interface for integrating ``macmon`` or ``powermetrics`` energy collection."""

    def start(self) -> None: ...

    def stop(self) -> EnergySample: ...


class NullEnergySampler:
    """Default non-privileged placeholder when macmon/powermetrics sampling is disabled."""

    def __init__(
        self,
        note: str = "Energy hook inactive (install macmon or configure sampler)",
    ) -> None:
        self._note = note

    def start(self) -> None:
        return None

    def stop(self) -> EnergySample:
        return EnergySample(
            joules=None,
            avg_power_watts=None,
            source="placeholder",
            available=False,
            note=self._note,
        )


class SystemSnapshot(BaseModel):
    """Point-in-time host resource telemetry snapshot."""

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    os_name: str
    os_release: str
    machine: str
    cpu_brand: str
    total_ram_gib: float
    process_rss_mib: float
    swap: SwapUsage | None = None
    vm_stat: VmStatSnapshot | None = None
    disks: list[DiskSnapshot] = Field(default_factory=list)


class TaskBenchmarkRecord(BaseModel):
    """Structured JSONL record for a single benchmark task execution."""

    run_id: str
    task_id: str
    category: str
    adapter: str
    model: str
    target_context_tokens: int
    success: bool
    attempts: int
    quality_score: float = Field(ge=0.0, le=1.0)
    ttft_ms: float = Field(ge=0.0)
    prefill_tok_s: float = Field(ge=0.0)
    decode_tok_s: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    wall_time_ms: float = Field(ge=0.0)
    process_rss_mib: float = Field(ge=0.0)
    swap_used_mib: float | None = None
    swap_delta_mib: float = 0.0
    sustained_swap_growth: bool = False
    budget_breached: bool = False
    prefix_cache_hit: bool = False
    energy_joules: float | None = None
    sys_energy_joules: float | None = None
    ane_avg_watts: float | None = None
    chip_avg_watts: float | None = None
    server_rss_mib: float | None = None
    concurrency: int = 1
    trial: int = 1
    error: str | None = None
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class RunSummary(BaseModel):
    """Aggregated benchmark run KPIs aligned with AAR Charter metrics."""

    run_id: str
    adapter: str
    model: str
    total_tasks: int
    succeeded_tasks: int
    success_rate: float
    total_wall_time_sec: float
    successful_tasks_per_hour: float
    joules_per_successful_task: float | None = None
    median_ttft_ms: float
    mean_prefill_tok_s: float
    mean_decode_tok_s: float
    peak_rss_mib: float
    max_swap_delta_mib: float
    any_sustained_swap_growth: bool
    any_budget_breach: bool
    mean_quality_score: float
    prefix_cache_hit_rate: float


def parse_swapusage(raw: str) -> SwapUsage:
    """Parse output of ``sysctl vm.swapusage`` or ``sysctl -n vm.swapusage``."""
    values: dict[str, float] = {}
    for label, amount_str, unit in _SWAP_PAIR_RE.findall(raw):
        values[label.lower()] = round(_to_mib(float(amount_str), unit), 2)
    if not {"total", "used", "free"}.issubset(values):
        raise ValueError(f"Could not parse vm.swapusage output: {raw!r}")
    return SwapUsage(
        total_mib=values["total"],
        used_mib=values["used"],
        free_mib=values["free"],
        encrypted="(encrypted)" in raw.lower(),
    )


def read_swapusage() -> SwapUsage | None:
    """Read macOS swap usage via ``sysctl vm.swapusage`` (falls back to psutil on non-Darwin)."""
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "vm.swapusage"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            return parse_swapusage(proc.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        swap = psutil.swap_memory()
        return SwapUsage(
            total_mib=round(swap.total / (1024.0 * 1024.0), 2),
            used_mib=round(swap.used / (1024.0 * 1024.0), 2),
            free_mib=round(swap.free / (1024.0 * 1024.0), 2),
            encrypted=False,
        )
    except Exception:
        return None


def parse_vm_stat(raw: str) -> VmStatSnapshot:
    """Parse output of macOS ``vm_stat``."""
    page_size = 16384
    page_size_match = _VM_STAT_PAGE_SIZE_RE.search(raw)
    if page_size_match:
        page_size = int(page_size_match.group(1))

    counts: dict[str, int] = {}
    for line in raw.splitlines():
        match = _VM_STAT_LINE_RE.match(line.strip())
        if match:
            counts[match.group(1).strip().lower()] = int(match.group(2))

    return VmStatSnapshot(
        page_size_bytes=page_size,
        pages_free=counts.get("pages free", 0),
        pages_active=counts.get("pages active", 0),
        pages_inactive=counts.get("pages inactive", 0),
        pages_speculative=counts.get("pages speculative", 0),
        pages_wired=counts.get("pages wired down", 0),
        pages_compressed=counts.get("pages stored in compressor", 0),
        pages_occupied_by_compressor=counts.get("pages occupied by compressor", 0),
        pageins=counts.get("pageins", 0),
        pageouts=counts.get("pageouts", 0),
        swapins=counts.get("swapins", 0),
        swapouts=counts.get("swapouts", 0),
    )


def read_vm_stat() -> VmStatSnapshot | None:
    """Read macOS ``vm_stat`` output (returns None on non-Darwin platforms)."""
    if platform.system() != "Darwin":
        return None
    try:
        proc = subprocess.run(
            ["vm_stat"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return parse_vm_stat(proc.stdout)
    except (OSError, subprocess.SubprocessError):
        return None


def read_cpu_brand() -> str:
    """Read CPU brand string on macOS or fallback to platform processor."""
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            brand = proc.stdout.strip()
            if brand:
                return brand
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def read_process_rss_mib(pid: int | None = None) -> float:
    """Return resident set size (RSS) in MiB for the given or current process."""
    proc = psutil.Process(pid)
    return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)


def read_disk_snapshot(path: str | Path) -> DiskSnapshot:
    """Return disk capacity and free space in GiB for ``path`` (walking up if subdir missing)."""
    target = Path(path)
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    if not target.exists():
        # Report parent mount capacity if volume exists; flag missing /Volumes mounts
        if str(target).startswith("/Volumes/") and probe == Path("/Volumes"):
            return DiskSnapshot(path=str(target), exists=False)
        usage = psutil.disk_usage(str(probe))
        gib = 1024.0**3
        return DiskSnapshot(
            path=str(target),
            exists=False,
            total_gib=round(usage.total / gib, 2),
            used_gib=round(usage.used / gib, 2),
            free_gib=round(usage.free / gib, 2),
        )
    usage = psutil.disk_usage(str(target))
    gib = 1024.0**3
    return DiskSnapshot(
        path=str(target),
        exists=True,
        total_gib=round(usage.total / gib, 2),
        used_gib=round(usage.used / gib, 2),
        free_gib=round(usage.free / gib, 2),
    )


def collect_system_snapshot(
    disk_paths: Iterable[Path | str] = (Path("/"), Path("/Volumes/SSD480")),
) -> SystemSnapshot:
    """Collect a full point-in-time host telemetry snapshot."""
    vmem = psutil.virtual_memory()
    return SystemSnapshot(
        os_name=platform.system(),
        os_release=platform.release(),
        machine=platform.machine(),
        cpu_brand=read_cpu_brand(),
        total_ram_gib=round(vmem.total / (1024.0**3), 2),
        process_rss_mib=read_process_rss_mib(),
        swap=read_swapusage(),
        vm_stat=read_vm_stat(),
        disks=[read_disk_snapshot(p) for p in disk_paths],
    )


def write_jsonl_record(path: Path, record: TaskBenchmarkRecord) -> None:
    """Append a single ``TaskBenchmarkRecord`` as a JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def summarize_records(
    records: Sequence[TaskBenchmarkRecord],
    *,
    run_id: str,
    adapter: str,
    model: str,
) -> RunSummary:
    """Compute AAR Charter KPIs across a sequence of task benchmark records."""
    if not records:
        return RunSummary(
            run_id=run_id,
            adapter=adapter,
            model=model,
            total_tasks=0,
            succeeded_tasks=0,
            success_rate=0.0,
            total_wall_time_sec=0.0,
            successful_tasks_per_hour=0.0,
            joules_per_successful_task=None,
            median_ttft_ms=0.0,
            mean_prefill_tok_s=0.0,
            mean_decode_tok_s=0.0,
            peak_rss_mib=0.0,
            max_swap_delta_mib=0.0,
            any_sustained_swap_growth=False,
            any_budget_breach=False,
            mean_quality_score=0.0,
            prefix_cache_hit_rate=0.0,
        )

    total = len(records)
    succeeded = sum(1 for r in records if r.success)
    total_wall_sec = sum(r.wall_time_ms for r in records) / 1000.0
    tasks_per_hour = (succeeded / total_wall_sec * 3600.0) if total_wall_sec > 0 else 0.0

    energy_values = [r.energy_joules for r in records if r.energy_joules is not None]
    joules_per_success: float | None = None
    if energy_values and succeeded > 0:
        joules_per_success = round(sum(energy_values) / succeeded, 3)

    return RunSummary(
        run_id=run_id,
        adapter=adapter,
        model=model,
        total_tasks=total,
        succeeded_tasks=succeeded,
        success_rate=round(succeeded / total, 4),
        total_wall_time_sec=round(total_wall_sec, 4),
        successful_tasks_per_hour=round(tasks_per_hour, 2),
        joules_per_successful_task=joules_per_success,
        median_ttft_ms=round(median(r.ttft_ms for r in records), 2),
        mean_prefill_tok_s=round(mean(r.prefill_tok_s for r in records), 2),
        mean_decode_tok_s=round(mean(r.decode_tok_s for r in records), 2),
        peak_rss_mib=round(max(r.process_rss_mib for r in records), 2),
        max_swap_delta_mib=round(max(r.swap_delta_mib for r in records), 2),
        any_sustained_swap_growth=any(r.sustained_swap_growth for r in records),
        any_budget_breach=any(r.budget_breached for r in records),
        mean_quality_score=round(mean(r.quality_score for r in records), 4),
        prefix_cache_hit_rate=round(
            sum(1 for r in records if r.prefix_cache_hit) / total, 4
        ),
    )
