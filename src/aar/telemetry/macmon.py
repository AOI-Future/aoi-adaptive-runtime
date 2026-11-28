"""Real Apple Silicon power, ANE, GPU memory, swap, and disk telemetry via ``macmon``.

Wraps ``macmon pipe -i <interval_ms>`` (no sudo required on Apple Silicon) with
graceful fallback when ``macmon`` is unavailable, plus optional server process
tree RSS tracking via ``psutil``.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import json
import platform
import shutil
import subprocess
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import IO, Any

import psutil
from pydantic import BaseModel, Field

from aar.telemetry.metrics import EnergySample

_MIB = 1024.0 * 1024.0
_RUSAGE_INFO_V4 = 4
_FALLBACK_MACMON_PATHS = (
    Path("/opt/homebrew/bin/macmon"),
    Path("/usr/local/bin/macmon"),
)

_LIBC = None
if platform.system() == "Darwin":
    _libc_name = ctypes.util.find_library("c")
    if _libc_name:
        with contextlib.suppress(OSError):
            _LIBC = ctypes.CDLL(_libc_name)


def read_darwin_phys_footprint_bytes(pid: int) -> int | None:
    """Read macOS ``ri_phys_footprint`` (includes Metal/IOKit GPU buffers) via ``proc_pid_rusage``.

    POSIX ``rss`` undercounts Apple Silicon Metal inference servers dramatically
    because Metal allocations live in ``IOAccelerator`` / physical footprint.
    """
    if _LIBC is None:
        return None
    buf = (ctypes.c_uint64 * 64)()
    try:
        ret = int(_LIBC.proc_pid_rusage(ctypes.c_int(pid), _RUSAGE_INFO_V4, ctypes.byref(buf)))
    except Exception:
        return None
    if ret != 0:
        return None
    # struct rusage_info_v4 layout (8-byte aligned):
    # [0..1] ri_uuid (16B), [2] user_time, [3] system_time, [4] pkg_idle_wkups,
    # [5] interrupt_wkups, [6] pageins, [7] wired_size, [8] resident_size,
    # [9] phys_footprint
    return int(buf[9])


def find_macmon_binary(explicit_path: str | Path | None = None) -> str | None:
    """Locate the ``macmon`` executable via explicit path, PATH, or Homebrew defaults."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return str(candidate)
        return None
    from_path = shutil.which("macmon")
    if from_path:
        return from_path
    for fallback in _FALLBACK_MACMON_PATHS:
        if fallback.is_file():
            return str(fallback)
    return None


def _process_memory_bytes(proc: psutil.Process) -> int:
    rss = proc.memory_info().rss
    phys = read_darwin_phys_footprint_bytes(proc.pid)
    if phys is not None and phys > rss:
        return phys
    return rss


def read_process_tree_rss_mib(pid: int) -> float | None:
    """Return combined memory footprint (MiB) for ``pid`` and its children.

    On macOS, takes ``max(rss, ri_phys_footprint)`` per process so Apple Silicon
    Metal/GPU buffers are accurately counted alongside CPU RSS.
    """
    try:
        root = psutil.Process(pid)
        total_bytes = _process_memory_bytes(root)
        for child in root.children(recursive=True):
            try:
                total_bytes += _process_memory_bytes(child)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return round(total_bytes / _MIB, 2)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return None


def _parse_iso_timestamp(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        normalized = raw.replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return None


class MacmonSample(BaseModel):
    """Normalized single sample emitted by ``macmon pipe``."""

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    cpu_power: float = 0.0
    gpu_power: float = 0.0
    ane_power: float = 0.0
    ram_power: float = 0.0
    chip_power: float = 0.0
    sys_power: float = 0.0
    all_power: float = 0.0
    gpu_mem_in_use_bytes: int = 0
    gpu_mem_alloc_bytes: int = 0
    disk_read_bytes_per_sec: float = 0.0
    disk_write_bytes_per_sec: float = 0.0
    ram_total_bytes: int = 0
    ram_usage_bytes: int = 0
    swap_total_bytes: int = 0
    swap_usage_bytes: int = 0
    memory_pressure_percent: float = 0.0
    memory_pressure_level: int = 0
    cpu_usage_pct: float = 0.0
    gpu_active_ratio: float = 0.0
    cpu_temp_avg: float | None = None
    server_rss_mib: float | None = None

    @property
    def gpu_mem_in_use_mib(self) -> float:
        return self.gpu_mem_in_use_bytes / _MIB

    @property
    def swap_usage_mib(self) -> float:
        return self.swap_usage_bytes / _MIB

    @property
    def ram_usage_mib(self) -> float:
        return self.ram_usage_bytes / _MIB


class PowerStats(BaseModel):
    """Mean and peak power in Watts for a single rail."""

    mean_watts: float = 0.0
    peak_watts: float = 0.0


class MacmonTelemetrySummary(BaseModel):
    """Aggregated hardware power, energy, memory, swap, and disk telemetry over a run."""

    available: bool = False
    source: str = "unavailable"
    note: str | None = None
    sample_count: int = 0
    duration_sec: float = 0.0

    cpu_power: PowerStats = Field(default_factory=PowerStats)
    gpu_power: PowerStats = Field(default_factory=PowerStats)
    ane_power: PowerStats = Field(default_factory=PowerStats)
    ram_power: PowerStats = Field(default_factory=PowerStats)
    chip_power: PowerStats = Field(default_factory=PowerStats)
    sys_power: PowerStats = Field(default_factory=PowerStats)

    chip_energy_joules: float = 0.0
    sys_energy_joules: float = 0.0
    ane_energy_joules: float = 0.0
    gpu_energy_joules: float = 0.0

    peak_server_rss_mib: float | None = None
    mean_server_rss_mib: float | None = None
    peak_gpu_mem_in_use_mib: float = 0.0

    swap_start_mib: float = 0.0
    swap_peak_mib: float = 0.0
    swap_end_mib: float = 0.0
    swap_delta_mib: float = 0.0
    swap_peak_delta_mib: float = 0.0

    mean_memory_pressure_pct: float = 0.0
    peak_memory_pressure_pct: float = 0.0
    disk_write_delta_mb: float = 0.0

    def joules_per_successful_task(
        self,
        succeeded_tasks: int,
        *,
        rail: str = "chip",
    ) -> float | None:
        """Compute Joules per successful task for ``chip`` or ``sys`` power rail."""
        if not self.available or succeeded_tasks <= 0:
            return None
        energy = self.sys_energy_joules if rail == "sys" else self.chip_energy_joules
        return round(energy / succeeded_tasks, 3)


def _float_or_zero(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _int_or_zero(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def parse_macmon_line(
    raw_line: str,
    *,
    server_rss_mib: float | None = None,
) -> MacmonSample:
    """Parse one JSON line from ``macmon pipe`` into a ``MacmonSample``."""
    data = json.loads(raw_line)
    if not isinstance(data, dict):
        raise ValueError("macmon JSON line must decode to an object")

    memory = data.get("memory") or {}
    temp = data.get("temp") or {}
    cpu_temp_raw = temp.get("cpu_temp_avg")
    cpu_temp = float(cpu_temp_raw) if cpu_temp_raw is not None else None

    chip_power = _float_or_zero(data.get("chip_power"))
    all_power = _float_or_zero(data.get("all_power"))
    if chip_power == 0.0 and all_power > 0.0:
        chip_power = all_power

    return MacmonSample(
        timestamp_utc=str(data.get("timestamp") or datetime.now(UTC).isoformat()),
        cpu_power=_float_or_zero(data.get("cpu_power")),
        gpu_power=_float_or_zero(data.get("gpu_power")),
        ane_power=_float_or_zero(data.get("ane_power")),
        ram_power=_float_or_zero(data.get("ram_power")),
        chip_power=chip_power,
        sys_power=_float_or_zero(data.get("sys_power")),
        all_power=all_power,
        gpu_mem_in_use_bytes=_int_or_zero(data.get("gpu_mem_in_use")),
        gpu_mem_alloc_bytes=_int_or_zero(data.get("gpu_mem_alloc")),
        disk_read_bytes_per_sec=_float_or_zero(data.get("disk_read")),
        disk_write_bytes_per_sec=_float_or_zero(data.get("disk_write")),
        ram_total_bytes=_int_or_zero(memory.get("ram_total")),
        ram_usage_bytes=_int_or_zero(memory.get("ram_usage")),
        swap_total_bytes=_int_or_zero(memory.get("swap_total")),
        swap_usage_bytes=_int_or_zero(memory.get("swap_usage")),
        memory_pressure_percent=_float_or_zero(memory.get("pressure_percent")),
        memory_pressure_level=_int_or_zero(memory.get("pressure_level")),
        cpu_usage_pct=_float_or_zero(data.get("cpu_usage_pct")),
        gpu_active_ratio=_float_or_zero(data.get("gpu_active_ratio")),
        cpu_temp_avg=cpu_temp,
        server_rss_mib=server_rss_mib,
    )


def _power_stats(values: Sequence[float]) -> PowerStats:
    if not values:
        return PowerStats()
    return PowerStats(
        mean_watts=round(mean(values), 4),
        peak_watts=round(max(values), 4),
    )


def summarize_macmon_samples(
    samples: Sequence[MacmonSample],
    *,
    default_interval_sec: float = 0.5,
    available: bool = True,
    source: str = "macmon",
    note: str | None = None,
) -> MacmonTelemetrySummary:
    """Aggregate power, integrated energy (J), memory, swap, and disk write delta."""
    if not samples:
        return MacmonTelemetrySummary(
            available=False,
            source=source if not available else "macmon",
            note=note or "No macmon samples collected",
        )

    timestamps = [_parse_iso_timestamp(s.timestamp_utc) for s in samples]
    dts: list[float] = []
    for idx in range(len(samples)):
        if idx == 0:
            if len(samples) > 1 and timestamps[0] is not None and timestamps[1] is not None:
                dt = timestamps[1] - timestamps[0]
                dts.append(dt if 0.0 < dt <= 30.0 else default_interval_sec)
            else:
                dts.append(default_interval_sec)
        else:
            prev_ts = timestamps[idx - 1]
            cur_ts = timestamps[idx]
            if prev_ts is not None and cur_ts is not None:
                dt = cur_ts - prev_ts
                dts.append(dt if 0.0 < dt <= 30.0 else default_interval_sec)
            else:
                dts.append(default_interval_sec)

    duration_sec = sum(dts)
    chip_joules = sum(s.chip_power * dt for s, dt in zip(samples, dts, strict=True))
    sys_joules = sum(s.sys_power * dt for s, dt in zip(samples, dts, strict=True))
    ane_joules = sum(s.ane_power * dt for s, dt in zip(samples, dts, strict=True))
    gpu_joules = sum(s.gpu_power * dt for s, dt in zip(samples, dts, strict=True))
    disk_write_bytes = sum(
        s.disk_write_bytes_per_sec * dt for s, dt in zip(samples, dts, strict=True)
    )

    rss_values = [s.server_rss_mib for s in samples if s.server_rss_mib is not None]
    swap_values = [s.swap_usage_mib for s in samples]
    swap_start = swap_values[0]
    swap_peak = max(swap_values)
    swap_end = swap_values[-1]
    pressure_values = [s.memory_pressure_percent for s in samples]

    return MacmonTelemetrySummary(
        available=available,
        source=source,
        note=note,
        sample_count=len(samples),
        duration_sec=round(duration_sec, 3),
        cpu_power=_power_stats([s.cpu_power for s in samples]),
        gpu_power=_power_stats([s.gpu_power for s in samples]),
        ane_power=_power_stats([s.ane_power for s in samples]),
        ram_power=_power_stats([s.ram_power for s in samples]),
        chip_power=_power_stats([s.chip_power for s in samples]),
        sys_power=_power_stats([s.sys_power for s in samples]),
        chip_energy_joules=round(chip_joules, 3),
        sys_energy_joules=round(sys_joules, 3),
        ane_energy_joules=round(ane_joules, 3),
        gpu_energy_joules=round(gpu_joules, 3),
        peak_server_rss_mib=round(max(rss_values), 2) if rss_values else None,
        mean_server_rss_mib=round(mean(rss_values), 2) if rss_values else None,
        peak_gpu_mem_in_use_mib=round(max(s.gpu_mem_in_use_mib for s in samples), 2),
        swap_start_mib=round(swap_start, 2),
        swap_peak_mib=round(swap_peak, 2),
        swap_end_mib=round(swap_end, 2),
        swap_delta_mib=round(swap_end - swap_start, 2),
        swap_peak_delta_mib=round(swap_peak - swap_start, 2),
        mean_memory_pressure_pct=round(mean(pressure_values), 2),
        peak_memory_pressure_pct=round(max(pressure_values), 2),
        disk_write_delta_mb=round(disk_write_bytes / _MIB, 3),
    )


class MacmonCollector:
    """Continuous background ``macmon pipe`` collector with optional server RSS polling."""

    def __init__(
        self,
        *,
        interval_ms: int = 500,
        server_pid: int | None = None,
        raw_log_path: Path | None = None,
        macmon_bin: str | Path | None = None,
    ) -> None:
        if interval_ms < 100 or interval_ms > 10000:
            raise ValueError("interval_ms must be between 100 and 10000")
        self.interval_ms = interval_ms
        self._server_pid = server_pid
        self.raw_log_path = raw_log_path
        self._macmon_bin = find_macmon_binary(macmon_bin)

        self._lock = threading.Lock()
        self._samples: list[MacmonSample] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._log_file: IO[str] | None = None
        self._stop_event = threading.Event()
        self._started = False
        self._note: str | None = None

    @property
    def available(self) -> bool:
        return self._macmon_bin is not None

    def set_server_pid(self, pid: int | None) -> None:
        with self._lock:
            self._server_pid = pid

    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    def get_samples(self, start_index: int = 0, end_index: int | None = None) -> list[MacmonSample]:
        with self._lock:
            return list(self._samples[start_index:end_index])

    def start(self) -> bool:
        """Start ``macmon pipe`` collection in a background thread. Returns True if active."""
        if self._started:
            return self.available
        self._stop_event.clear()
        with self._lock:
            self._samples = []

        if self._macmon_bin is None:
            self._note = "macmon binary not found; falling back to unavailable telemetry"
            self._started = True
            return False

        if self.raw_log_path is not None:
            self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.raw_log_path.open("a", encoding="utf-8")

        try:
            self._proc = subprocess.Popen(
                [self._macmon_bin, "pipe", "-i", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._note = f"Failed to launch macmon: {exc}"
            self._close_log_file()
            self._started = True
            return False

        self._thread = threading.Thread(
            target=self._reader_loop,
            name="aar-macmon-collector",
            daemon=True,
        )
        self._thread.start()
        self._started = True
        return True

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            if self._stop_event.is_set():
                break
            line = raw_line.strip()
            if not line:
                continue
            with self._lock:
                pid = self._server_pid
            rss_mib = read_process_tree_rss_mib(pid) if pid is not None else None
            try:
                sample = parse_macmon_line(line, server_rss_mib=rss_mib)
            except (json.JSONDecodeError, ValueError):
                continue
            with self._lock:
                self._samples.append(sample)
                if self._log_file is not None:
                    self._log_file.write(sample.model_dump_json() + "\n")
                    self._log_file.flush()

    def stop(self) -> MacmonTelemetrySummary:
        """Terminate ``macmon`` cleanly and return the aggregated telemetry summary."""
        self._stop_event.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            except OSError:
                pass
            self._proc = None

        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

        self._close_log_file()
        self._started = False
        return self.summarize()

    def _close_log_file(self) -> None:
        if self._log_file is not None:
            with contextlib.suppress(OSError):
                self._log_file.close()
            self._log_file = None

    def summarize(
        self,
        *,
        start_index: int = 0,
        end_index: int | None = None,
    ) -> MacmonTelemetrySummary:
        """Summarize all or a slice of collected samples."""
        samples = self.get_samples(start_index=start_index, end_index=end_index)
        if not self.available:
            return MacmonTelemetrySummary(
                available=False,
                source="unavailable",
                note=self._note or "macmon binary not found",
            )
        return summarize_macmon_samples(
            samples,
            default_interval_sec=self.interval_ms / 1000.0,
            available=bool(samples),
            source="macmon",
            note=self._note,
        )

    def __enter__(self) -> MacmonCollector:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


class MacmonEnergySampler:
    """``EnergySampler`` implementation backed by ``macmon`` (standalone or shared collector)."""

    def __init__(
        self,
        *,
        collector: MacmonCollector | None = None,
        interval_ms: int = 500,
        server_pid: int | None = None,
        macmon_bin: str | Path | None = None,
    ) -> None:
        self._shared_collector = collector
        self._owned_collector: MacmonCollector | None = None
        self._interval_ms = interval_ms
        self._server_pid = server_pid
        self._macmon_bin = macmon_bin
        self._window_start_idx = 0
        self._start_wall = 0.0
        self.last_summary: MacmonTelemetrySummary | None = None

    def start(self) -> None:
        self._start_wall = time.perf_counter()
        if self._shared_collector is not None:
            self._window_start_idx = self._shared_collector.sample_count()
            return
        self._owned_collector = MacmonCollector(
            interval_ms=self._interval_ms,
            server_pid=self._server_pid,
            macmon_bin=self._macmon_bin,
        )
        self._owned_collector.start()

    def stop(self) -> EnergySample:
        elapsed_sec = max(time.perf_counter() - self._start_wall, 0.0)
        if self._shared_collector is not None:
            # Allow one brief sample flush if the window was shorter than one interval.
            if (
                self._shared_collector.available
                and self._shared_collector.sample_count() <= self._window_start_idx
            ):
                time.sleep(min(self._shared_collector.interval_ms / 1000.0, 0.55))
            summary = self._shared_collector.summarize(start_index=self._window_start_idx)
        elif self._owned_collector is not None:
            summary = self._owned_collector.stop()
            self._owned_collector = None
        else:
            summary = MacmonTelemetrySummary(
                available=False,
                source="unavailable",
                note="MacmonEnergySampler.stop() called before start()",
            )

        self.last_summary = summary
        if not summary.available:
            return EnergySample(
                joules=None,
                avg_power_watts=None,
                source=summary.source,
                available=False,
                note=summary.note,
            )

        # Scale integrated energy to actual task wall time if sample window slightly differs
        chip_joules = (
            round(summary.chip_power.mean_watts * elapsed_sec, 3)
            if elapsed_sec > 0.0 and summary.sample_count <= 2
            else summary.chip_energy_joules
        )
        sys_joules = (
            round(summary.sys_power.mean_watts * elapsed_sec, 3)
            if elapsed_sec > 0.0 and summary.sample_count <= 2
            else summary.sys_energy_joules
        )

        return EnergySample(
            joules=chip_joules,
            avg_power_watts=summary.chip_power.mean_watts,
            sys_joules=sys_joules,
            sys_avg_power_watts=summary.sys_power.mean_watts,
            ane_avg_power_watts=summary.ane_power.mean_watts,
            gpu_avg_power_watts=summary.gpu_power.mean_watts,
            source="macmon",
            available=True,
            note=summary.note,
        )
