"""Unit tests for macmon hardware power, ANE, memory, swap, and disk telemetry."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

from aar.telemetry.macmon import (
    MacmonCollector,
    MacmonEnergySampler,
    parse_macmon_line,
    read_darwin_phys_footprint_bytes,
    read_process_tree_rss_mib,
    summarize_macmon_samples,
)

# Real sample JSON lines captured from `macmon pipe -i 500` on Apple M1 16GB
SAMPLE_LINE_1 = json.dumps(
    {
        "all_power": 11.45,
        "ane_power": 2.10,
        "chip_power": 11.45,
        "cpu_power": 2.20,
        "gpu_power": 6.40,
        "ram_power": 0.75,
        "sys_power": 18.60,
        "cpu_usage_pct": 0.42,
        "gpu_active_ratio": 0.88,
        "gpu_mem_alloc": 4_294_967_296,
        "gpu_mem_in_use": 3_221_225_472,  # 3072 MiB
        "disk_read": 1_048_576,
        "disk_write": 2_097_152,  # 2 MiB/s
        "memory": {
            "pressure_level": 1,
            "pressure_percent": 60,
            "ram_total": 17_179_869_184,
            "ram_usage": 13_977_862_144,
            "swap_total": 8_589_934_592,
            "swap_usage": 7_340_032_000,  # 7000 MiB
        },
        "temp": {"cpu_temp_avg": 54.5, "gpu_temp_avg": None},
        "timestamp": "2026-11-25T23:20:45.000000+00:00",
    }
)

SAMPLE_LINE_2 = json.dumps(
    {
        "all_power": 13.80,
        "ane_power": 3.40,
        "chip_power": 13.80,
        "cpu_power": 2.40,
        "gpu_power": 7.10,
        "ram_power": 0.90,
        "sys_power": 21.40,
        "cpu_usage_pct": 0.50,
        "gpu_active_ratio": 0.94,
        "gpu_mem_alloc": 4_831_838_208,
        "gpu_mem_in_use": 3_758_096_384,  # 3584 MiB
        "disk_read": 524_288,
        "disk_write": 4_194_304,  # 4 MiB/s
        "memory": {
            "pressure_level": 1,
            "pressure_percent": 66,
            "ram_total": 17_179_869_184,
            "ram_usage": 14_400_000_000,
            "swap_total": 8_589_934_592,
            "swap_usage": 7_444_889_600,  # 7100 MiB
        },
        "temp": {"cpu_temp_avg": 58.0, "gpu_temp_avg": None},
        "timestamp": "2026-11-25T23:20:45.500000+00:00",
    }
)

SAMPLE_LINE_3 = json.dumps(
    {
        "all_power": 8.20,
        "ane_power": 0.50,
        "chip_power": 8.20,
        "cpu_power": 1.40,
        "gpu_power": 5.80,
        "ram_power": 0.50,
        "sys_power": 15.00,
        "cpu_usage_pct": 0.25,
        "gpu_active_ratio": 0.72,
        "gpu_mem_alloc": 4_831_838_208,
        "gpu_mem_in_use": 3_221_225_472,  # 3072 MiB
        "disk_read": 0,
        "disk_write": 2_097_152,  # 2 MiB/s
        "memory": {
            "pressure_level": 1,
            "pressure_percent": 62,
            "ram_total": 17_179_869_184,
            "ram_usage": 14_100_000_000,
            "swap_total": 8_589_934_592,
            "swap_usage": 7_392_460_800,  # 7050 MiB
        },
        "temp": {"cpu_temp_avg": 56.0, "gpu_temp_avg": None},
        "timestamp": "2026-11-25T23:20:46.000000+00:00",
    }
)


def test_parse_macmon_line_extracts_all_rails_and_memory() -> None:
    sample = parse_macmon_line(SAMPLE_LINE_1, server_rss_mib=3120.5)
    assert sample.cpu_power == 2.20
    assert sample.gpu_power == 6.40
    assert sample.ane_power == 2.10
    assert sample.ram_power == 0.75
    assert sample.chip_power == 11.45
    assert sample.sys_power == 18.60
    assert sample.gpu_mem_in_use_mib == 3072.0
    assert sample.swap_usage_mib == 7000.0
    assert sample.memory_pressure_percent == 60.0
    assert sample.server_rss_mib == 3120.5


def test_summarize_macmon_samples_integrates_energy_and_deltas() -> None:
    samples = [
        parse_macmon_line(SAMPLE_LINE_1, server_rss_mib=3100.0),
        parse_macmon_line(SAMPLE_LINE_2, server_rss_mib=3650.0),
        parse_macmon_line(SAMPLE_LINE_3, server_rss_mib=3400.0),
    ]
    summary = summarize_macmon_samples(samples, default_interval_sec=0.5)

    assert summary.available is True
    assert summary.sample_count == 3
    assert summary.duration_sec == 1.5

    # Power mean/peak checks
    assert summary.ane_power.mean_watts == 2.0
    assert summary.ane_power.peak_watts == 3.4
    assert summary.gpu_power.peak_watts == 7.1
    assert summary.chip_power.peak_watts == 13.8
    assert summary.sys_power.peak_watts == 21.4

    # Energy integration: 0.5s * (11.45 + 13.80 + 8.20) = 16.725 J
    assert summary.chip_energy_joules == 16.725
    # System energy: 0.5s * (18.60 + 21.40 + 15.00) = 27.500 J
    assert summary.sys_energy_joules == 27.5
    # ANE energy: 0.5s * (2.10 + 3.40 + 0.50) = 3.000 J
    assert summary.ane_energy_joules == 3.0

    # Joules / successful task (16.725 / 2 = 8.3625 -> 8.363)
    assert summary.joules_per_successful_task(2, rail="chip") == 8.363
    assert summary.joules_per_successful_task(2, rail="sys") == 13.75
    assert summary.joules_per_successful_task(0) is None

    # RSS, GPU memory, swap start/peak/end/delta, pressure, disk_write delta MB
    assert summary.peak_server_rss_mib == 3650.0
    assert summary.peak_gpu_mem_in_use_mib == 3584.0
    assert summary.swap_start_mib == 7000.0
    assert summary.swap_peak_mib == 7100.0
    assert summary.swap_end_mib == 7050.0
    assert summary.swap_delta_mib == 50.0
    assert summary.swap_peak_delta_mib == 100.0
    assert summary.peak_memory_pressure_pct == 66.0
    # disk_write: 0.5s * (2 + 4 + 2) MiB/s = 4.0 MiB
    assert summary.disk_write_delta_mb == 4.0


def test_macmon_graceful_fallback_when_binary_missing(tmp_path: Path) -> None:
    missing_bin = tmp_path / "nonexistent-macmon"
    collector = MacmonCollector(macmon_bin=missing_bin)
    assert collector.available is False
    assert collector.start() is False
    summary = collector.stop()
    assert summary.available is False
    assert summary.source == "unavailable"
    assert summary.joules_per_successful_task(5) is None

    sampler = MacmonEnergySampler(macmon_bin=missing_bin)
    sampler.start()
    sample = sampler.stop()
    assert sample.available is False
    assert sample.joules is None


def test_read_process_tree_rss_current_process() -> None:
    rss = read_process_tree_rss_mib(os.getpid())
    assert rss is not None and rss > 0.0
    assert read_process_tree_rss_mib(999_999_999) is None
    if platform.system() == "Darwin":
        phys = read_darwin_phys_footprint_bytes(os.getpid())
        assert phys is not None and phys > 0
