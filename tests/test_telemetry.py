"""Tests for macOS telemetry parsing, host collection, and benchmark KPI summaries."""

from __future__ import annotations

import json
import platform
from pathlib import Path

from aar.telemetry.metrics import (
    TaskBenchmarkRecord,
    collect_system_snapshot,
    parse_swapusage,
    parse_vm_stat,
    summarize_records,
    write_jsonl_record,
)


def test_parse_swapusage_megabytes_and_gigabytes() -> None:
    sample = "total = 8192.00M  used = 7442.75M  free = 749.25M  (encrypted)"
    parsed = parse_swapusage(sample)
    assert parsed.total_mib == 8192.0
    assert parsed.used_mib == 7442.75
    assert parsed.free_mib == 749.25
    assert parsed.encrypted is True

    gb_sample = "total = 2.00G  used = 512.00M  free = 1.50G"
    gb_parsed = parse_swapusage(gb_sample)
    assert gb_parsed.total_mib == 2048.0
    assert gb_parsed.used_mib == 512.0
    assert gb_parsed.free_mib == 1536.0
    assert gb_parsed.encrypted is False


def test_parse_vm_stat_apple_silicon_16k_pages() -> None:
    raw = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4096.
Pages active:                                 200000.
Pages inactive:                               180000.
Pages speculative:                              1000.
Pages wired down:                             131072.
Pages stored in compressor:                   500000.
Pages occupied by compressor:                 262144.
Pageins:                                      100000.
Pageouts:                                       1200.
Swapins:                                        5000.
Swapouts:                                       8000.
"""
    snap = parse_vm_stat(raw)
    assert snap.page_size_bytes == 16384
    assert snap.pages_free == 4096
    assert snap.pages_wired == 131072
    assert snap.wired_mib == 2048.0
    assert snap.compressor_mib == 4096.0
    assert snap.swapouts == 8000


def test_live_collect_system_snapshot() -> None:
    snap = collect_system_snapshot(disk_paths=(Path("/"),))
    assert snap.total_ram_gib > 0
    assert snap.process_rss_mib > 0
    assert len(snap.disks) == 1
    assert snap.disks[0].exists is True
    assert snap.disks[0].free_gib is not None and snap.disks[0].free_gib >= 0
    if platform.system() == "Darwin":
        assert snap.swap is not None
        assert snap.vm_stat is not None
        assert snap.vm_stat.page_size_bytes > 0


def test_write_jsonl_and_summarize_records(tmp_path: Path) -> None:
    out_file = tmp_path / "bench.jsonl"
    records = [
        TaskBenchmarkRecord(
            run_id="r1",
            task_id="t1",
            category="json_schema",
            adapter="mock",
            model="mock-local-small",
            target_context_tokens=4096,
            success=True,
            attempts=1,
            quality_score=1.0,
            ttft_ms=100.0,
            prefill_tok_s=400.0,
            decode_tok_s=50.0,
            prompt_tokens=500,
            completion_tokens=60,
            wall_time_ms=1000.0,
            process_rss_mib=120.0,
            swap_used_mib=1000.0,
            swap_delta_mib=0.0,
            prefix_cache_hit=False,
            energy_joules=12.0,
        ),
        TaskBenchmarkRecord(
            run_id="r1",
            task_id="t2",
            category="japanese_qa",
            adapter="mock",
            model="mock-local-small",
            target_context_tokens=8192,
            success=True,
            attempts=1,
            quality_score=0.9,
            ttft_ms=200.0,
            prefill_tok_s=380.0,
            decode_tok_s=46.0,
            prompt_tokens=1000,
            completion_tokens=80,
            wall_time_ms=2000.0,
            process_rss_mib=135.0,
            swap_used_mib=1005.0,
            swap_delta_mib=5.0,
            prefix_cache_hit=True,
            energy_joules=18.0,
        ),
    ]
    for rec in records:
        write_jsonl_record(out_file, rec)

    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["task_id"] == "t1"

    summary = summarize_records(records, run_id="r1", adapter="mock", model="mock-local-small")
    assert summary.total_tasks == 2
    assert summary.succeeded_tasks == 2
    assert summary.success_rate == 1.0
    assert summary.successful_tasks_per_hour == 2400.0  # 2 tasks / 3.0s * 3600
    assert summary.joules_per_successful_task == 15.0  # (12 + 18) / 2
    assert summary.median_ttft_ms == 150.0
    assert summary.peak_rss_mib == 135.0
    assert summary.max_swap_delta_mib == 5.0
    assert summary.prefix_cache_hit_rate == 0.5
