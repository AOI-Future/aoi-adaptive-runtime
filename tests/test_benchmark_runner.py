"""Integration tests for the reproducible benchmark runner and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from aar.adapters.mock import MockAdapter
from aar.cli import main as cli_main
from aar.config import AARConfig
from benchmarks.runner import DEFAULT_SMOKE_TASKS_PATH, load_tasks, run_benchmark


def test_smoke_tasks_file_covers_context_tiers_and_categories() -> None:
    tasks = load_tasks(DEFAULT_SMOKE_TASKS_PATH)
    assert len(tasks) >= 5
    contexts = {t.target_context_tokens for t in tasks}
    assert {4096, 8192, 16384}.issubset(contexts)
    categories = {t.category for t in tasks}
    assert "json_schema" in categories
    assert "tool_call" in categories


def test_mock_benchmark_runner_emits_jsonl_and_markdown(tmp_path: Path) -> None:
    adapter = MockAdapter()
    result = run_benchmark(
        adapter=adapter,
        tasks_path=DEFAULT_SMOKE_TASKS_PATH,
        output_dir=tmp_path,
        config=AARConfig(artifacts_dir=tmp_path),
        run_id="test-smoke-run",
    )

    assert result.summary.total_tasks == 6
    assert result.summary.succeeded_tasks == 6
    assert result.summary.success_rate == 1.0
    assert result.summary.mean_quality_score == 1.0
    assert result.summary.prefix_cache_hit_rate > 0.0
    assert result.summary.any_budget_breach is False

    assert result.jsonl_path.is_file()
    assert result.markdown_path.is_file()

    jsonl_lines = result.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 6
    parsed_first = json.loads(jsonl_lines[0])
    assert parsed_first["run_id"] == "test-smoke-run"
    assert parsed_first["success"] is True

    md = result.markdown_path.read_text(encoding="utf-8")
    assert "# AAR Benchmark Summary" in md
    assert "Successful Tasks / Hour" in md
    assert "Joules / Successful Task" in md
    assert "smoke-ja-json-16k" in md


def test_cli_preflight_and_bench_mock(tmp_path: Path) -> None:
    assert cli_main(["preflight", "--json"]) == 0
    assert cli_main(["bench", "--adapter", "mock", "--output-dir", str(tmp_path)]) == 0
    assert any(tmp_path.glob("*.jsonl"))
    assert any(tmp_path.glob("*_summary.md"))
