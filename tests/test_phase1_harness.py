"""Tests for Phase 1 office benchmark suite, verifier, and streaming OpenAI adapter."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from aar.adapters.base import CompletionRequest, CompletionResponse, Message, ToolCall
from aar.adapters.openai_compat import OpenAICompatAdapter
from benchmarks.phase1_compare import _inject_cold_salt, aggregate_summaries
from benchmarks.phase1_matrix import default_conditions
from benchmarks.runner import DEFAULT_PHASE1_TASKS_PATH, load_tasks, verify_task_output


def test_phase1_office_tasks_load_and_cover_all_workloads() -> None:
    tasks = load_tasks(DEFAULT_PHASE1_TASKS_PATH)
    assert len(tasks) == 5
    categories = {t.category for t in tasks}
    assert {
        "json_schema_ja",
        "tool_call",
        "coding_automation",
        "long_context_4k",
        "long_context_8k",
    } == categories

    task_4k = next(t for t in tasks if t.category == "long_context_4k")
    task_8k = next(t for t in tasks if t.category == "long_context_8k")
    assert len(task_4k.prompt) > 6000
    assert len(task_8k.prompt) > 12000
    for kw in task_4k.required_keywords:
        assert kw in task_4k.prompt
    for kw in task_8k.required_keywords:
        assert kw in task_8k.prompt


def test_phase1_verifiers_for_json_tool_and_python_code() -> None:
    tasks = {t.task_id: t for t in load_tasks(DEFAULT_PHASE1_TASKS_PATH)}

    # 1. JSON schema verifier (including nested action_items + think tag stripping)
    json_payload = {
        "meeting_title": "AOI オンデバイス業務エージェント Q4 リリース定例",
        "meeting_date": "2026-11-24",
        "decisions": ["RSS 6 GiB以下", "Qwen3.5-4B採用", "外部SSD分離"],
        "action_items": [
            {
                "owner": "鈴木",
                "task": "macmon統合",
                "due_date": "2026-11-28",
                "priority": "high",
            },
            {
                "owner": "高橋",
                "task": "ANEレポート作成",
                "due_date": "2026-11-30",
                "priority": "high",
            },
            {
                "owner": "田中",
                "task": "CI組み込み",
                "due_date": "2026-12-03",
                "priority": "medium",
            },
        ],
        "risks": ["スワップ圧迫", "tool_calls実装差"],
    }
    res_json = verify_task_output(
        tasks["p1-ja-json-meeting"],
        CompletionResponse(
            text=f"<think>internal</think>\n{json.dumps(json_payload, ensure_ascii=False)}",
            model="test",
            prompt_tokens=100,
            completion_tokens=100,
            ttft_ms=10.0,
            prefill_tok_s=100.0,
            decode_tok_s=50.0,
            wall_time_ms=100.0,
        ),
    )
    assert res_json.passed is True
    assert res_json.score == 1.0

    # 2. Multi-tool verifier (checks specific tool in 4-tool list + arg values)
    res_tool = verify_task_output(
        tasks["p1-tool-ops-triage"],
        CompletionResponse(
            text="",
            model="test",
            prompt_tokens=100,
            completion_tokens=40,
            ttft_ms=10.0,
            prefill_tok_s=100.0,
            decode_tok_s=50.0,
            wall_time_ms=100.0,
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="create_incident_ticket",
                    arguments={
                        "service": "billing-webhook-gateway",
                        "severity": "SEV2",
                        "summary": "502 error rate jumped to 18.4%",
                        "assignee_team": "payments-sre",
                        "notify_oncall": True,
                    },
                )
            ],
        ),
    )
    assert res_tool.passed is True
    assert res_tool.score == 1.0

    # 3. Coding automation verifier (executes deterministic tests)
    fixed_code = """```python
def summarize_invoices(rows: list[dict]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for row in rows:
        if row.get("status") == "cancelled":
            continue
        dept = row.get("department") or "unassigned"
        amount = float(row["amount"])
        tax_rate = float(row.get("tax_rate", 0.1))
        with_tax = round(amount * (1.0 + tax_rate), 2)
        totals[dept] = round(totals.get(dept, 0.0) + with_tax, 2)
    return totals
```"""
    res_code = verify_task_output(
        tasks["p1-en-ja-code-edit"],
        CompletionResponse(
            text=fixed_code,
            model="test",
            prompt_tokens=100,
            completion_tokens=80,
            ttft_ms=10.0,
            prefill_tok_s=100.0,
            decode_tok_s=50.0,
            wall_time_ms=100.0,
        ),
    )
    assert res_code.passed is True
    assert res_code.score == 1.0


def test_openai_compat_streaming_parses_ttft_usage_and_tools() -> None:
    chunk1 = {"model": "qwen3.5-4b", "choices": [{"delta": {"content": "Hello "}}]}
    chunk2 = {
        "model": "qwen3.5-4b",
        "choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}],
    }
    chunk3 = {
        "model": "qwen3.5-4b",
        "choices": [],
        "usage": {"prompt_tokens": 400, "completion_tokens": 20},
        "timings": {
            "prompt_ms": 1000.0,
            "prompt_per_second": 400.0,
            "predicted_per_second": 45.5,
        },
    }
    sse_lines = [
        f"data: {json.dumps(chunk1)}\n\n",
        f"data: {json.dumps(chunk2)}\n\n",
        f"data: {json.dumps(chunk3)}\n\n",
        "data: [DONE]\n\n",
    ]
    body = "".join(sse_lines).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:18080/v1",
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    try:
        resp = adapter.generate(
            CompletionRequest(
                messages=[Message(role="user", content="hi")],
                model="qwen3.5-4b",
            )
        )
    finally:
        adapter.close()

    assert resp.text == "Hello world"
    assert resp.prompt_tokens == 400
    assert resp.completion_tokens == 20
    assert resp.ttft_ms == 1000.0
    assert resp.prefill_tok_s == 400.0
    assert resp.decode_tok_s == 45.5
    assert "client_ttft_ms" in resp.raw_metadata


def test_phase1_cold_salt_and_matrix_isolation_invariants(tmp_path: Path) -> None:
    tasks = {t.task_id: t for t in load_tasks(DEFAULT_PHASE1_TASKS_PATH)}
    salted_4k = _inject_cold_salt(tasks["p1-long-ctx-4k"], "tag-1")
    assert salted_4k.startswith("[RequestRef: tag-1]\n")
    unsalted_json = _inject_cold_salt(tasks["p1-ja-json-meeting"], "tag-1")
    assert unsalted_json == tasks["p1-ja-json-meeting"].prompt

    conds = default_conditions()
    assert set(conds.keys()) == {"kapitsa_ane_on", "kapitsa_ane_off", "mlx_lm", "llama_cpp"}
    assert conds["kapitsa_ane_off"].env_overrides["NI_ANE"] == "0"
    for cond in conds.values():
        cmd_str = " ".join(cond.cmd)
        assert "127.0.0.1" in cmd_str
        assert "18080" in cmd_str
        assert "0.0.0.0" not in cmd_str
        assert cond.env_overrides["HF_HOME"].startswith("/Volumes/SSD480/aar-eval")
        assert cond.env_overrides["KAPITSA_HOME"].startswith("/Volumes/SSD480/aar-eval")

    sample_summary = {
        "runtime_label": "mock_rt",
        "model": "qwen3.5-4b",
        "overall": {
            "peak_server_rss_mib": 4100.0,
            "telemetry": {
                "peak_gpu_mem_in_use_mib": 3200.0,
                "swap_delta_mib": 12.0,
                "swap_peak_delta_mib": 24.0,
                "ane_power": {"mean_watts": 1.2, "peak_watts": 3.5},
                "disk_write_delta_mb": 5.5,
            },
        },
        "concurrency_1": {
            "succeeded_tasks": 9,
            "total_tasks": 10,
            "mean_quality_score": 0.95,
            "successful_tasks_per_hour": 360.0,
            "median_ttft_ms": 2000.0,
            "mean_decode_tok_s": 38.0,
            "chip_j_per_successful_task": 85.0,
            "sys_j_per_successful_task": 140.0,
            "telemetry": {
                "ane_power": {"mean_watts": 1.5, "peak_watts": 3.5},
                "chip_power": {"mean_watts": 10.2, "peak_watts": 14.0},
                "sys_power": {"mean_watts": 17.5, "peak_watts": 22.0},
            },
            "by_category": {
                "long_context_4k": {"mean_prefill_tok_s": 480.0},
                "long_context_8k": {"mean_prefill_tok_s": 450.0},
            },
        },
        "concurrency_2": {
            "succeeded_tasks": 4,
            "total_tasks": 4,
            "successful_tasks_per_hour": 240.0,
        },
    }
    (tmp_path / "mock_rt_summary.json").write_text(json.dumps(sample_summary), encoding="utf-8")
    agg = aggregate_summaries(tmp_path)
    assert len(agg["runtimes"]) == 1
    assert agg["runtimes"][0]["c1_4k_prefill_tok_s"] == 480.0
    assert (tmp_path / "comparison_summary.json").is_file()
