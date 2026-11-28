"""Phase 1.5 live Go/No-Go evaluation harness for Inkling-2-Mini vs Qwen3.5-4B on M1 16GB.

Measures isolated ``llama.cpp`` (``b12751`` with ``inkling2_loop``) running
``Inkling-2-Mini`` Q2/IQ2 GGUFs against Phase 1's ``Qwen3.5-4B`` (Kapitsa ANE ON)
baseline across:
1. Phase 1 office benchmark suite (``benchmarks/tasks/phase1_office_tasks.jsonl``)
2. Phase 1.5 hard reasoning & agent-planning suite
   (``benchmarks/tasks/phase15_hard_tasks.jsonl``)

Enforces strict runtime isolation on ``127.0.0.1:18080``, keeping all binaries,
weights, caches, and artifacts strictly under ``/Volumes/SSD480/aar-eval/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import httpx

from aar.adapters.base import AdapterError, CompletionRequest, CompletionResponse, Message
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.engine.runner import VerificationResult
from aar.telemetry.macmon import (
    MacmonCollector,
    MacmonTelemetrySummary,
    read_process_tree_rss_mib,
)
from aar.telemetry.metrics import (
    TaskBenchmarkRecord,
    collect_system_snapshot,
    read_swapusage,
    write_jsonl_record,
)
from benchmarks.phase1_compare import _build_completion_request, _inject_cold_salt
from benchmarks.phase1_matrix import (
    EVAL_ROOT,
    KAPITSA_BIN,
    terminate_server,
    wait_for_port_free,
)
from benchmarks.runner import (
    DEFAULT_PHASE1_TASKS_PATH,
    BenchmarkTaskSpec,
    _extract_json_text,
    verify_task_output,
)

DEFAULT_PHASE15_HARD_TASKS_PATH = (
    Path(__file__).resolve().parent / "tasks" / "phase15_hard_tasks.jsonl"
)
DEFAULT_PHASE15_OUTPUT_DIR = (
    EVAL_ROOT / "benchmarks" / "phase1.5-inkling-m1-16gb-20261126"
)
INKLING_LLAMA_SERVER_BIN = (
    EVAL_ROOT / "llama-cpp-inkling" / "llama-b12751" / "llama-server"
)
INKLING_IQ2_XXS_PATH = EVAL_ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"
INKLING_Q2_K_XL_PATH = EVAL_ROOT / "models" / "Inkling-2-Mini-UD-Q2_K_XL.gguf"

_CLAUSE_NUM_RE = re.compile(r"(\d+)")
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


class Phase15TaskSpec(BenchmarkTaskSpec):
    """Benchmark task spec extended with deterministic hard-reasoning assertions."""

    hard_assertions: dict[str, Any] | None = None


def load_phase15_tasks(path: Path) -> list[Phase15TaskSpec]:
    """Load Phase 1 or Phase 1.5 JSONL tasks."""
    if not path.is_file():
        raise FileNotFoundError(f"Task file not found: {path}")
    tasks: list[Phase15TaskSpec] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            tasks.append(Phase15TaskSpec.model_validate(data))
        except Exception as exc:
            raise ValueError(f"Invalid task JSON at {path}:{line_no}: {exc}") from exc
    return tasks


def _normalize_clause_id(raw: Any) -> str:
    text = str(raw).strip().translate(_FULLWIDTH_DIGITS)
    match = _CLAUSE_NUM_RE.search(text)
    if match:
        return f"第{int(match.group(1))}条"
    return text


def _approx_equal(actual: Any, expected: Any, tol: float = 1e-3) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tol)
    return actual == expected


def _verify_hard_assertions(
    assertions: dict[str, Any],
    parsed: Any,
) -> tuple[int, int, list[str]]:
    """Run deterministic domain assertions on parsed JSON output.

    Returns ``(checks_passed, checks_total, issues)``.
    """
    if not isinstance(parsed, dict):
        return 0, 1, ["Hard assertions require a JSON object root"]

    kind = assertions.get("type")
    passed = 0
    total = 0
    issues: list[str] = []

    if kind == "budget_opt":
        expected_ids = assertions["expected_selected_ids"]
        actual_ids = parsed.get("selected_ids")
        total += 1
        if (
            isinstance(actual_ids, list)
            and len(actual_ids) == len(expected_ids)
            and set(actual_ids) == set(expected_ids)
        ):
            passed += 1
        else:
            issues.append(
                f"selected_ids mismatch: expected {expected_ids!r}, got {actual_ids!r}"
            )
        for key, expected_val in assertions.get("expected_exact", {}).items():
            total += 1
            actual_val = parsed.get(key)
            if _approx_equal(actual_val, expected_val):
                passed += 1
            else:
                issues.append(f"{key} mismatch: expected {expected_val!r}, got {actual_val!r}")
        return passed, total, issues

    if kind == "dep_triage_plan":
        steps = parsed.get("steps")
        skipped = parsed.get("skipped_tools")
        if not isinstance(steps, list):
            return 0, 8, ["'steps' must be a list"]

        # 1. Exact step count & no forbidden tools
        expected_count = int(assertions.get("expected_step_count", 6))
        total += 1
        if len(steps) == expected_count:
            passed += 1
        else:
            issues.append(f"Expected {expected_count} steps, got {len(steps)}")

        tool_names = [s.get("tool") if isinstance(s, dict) else None for s in steps]
        forbidden = set(assertions.get("forbidden_tools", []))
        total += 1
        found_forbidden = [t for t in tool_names if t in forbidden]
        if not found_forbidden:
            passed += 1
        else:
            issues.append(f"Forbidden tool(s) included in steps: {found_forbidden}")

        # 2. Forbidden tool listed in skipped_tools
        req_skipped = set(assertions.get("required_skipped_tools", []))
        total += 1
        skipped_set = set(skipped) if isinstance(skipped, list) else set()
        if req_skipped.issubset(skipped_set):
            passed += 1
        else:
            issues.append(f"skipped_tools missing {sorted(req_skipped)}: got {skipped!r}")

        # 3. Match exact required steps & parameter overrides
        def _find_step(name: str, arg_pred: dict[str, Any]) -> int | None:
            for idx, item in enumerate(steps):
                if not isinstance(item, dict) or item.get("tool") != name:
                    continue
                args = item.get("args")
                if not isinstance(args, dict):
                    continue
                if all(_approx_equal(args.get(k), v) for k, v in arg_pred.items()):
                    return idx
            return None

        idx_snap = _find_step("snapshot_db", {"cluster": "prod-core", "retention_days": 14})
        idx_dry = _find_step(
            "apply_schema_migration",
            {"cluster": "prod-core", "migration_id": "MIG-409", "dry_run": True},
        )
        idx_live = _find_step(
            "apply_schema_migration",
            {"cluster": "prod-core", "migration_id": "MIG-409", "dry_run": False},
        )
        idx_drain = _find_step("drain_region", {"region": "eu-west", "max_unavailable_pct": 10})
        idx_deploy = _find_step(
            "deploy_service",
            {"service": "checkout-api", "version": "v2.14.0", "region": "eu-west"},
        )
        idx_cab = _find_step(
            "notify_cab",
            {"ticket_id": "CAB-8821", "status": "completed"},
        )

        step_checks = [
            ("snapshot_db(prod-core, retention_days=14)", idx_snap),
            ("apply_schema_migration(MIG-409, dry_run=true)", idx_dry),
            ("apply_schema_migration(MIG-409, dry_run=false)", idx_live),
            ("drain_region(eu-west, max_unavailable_pct=10)", idx_drain),
            ("deploy_service(checkout-api, v2.14.0, eu-west)", idx_deploy),
            ("notify_cab(CAB-8821, completed)", idx_cab),
        ]
        for label, idx in step_checks:
            total += 1
            if idx is not None:
                passed += 1
            else:
                issues.append(f"Missing or invalid-args step: {label}")

        # 4. Dependency ordering checks
        total += 1
        if (
            idx_snap is not None
            and idx_dry is not None
            and idx_live is not None
            and idx_drain is not None
            and idx_deploy is not None
            and idx_cab is not None
            and idx_snap < idx_dry < idx_live < idx_deploy < idx_cab
            and idx_drain < idx_deploy < idx_cab
            and idx_cab == len(steps) - 1
        ):
            passed += 1
        else:
            issues.append(
                "Dependency ordering violated: "
                f"snap={idx_snap}, dry={idx_dry}, live={idx_live}, "
                f"drain={idx_drain}, deploy={idx_deploy}, cab={idx_cab}"
            )
        return passed, total, issues

    if kind == "policy_contradictions":
        expected_pairs = {
            tuple(sorted(_normalize_clause_id(c) for c in pair))
            for pair in assertions["expected_pairs"]
        }
        expected_clean = {
            _normalize_clause_id(c) for c in assertions["expected_clean_clauses"]
        }

        total += 1
        if parsed.get("contradiction_count") == len(expected_pairs):
            passed += 1
        else:
            issues.append(
                f"contradiction_count expected {len(expected_pairs)}, "
                f"got {parsed.get('contradiction_count')!r}"
            )

        raw_contras = parsed.get("contradictions")
        actual_pairs: set[tuple[str, str]] = set()
        if isinstance(raw_contras, list):
            for entry in raw_contras:
                if isinstance(entry, dict) and "clause_a" in entry and "clause_b" in entry:
                    a = _normalize_clause_id(entry["clause_a"])
                    b = _normalize_clause_id(entry["clause_b"])
                    actual_pairs.add((a, b) if a <= b else (b, a))

        # Award per-pair credit + zero false-positive check
        for exp_pair in sorted(expected_pairs):
            total += 1
            if exp_pair in actual_pairs:
                passed += 1
            else:
                issues.append(f"Missing contradiction pair: {exp_pair}")

        extra_pairs = actual_pairs - expected_pairs
        total += 1
        if not extra_pairs:
            passed += 1
        else:
            issues.append(f"False-positive contradiction pairs: {sorted(extra_pairs)}")

        raw_clean = parsed.get("clean_clauses")
        actual_clean = (
            {_normalize_clause_id(c) for c in raw_clean}
            if isinstance(raw_clean, list)
            else set()
        )
        total += 1
        if actual_clean == expected_clean:
            passed += 1
        else:
            missing_clean = sorted(expected_clean - actual_clean)
            extra_clean = sorted(actual_clean - expected_clean)
            issues.append(
                f"clean_clauses mismatch: missing={missing_clean}, extra={extra_clean}"
            )
        return passed, total, issues

    if kind == "sre_capacity_sla":
        for key, expected_val in assertions.get("expected_exact", {}).items():
            total += 1
            actual_val = parsed.get(key)
            if _approx_equal(actual_val, expected_val):
                passed += 1
            else:
                issues.append(f"{key} mismatch: expected {expected_val!r}, got {actual_val!r}")
        return passed, total, issues

    return 0, 1, [f"Unknown hard_assertions type: {kind!r}"]


def verify_phase15_output(
    spec: Phase15TaskSpec,
    response: CompletionResponse,
) -> VerificationResult:
    """Verify both base Phase 1 criteria and Phase 1.5 deterministic hard assertions."""
    base_verdict = verify_task_output(spec, response)
    if not spec.hard_assertions:
        return base_verdict

    candidate_json, _ = _extract_json_text(response.text)
    try:
        parsed = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        return VerificationResult(
            passed=False,
            score=round(base_verdict.score * 0.25, 4),
            feedback=f"{base_verdict.feedback}; hard_assertions skipped (invalid JSON: {exc})",
        )

    hard_passed, hard_total, hard_issues = _verify_hard_assertions(spec.hard_assertions, parsed)
    hard_score = hard_passed / hard_total if hard_total > 0 else 1.0
    # Weight hard logical correctness heavily (70%) alongside schema/Japanese compliance (30%)
    combined_score = round(0.30 * base_verdict.score + 0.70 * hard_score, 4)
    all_passed = base_verdict.passed and (hard_passed == hard_total)
    if all_passed:
        return VerificationResult(
            passed=True,
            score=1.0,
            feedback=f"All base + {hard_total} hard assertions passed",
        )
    parts: list[str] = []
    if not base_verdict.passed:
        parts.append(f"base: {base_verdict.feedback}")
    if hard_issues:
        parts.append(f"hard({hard_passed}/{hard_total}): " + "; ".join(hard_issues))
    return VerificationResult(
        passed=False,
        score=combined_score,
        feedback=" | ".join(parts),
    )


def evaluate_phase15_gates(
    *,
    inkling_decode_tok_s: float,
    inkling_swap_delta_mib: float,
    inkling_disk_write_mb: float,
    inkling_office_pass_rate: float,
    inkling_hard_pass_rate: float,
    inkling_hard_quality: float,
    baseline_4b_hard_pass_rate: float,
    baseline_4b_hard_quality: float,
    swap_converged: bool,
) -> dict[str, Any]:
    """Evaluate Phase 1.5 Go/No-Go gates for Option A (exclusive local Inkling-2-Mini)."""
    gate_swap_ssd = swap_converged and (inkling_disk_write_mb < 1536.0)
    gate_decode = inkling_decode_tok_s >= 12.0
    quality_gain_over_4b = (
        inkling_hard_pass_rate > baseline_4b_hard_pass_rate
        or (inkling_hard_quality - baseline_4b_hard_quality) >= 0.10
    )
    no_office_breakdown = inkling_office_pass_rate >= 0.80
    gate_quality = quality_gain_over_4b and no_office_breakdown

    overall_go = gate_swap_ssd and gate_decode and gate_quality
    return {
        "verdict": "GO_OPTION_A" if overall_go else "NO_GO_OPTION_A_CHOOSE_OPTION_C",
        "overall_go": overall_go,
        "gates": {
            "swap_and_ssd_write": {
                "passed": gate_swap_ssd,
                "swap_converged": swap_converged,
                "swap_delta_mib": round(inkling_swap_delta_mib, 2),
                "disk_write_mb": round(inkling_disk_write_mb, 2),
                "threshold_disk_write_mb": 1536.0,
            },
            "decode_speed": {
                "passed": gate_decode,
                "decode_tok_s": round(inkling_decode_tok_s, 2),
                "threshold_tok_s": 12.0,
            },
            "quality_gain_without_breakdown": {
                "passed": gate_quality,
                "quality_gain_over_4b": quality_gain_over_4b,
                "no_office_breakdown": no_office_breakdown,
                "inkling_office_pass_rate": round(inkling_office_pass_rate, 4),
                "inkling_hard_pass_rate": round(inkling_hard_pass_rate, 4),
                "inkling_hard_quality": round(inkling_hard_quality, 4),
                "baseline_4b_hard_pass_rate": round(baseline_4b_hard_pass_rate, 4),
                "baseline_4b_hard_quality": round(baseline_4b_hard_quality, 4),
            },
        },
    }


def wait_for_server_ready_with_cold_time(
    base_url: str,
    proc: subprocess.Popen[str],
    *,
    spawn_ts: float,
    timeout_sec: float = 300.0,
) -> tuple[float, list[str]]:
    """Wait until ``/health`` (if present) and ``/v1/models`` report ready.

    Returns ``(cold_load_sec, model_ids)``.
    """
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    deadline = time.monotonic() + timeout_sec
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
            try:
                # llama-server exposes /health (returns 503 while loading, 200 when ready)
                h_resp = client.get(f"{root_url}/health")
                if h_resp.status_code == 503:
                    time.sleep(0.5)
                    continue
            except Exception:
                pass
            try:
                resp = client.get(f"{base_url}/models")
                if resp.status_code == 200:
                    data = resp.json()
                    models = [
                        str(m.get("id", ""))
                        for m in data.get("data", [])
                        if isinstance(m, dict)
                    ]
                    if models:
                        cold_sec = round(time.perf_counter() - spawn_ts, 3)
                        return cold_sec, models
            except Exception:
                pass
            time.sleep(0.5)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_sec}s")


@dataclass(frozen=True)
class Phase15Condition:
    label: str
    cmd: list[str]
    env_overrides: dict[str, str]
    model_id: str
    suites: tuple[str, ...]
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_body_by_suite: dict[str, dict[str, Any]] = field(default_factory=dict)
    use_response_format_office: bool = True
    use_response_format_hard: bool = False
    hard_max_tokens_override: int | None = None
    timeout_sec: float = 300.0
    wait_for_log_marker: str | None = None
    notes: str = ""


def _execute_phase15_task(
    *,
    runtime_label: str,
    run_id: str,
    suite_name: str,
    spec: Phase15TaskSpec,
    base_url: str,
    model: str,
    salt_tag: str,
    timeout_sec: float,
    extra_body: dict[str, Any] | None,
    collector: MacmonCollector,
    server_pid: int | None,
    baseline_swap_mib: float | None,
    use_response_format: bool,
    max_tokens_override: int | None = None,
) -> tuple[TaskBenchmarkRecord, dict[str, Any]]:
    adapter = OpenAICompatAdapter(
        base_url=base_url,
        timeout_sec=timeout_sec,
        max_retries=1,
        stream=True,
        extra_body=extra_body,
    )
    prompt_text = _inject_cold_salt(spec, salt_tag)
    req = _build_completion_request(
        spec, model=model, prompt_override=prompt_text, timeout_sec=timeout_sec
    )
    if not use_response_format:
        req.response_format = None
    if max_tokens_override is not None and max_tokens_override > req.max_tokens:
        req.max_tokens = max_tokens_override

    start_idx = collector.sample_count()
    start_ts = time.perf_counter()
    response: CompletionResponse | None = None
    error_msg: str | None = None
    try:
        response = adapter.generate(req)
    except (AdapterError, RuntimeError) as exc:
        error_msg = str(exc)
    finally:
        adapter.close()

    wall_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
    if collector.available and collector.sample_count() <= start_idx:
        time.sleep(min(collector.interval_ms / 1000.0, 0.55))
    task_telem = collector.summarize(start_index=start_idx)

    swap_now = read_swapusage()
    swap_used_mib = swap_now.used_mib if swap_now is not None else None
    swap_delta_mib = (
        round(swap_used_mib - baseline_swap_mib, 2)
        if swap_used_mib is not None and baseline_swap_mib is not None
        else 0.0
    )
    srv_rss = (
        task_telem.peak_server_rss_mib
        if task_telem.peak_server_rss_mib is not None
        else (read_process_tree_rss_mib(server_pid) if server_pid is not None else None)
    )

    if response is not None:
        verdict = verify_phase15_output(spec, response)
        success = verdict.passed
        quality_score = verdict.score
        feedback = verdict.feedback
        ttft_ms = response.ttft_ms
        prefill_tok_s = response.prefill_tok_s
        decode_tok_s = response.decode_tok_s
        prompt_tokens = response.prompt_tokens
        completion_tokens = response.completion_tokens
        out_model = response.model
        resp_debug = {
            "run_id": run_id,
            "runtime": runtime_label,
            "suite": suite_name,
            "task_id": spec.task_id,
            "category": spec.category,
            "success": success,
            "quality_score": quality_score,
            "feedback": feedback,
            "finish_reason": response.finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_tok_s,
            "wall_time_ms": wall_ms,
            "peak_rss_mib": srv_rss,
            "swap_used_mib": swap_used_mib,
            "text": response.text,
            "tool_calls": [tc.model_dump() for tc in response.tool_calls],
            "raw_metadata": response.raw_metadata,
        }
    else:
        success = False
        quality_score = 0.0
        ttft_ms = wall_ms
        prefill_tok_s = 0.0
        decode_tok_s = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        out_model = model
        resp_debug = {
            "run_id": run_id,
            "runtime": runtime_label,
            "suite": suite_name,
            "task_id": spec.task_id,
            "category": spec.category,
            "success": False,
            "quality_score": 0.0,
            "error": error_msg,
            "wall_time_ms": wall_ms,
            "peak_rss_mib": srv_rss,
            "swap_used_mib": swap_used_mib,
        }

    wall_sec = wall_ms / 1000.0
    chip_j: float | None = None
    sys_j: float | None = None
    ane_w: float | None = None
    chip_w: float | None = None
    if task_telem.available:
        ane_w = task_telem.ane_power.mean_watts
        chip_w = task_telem.chip_power.mean_watts
        if task_telem.sample_count <= 2:
            chip_j = round(task_telem.chip_power.mean_watts * wall_sec, 3)
            sys_j = round(task_telem.sys_power.mean_watts * wall_sec, 3)
        else:
            chip_j = task_telem.chip_energy_joules
            sys_j = task_telem.sys_energy_joules

    record = TaskBenchmarkRecord(
        run_id=run_id,
        task_id=spec.task_id,
        category=spec.category,
        adapter=runtime_label,
        model=out_model,
        target_context_tokens=spec.target_context_tokens,
        success=success,
        attempts=1,
        quality_score=quality_score,
        ttft_ms=ttft_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        wall_time_ms=wall_ms,
        process_rss_mib=srv_rss or 0.0,
        server_rss_mib=srv_rss,
        swap_used_mib=swap_used_mib,
        swap_delta_mib=swap_delta_mib,
        sustained_swap_growth=False,
        budget_breached=(srv_rss is not None and srv_rss > 6144.0),
        prefix_cache_hit=False,
        energy_joules=chip_j,
        sys_energy_joules=sys_j,
        ane_avg_watts=ane_w,
        chip_avg_watts=chip_w,
        concurrency=1,
        trial=1,
        error=error_msg,
    )
    return record, resp_debug


def _summarize_suite(
    records: list[TaskBenchmarkRecord],
    wall_sec: float,
    telem: MacmonTelemetrySummary,
) -> dict[str, Any]:
    total = len(records)
    succeeded = sum(1 for r in records if r.success)
    valid_prefill = [r.prefill_tok_s for r in records if r.prefill_tok_s > 0]
    valid_decode = [r.decode_tok_s for r in records if r.decode_tok_s > 0]
    pure_decode = [
        r.decode_tok_s
        for r in records
        if r.decode_tok_s > 0 and r.category != "tool_call"
    ]
    valid_ttft = [r.ttft_ms for r in records if r.error is None]
    rss_vals = [r.server_rss_mib for r in records if r.server_rss_mib is not None]

    by_task: dict[str, dict[str, Any]] = {}
    for rec in records:
        by_task[rec.task_id] = {
            "category": rec.category,
            "success": rec.success,
            "quality_score": rec.quality_score,
            "prompt_tokens": rec.prompt_tokens,
            "completion_tokens": rec.completion_tokens,
            "ttft_ms": rec.ttft_ms,
            "prefill_tok_s": rec.prefill_tok_s,
            "decode_tok_s": rec.decode_tok_s,
            "wall_time_ms": rec.wall_time_ms,
            "peak_rss_mib": rec.server_rss_mib,
            "swap_used_mib": rec.swap_used_mib,
            "chip_j": rec.energy_joules,
            "sys_j": rec.sys_energy_joules,
            "ane_avg_watts": rec.ane_avg_watts,
            "error": rec.error,
        }

    peak_rss = telem.peak_server_rss_mib
    if peak_rss is None and rss_vals:
        peak_rss = round(max(rss_vals), 2)

    return {
        "total_tasks": total,
        "succeeded_tasks": succeeded,
        "success_rate": round(succeeded / total, 4) if total else 0.0,
        "mean_quality_score": round(mean(r.quality_score for r in records), 4) if total else 0.0,
        "wall_time_sec": round(wall_sec, 3),
        "successful_tasks_per_hour": round((succeeded / wall_sec) * 3600.0, 2)
        if wall_sec > 0
        else 0.0,
        "median_ttft_ms": round(median(valid_ttft), 2) if valid_ttft else 0.0,
        "mean_prefill_tok_s": round(mean(valid_prefill), 2) if valid_prefill else 0.0,
        "mean_decode_tok_s": round(mean(valid_decode), 2) if valid_decode else 0.0,
        "mean_pure_decode_tok_s": round(mean(pure_decode), 2) if pure_decode else 0.0,
        "peak_server_rss_mib": peak_rss,
        "peak_server_rss_gib": round(peak_rss / 1024.0, 3) if peak_rss is not None else None,
        "peak_gpu_mem_in_use_mib": telem.peak_gpu_mem_in_use_mib,
        "peak_gpu_mem_in_use_gib": round(telem.peak_gpu_mem_in_use_mib / 1024.0, 3),
        "chip_j_per_successful_task": telem.joules_per_successful_task(succeeded, rail="chip"),
        "sys_j_per_successful_task": telem.joules_per_successful_task(succeeded, rail="sys"),
        "telemetry": telem.model_dump(),
        "by_task": by_task,
    }


def run_phase15_condition(
    cond: Phase15Condition,
    *,
    output_dir: Path,
    logs_dir: Path,
    office_tasks_path: Path = DEFAULT_PHASE1_TASKS_PATH,
    hard_tasks_path: Path = DEFAULT_PHASE15_HARD_TASKS_PATH,
) -> dict[str, Any]:
    """Launch one isolated server on 127.0.0.1:18080, run suites, collect telemetry, teardown."""
    wait_for_port_free("127.0.0.1", 18080, timeout_sec=15.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / f"phase15_{cond.label}.log"
    macmon_jsonl = output_dir / f"{cond.label}_macmon.jsonl"
    summary_json = output_dir / f"{cond.label}_summary.json"
    if macmon_jsonl.exists():
        macmon_jsonl.unlink()

    ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"phase15-{cond.label}-{ts_slug}"

    host_before_launch = collect_system_snapshot(
        disk_paths=(Path("/"), Path("/Volumes/SSD480"))
    )
    swap_before_launch_mib = (
        host_before_launch.swap.used_mib if host_before_launch.swap else None
    )

    env = os.environ.copy()
    env.update(cond.env_overrides)

    print(f"\n=== [Phase 1.5] Starting {cond.label} ===", flush=True)
    print(f"CMD: {' '.join(cond.cmd)}", flush=True)
    print(f"Swap before launch: {swap_before_launch_mib} MiB", flush=True)

    with log_path.open("w", encoding="utf-8") as log_fh:
        spawn_ts = time.perf_counter()
        proc = subprocess.Popen(
            cond.cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        try:
            cold_load_sec, models = wait_for_server_ready_with_cold_time(
                "http://127.0.0.1:18080/v1",
                proc,
                spawn_ts=spawn_ts,
                timeout_sec=300.0,
            )
            ane_ready_sec: float | None = None
            if cond.wait_for_log_marker:
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
                    if (
                        cond.wait_for_log_marker in log_text
                        or "NI_ANE: Neural Engine FFN split" in log_text
                    ):
                        ane_ready_sec = round(time.perf_counter() - spawn_ts, 3)
                        print(
                            f"[{cond.label}] ANE ready marker observed at {ane_ready_sec}s",
                            flush=True,
                        )
                        break
                    time.sleep(0.5)

            post_load_rss_mib = read_process_tree_rss_mib(proc.pid)
            swap_post_load = read_swapusage()
            swap_post_load_mib = swap_post_load.used_mib if swap_post_load else None
            model_to_use = cond.model_id
            if models and cond.model_id == "AUTO":
                model_to_use = models[0]
            print(
                f"[{cond.label}] ready in {cold_load_sec}s pid={proc.pid} "
                f"model={model_to_use} post_load_rss={post_load_rss_mib} MiB "
                f"swap_post_load={swap_post_load_mib} MiB",
                flush=True,
            )

            # Warmup request outside measured macmon window
            warmup_extra = {
                **cond.extra_body,
                **cond.extra_body_by_suite.get("office", {}),
            }
            warmup_adapter = OpenAICompatAdapter(
                base_url="http://127.0.0.1:18080/v1",
                timeout_sec=min(cond.timeout_sec, 120.0),
                max_retries=2,
                stream=True,
                extra_body=warmup_extra,
            )
            try:
                w_req = CompletionRequest(
                    messages=[
                        Message(role="system", content="You are a concise assistant."),
                        Message(role="user", content="Reply with OK."),
                    ],
                    model=model_to_use,
                    max_tokens=32,
                    temperature=0.0,
                    timeout_sec=min(cond.timeout_sec, 120.0),
                )
                w_resp = warmup_adapter.generate(w_req)
                print(
                    f"[{cond.label}] warmup ok: ttft={w_resp.ttft_ms}ms "
                    f"decode={w_resp.decode_tok_s} tok/s text={w_resp.text[:40]!r}",
                    flush=True,
                )
            finally:
                warmup_adapter.close()

            time.sleep(1.0)
            post_warmup_rss_mib = read_process_tree_rss_mib(proc.pid)
            swap_post_warmup = read_swapusage()
            swap_post_warmup_mib = swap_post_warmup.used_mib if swap_post_warmup else None

            collector = MacmonCollector(
                interval_ms=500,
                server_pid=proc.pid,
                raw_log_path=macmon_jsonl,
            )
            collector.start()
            time.sleep(0.75)

            suite_summaries: dict[str, Any] = {}
            all_records: list[TaskBenchmarkRecord] = []
            overall_start_idx = collector.sample_count()
            overall_start_wall = time.perf_counter()

            try:
                for suite_name in cond.suites:
                    if suite_name == "office":
                        specs = load_phase15_tasks(office_tasks_path)
                        use_rf = cond.use_response_format_office
                        max_tok_ov = None
                    elif suite_name == "hard":
                        specs = load_phase15_tasks(hard_tasks_path)
                        use_rf = cond.use_response_format_hard
                        max_tok_ov = cond.hard_max_tokens_override
                    else:
                        raise ValueError(f"Unknown suite {suite_name!r}")

                    tasks_jsonl = output_dir / f"{cond.label}_{suite_name}_tasks.jsonl"
                    responses_jsonl = output_dir / f"{cond.label}_{suite_name}_responses.jsonl"
                    for p in (tasks_jsonl, responses_jsonl):
                        if p.exists():
                            p.unlink()

                    suite_start_idx = collector.sample_count()
                    suite_start_wall = time.perf_counter()
                    suite_recs: list[TaskBenchmarkRecord] = []

                    for spec in specs:
                        salt = f"{cond.label}-{suite_name}-{spec.task_id}"
                        suite_extra = {
                            **cond.extra_body,
                            **cond.extra_body_by_suite.get(suite_name, {}),
                        }
                        rec, dbg = _execute_phase15_task(
                            runtime_label=cond.label,
                            run_id=run_id,
                            suite_name=suite_name,
                            spec=spec,
                            base_url="http://127.0.0.1:18080/v1",
                            model=model_to_use,
                            salt_tag=salt,
                            timeout_sec=cond.timeout_sec,
                            extra_body=suite_extra,
                            collector=collector,
                            server_pid=proc.pid,
                            baseline_swap_mib=swap_post_warmup_mib,
                            use_response_format=use_rf,
                            max_tokens_override=max_tok_ov,
                        )
                        suite_recs.append(rec)
                        all_records.append(rec)
                        write_jsonl_record(tasks_jsonl, rec)
                        with responses_jsonl.open("a", encoding="utf-8") as rfh:
                            rfh.write(json.dumps(dbg, ensure_ascii=False) + "\n")
                        print(
                            f"[{cond.label}][{suite_name}] {spec.task_id}: "
                            f"ok={rec.success} q={rec.quality_score:.3f} "
                            f"ptok={rec.prompt_tokens} ctok={rec.completion_tokens} "
                            f"ttft={rec.ttft_ms}ms pf={rec.prefill_tok_s}t/s "
                            f"dec={rec.decode_tok_s}t/s rss={rec.server_rss_mib}MiB "
                            f"swap={rec.swap_used_mib}MiB",
                            flush=True,
                        )

                    suite_wall = time.perf_counter() - suite_start_wall
                    suite_telem = collector.summarize(start_index=suite_start_idx)
                    suite_summaries[suite_name] = _summarize_suite(
                        suite_recs, suite_wall, suite_telem
                    )
            finally:
                overall_wall = time.perf_counter() - overall_start_wall
                overall_telem = collector.summarize(start_index=overall_start_idx)
                collector.stop()

            host_after = collect_system_snapshot(
                disk_paths=(Path("/"), Path("/Volumes/SSD480"))
            )
            summary = {
                "run_id": run_id,
                "label": cond.label,
                "model": model_to_use,
                "cmd": cond.cmd,
                "extra_body": cond.extra_body,
                "notes": cond.notes,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "server_pid": proc.pid,
                "cold_load_sec": cold_load_sec,
                "ane_ready_sec": ane_ready_sec,
                "post_load_rss_mib": post_load_rss_mib,
                "post_load_rss_gib": round(post_load_rss_mib / 1024.0, 3)
                if post_load_rss_mib is not None
                else None,
                "post_warmup_rss_mib": post_warmup_rss_mib,
                "swap_before_launch_mib": swap_before_launch_mib,
                "swap_post_load_mib": swap_post_load_mib,
                "swap_post_warmup_mib": swap_post_warmup_mib,
                "swap_load_shift_mib": round(swap_post_load_mib - swap_before_launch_mib, 2)
                if swap_post_load_mib is not None and swap_before_launch_mib is not None
                else None,
                "host_before_launch": host_before_launch.model_dump(),
                "host_after": host_after.model_dump(),
                "overall": _summarize_suite(all_records, overall_wall, overall_telem),
                "suites": suite_summaries,
            }
            summary_json.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return summary
        finally:
            print(f"[{cond.label}] shutting down pid={proc.pid}...", flush=True)
            terminate_server(proc)
            print(f"[{cond.label}] stopped cleanly; port 18080 free.", flush=True)


def build_default_conditions(
    *,
    inkling_extra_body: dict[str, Any] | None = None,
    inkling_reasoning_flag: str | None = None,
) -> dict[str, Phase15Condition]:
    """Return Phase 1.5 isolated evaluation conditions on 127.0.0.1:18080."""
    base_env = {
        "HF_HOME": str(EVAL_ROOT / "hf-cache"),
        "KAPITSA_HOME": str(EVAL_ROOT / "kapitsa-home"),
    }

    def _inkling_cmd(model_path: Path) -> list[str]:
        cmd = [
            str(INKLING_LLAMA_SERVER_BIN),
            "-m",
            str(model_path),
            "-ngl",
            "99",
            "-np",
            "1",
            "-c",
            "8192",
            "-ctk",
            "q8_0",
            "-ctv",
            "q4_0",
            "-fa",
            "on",
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
        ]
        if inkling_reasoning_flag is not None:
            cmd.extend(["--reasoning", inkling_reasoning_flag])
        return cmd

    kapitsa_dflash_none_cmd = [
        str(KAPITSA_BIN),
        "serve",
        "--model",
        "4b",
        "--private",
        "--local",
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
        "--disk-cache",
        "0",
        "--context",
        "8192",
        "--slots",
        "1",
        "--idle-unload",
        "0",
        "--mem-budget",
        "6",
        "--dflash",
        "none",
    ]

    return {
        "inkling_iq2_xxs": Phase15Condition(
            label="inkling_iq2_xxs",
            cmd=_inkling_cmd(INKLING_IQ2_XXS_PATH),
            env_overrides=dict(base_env),
            model_id="AUTO",
            suites=("office", "hard"),
            extra_body=dict(inkling_extra_body or {}),
            extra_body_by_suite={
                "office": {"enable_thinking": False, "reasoning_effort": "none"},
                "hard": {"enable_thinking": True, "reasoning_effort": "low"},
            },
            use_response_format_office=True,
            use_response_format_hard=False,
            hard_max_tokens_override=2048,
            timeout_sec=600.0,
            notes=(
                "Inkling-2-Mini-UD-IQ2_XXS (7.90 GiB) via llama.cpp b12751, "
                "KV q8_0/q4_0, FA on (default mmap)"
            ),
        ),
        "inkling_q2_k_xl": Phase15Condition(
            label="inkling_q2_k_xl",
            cmd=_inkling_cmd(INKLING_Q2_K_XL_PATH),
            env_overrides=dict(base_env),
            model_id="AUTO",
            suites=("office", "hard"),
            extra_body=dict(inkling_extra_body or {}),
            extra_body_by_suite={
                "office": {"enable_thinking": False, "reasoning_effort": "none"},
                "hard": {"enable_thinking": True, "reasoning_effort": "low"},
            },
            use_response_format_office=True,
            use_response_format_hard=False,
            hard_max_tokens_override=2048,
            timeout_sec=600.0,
            notes=(
                "Inkling-2-Mini-UD-Q2_K_XL (8.51 GiB) via llama.cpp b12751, "
                "KV q8_0/q4_0, FA on (default mmap)"
            ),
        ),
        "qwen4b_kapitsa_nothink": Phase15Condition(
            label="qwen4b_kapitsa_nothink",
            cmd=kapitsa_dflash_none_cmd,
            env_overrides=dict(base_env),
            model_id="qwen3.5-4b",
            suites=("hard",),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            use_response_format_office=True,
            use_response_format_hard=False,
            hard_max_tokens_override=1024,
            timeout_sec=240.0,
            wait_for_log_marker="NI_ANE: Neural Engine program ready",
            notes=(
                "Qwen3.5-4B 4-bit Kapitsa ANE ON "
                "(--dflash none --slots 1 --mem-budget 6), enable_thinking=false"
            ),
        ),
        "qwen4b_kapitsa_think": Phase15Condition(
            label="qwen4b_kapitsa_think",
            cmd=kapitsa_dflash_none_cmd,
            env_overrides=dict(base_env),
            model_id="qwen3.5-4b",
            suites=("hard",),
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            use_response_format_office=True,
            use_response_format_hard=False,
            hard_max_tokens_override=3072,
            timeout_sec=360.0,
            wait_for_log_marker="NI_ANE: Neural Engine program ready",
            notes=(
                "Qwen3.5-4B 4-bit Kapitsa ANE ON "
                "(--dflash none --slots 1 --mem-budget 6), enable_thinking=true"
            ),
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1.5 Inkling-2-Mini vs Qwen3.5-4B live Go/No-Go runner"
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["inkling_iq2_xxs", "qwen4b_kapitsa_nothink", "qwen4b_kapitsa_think"],
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE15_OUTPUT_DIR)
    parser.add_argument("--logs-dir", type=Path, default=EVAL_ROOT / "logs")
    parser.add_argument("--inkling-reasoning", choices=["on", "off", "auto"], default=None)
    args = parser.parse_args(argv)

    cond_map = build_default_conditions(inkling_reasoning_flag=args.inkling_reasoning)
    for name in args.conditions:
        if name not in cond_map:
            parser.error(f"Unknown condition {name!r}. Valid: {sorted(cond_map)}")

    results: dict[str, Any] = {}
    for name in args.conditions:
        results[name] = run_phase15_condition(
            cond_map[name],
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
        )
        time.sleep(3.0)

    agg_path = args.output_dir / "phase15_comparison_summary.json"
    existing: dict[str, Any] = {}
    if agg_path.exists():
        try:
            existing = json.loads(agg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing.update(results)
    agg_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved aggregated Phase 1.5 summary to {agg_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
