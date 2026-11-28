"""Phase 1 multi-runtime baseline comparison harness for AOI Adaptive Runtime (AAR).

Executes the Phase 1 office-agent suite (JSON Schema extraction, tool calling,
Python coding edit, 4K & 8K bilingual long-context prefill/QA) against a live
loopback OpenAI-compatible runtime on ``127.0.0.1:18080`` at both
``concurrency=1`` and ``concurrency=2``, while continuously collecting
``macmon`` power/ANE/memory/swap/disk telemetry and server process tree RSS.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

from aar.adapters.base import AdapterError, CompletionRequest, CompletionResponse, Message
from aar.adapters.openai_compat import OpenAICompatAdapter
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
from benchmarks.runner import (
    DEFAULT_PHASE1_TASKS_PATH,
    BenchmarkTaskSpec,
    load_tasks,
    verify_task_output,
)


def _inject_cold_salt(spec: BenchmarkTaskSpec, salt_tag: str) -> str:
    """Prepend a tiny unique tag on long-context prompts to force cold prefill."""
    if spec.category.startswith("long_context"):
        return f"[RequestRef: {salt_tag}]\n" + spec.prompt
    return spec.prompt


def _build_completion_request(
    spec: BenchmarkTaskSpec,
    *,
    model: str,
    prompt_override: str | None = None,
    timeout_sec: float = 180.0,
) -> CompletionRequest:
    response_format: dict[str, Any] | None = None
    if spec.expected_schema is not None:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": spec.task_id, "schema": spec.expected_schema},
        }
    return CompletionRequest(
        messages=[
            Message(role="system", content=spec.system_prompt),
            Message(role="user", content=prompt_override or spec.prompt),
        ],
        model=model,
        max_tokens=spec.max_tokens,
        temperature=0.0,
        response_format=response_format,
        tools=spec.tools,
        timeout_sec=timeout_sec,
        target_context_tokens=spec.target_context_tokens,
    )


def _execute_single_task(
    *,
    runtime_label: str,
    run_id: str,
    spec: BenchmarkTaskSpec,
    base_url: str,
    model: str,
    concurrency: int,
    trial: int,
    salt_tag: str,
    timeout_sec: float,
    extra_body: dict[str, Any] | None,
    collector: MacmonCollector,
    server_pid: int | None,
    baseline_swap_mib: float | None,
    use_response_format: bool = True,
) -> tuple[TaskBenchmarkRecord, dict[str, Any]]:
    """Run one task with streaming TTFT measurement and objective verification."""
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
    # Give macmon at most one tick if the task was super fast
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
        verdict = verify_task_output(spec, response)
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
            "task_id": spec.task_id,
            "concurrency": concurrency,
            "trial": trial,
            "success": success,
            "quality_score": quality_score,
            "feedback": feedback,
            "finish_reason": response.finish_reason,
            "text_preview": response.text[:1200],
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
            "task_id": spec.task_id,
            "concurrency": concurrency,
            "trial": trial,
            "success": False,
            "quality_score": 0.0,
            "error": error_msg,
        }

    # For very short tasks (<=2 samples), scale power by actual wall time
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
        concurrency=concurrency,
        trial=trial,
        error=error_msg,
    )
    return record, resp_debug


def _summarize_phase(
    records: list[TaskBenchmarkRecord],
    wall_sec: float,
    telem: MacmonTelemetrySummary,
) -> dict[str, Any]:
    total = len(records)
    succeeded = sum(1 for r in records if r.success)
    valid_prefill = [r.prefill_tok_s for r in records if r.prefill_tok_s > 0]
    valid_decode = [r.decode_tok_s for r in records if r.decode_tok_s > 0]
    valid_ttft = [r.ttft_ms for r in records if r.error is None]
    rss_vals = [r.server_rss_mib for r in records if r.server_rss_mib is not None]

    # Per-category breakdown
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in records}):
        cat_recs = [r for r in records if r.category == cat]
        cat_ok = sum(1 for r in cat_recs if r.success)
        cat_ttft = [r.ttft_ms for r in cat_recs if r.error is None]
        cat_pf = [r.prefill_tok_s for r in cat_recs if r.prefill_tok_s > 0]
        cat_dec = [r.decode_tok_s for r in cat_recs if r.decode_tok_s > 0]
        cat_ane = [r.ane_avg_watts for r in cat_recs if r.ane_avg_watts is not None]
        by_cat[cat] = {
            "total": len(cat_recs),
            "succeeded": cat_ok,
            "success_rate": round(cat_ok / len(cat_recs), 4),
            "mean_quality": round(mean(r.quality_score for r in cat_recs), 4),
            "mean_prompt_tokens": round(mean(r.prompt_tokens for r in cat_recs), 1),
            "mean_completion_tokens": round(mean(r.completion_tokens for r in cat_recs), 1),
            "median_ttft_ms": round(median(cat_ttft), 2) if cat_ttft else 0.0,
            "mean_prefill_tok_s": round(mean(cat_pf), 2) if cat_pf else 0.0,
            "mean_decode_tok_s": round(mean(cat_dec), 2) if cat_dec else 0.0,
            "mean_ane_watts": round(mean(cat_ane), 4) if cat_ane else None,
        }

    tasks_per_hour = round((succeeded / wall_sec) * 3600.0, 2) if wall_sec > 0 else 0.0
    chip_j_per_ok = telem.joules_per_successful_task(succeeded, rail="chip")
    sys_j_per_ok = telem.joules_per_successful_task(succeeded, rail="sys")

    peak_rss = telem.peak_server_rss_mib
    if peak_rss is None and rss_vals:
        peak_rss = round(max(rss_vals), 2)

    return {
        "total_tasks": total,
        "succeeded_tasks": succeeded,
        "success_rate": round(succeeded / total, 4) if total else 0.0,
        "mean_quality_score": round(mean(r.quality_score for r in records), 4) if total else 0.0,
        "wall_time_sec": round(wall_sec, 3),
        "successful_tasks_per_hour": tasks_per_hour,
        "median_ttft_ms": round(median(valid_ttft), 2) if valid_ttft else 0.0,
        "mean_ttft_ms": round(mean(valid_ttft), 2) if valid_ttft else 0.0,
        "mean_prefill_tok_s": round(mean(valid_prefill), 2) if valid_prefill else 0.0,
        "mean_decode_tok_s": round(mean(valid_decode), 2) if valid_decode else 0.0,
        "peak_server_rss_mib": peak_rss,
        "chip_j_per_successful_task": chip_j_per_ok,
        "sys_j_per_successful_task": sys_j_per_ok,
        "telemetry": telem.model_dump(),
        "by_category": by_cat,
    }


def run_phase1_runtime(
    *,
    runtime_label: str,
    base_url: str,
    model: str,
    tasks_path: Path,
    output_dir: Path,
    server_pid: int | None = None,
    c1_trials: int = 2,
    c2_trials: int = 1,
    timeout_sec: float = 180.0,
    extra_body: dict[str, Any] | None = None,
    use_response_format: bool = True,
    macmon_interval_ms: int = 500,
) -> dict[str, Any]:
    """Execute warmup + C1 + C2 benchmark suite against one live runtime."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(tasks_path)
    ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"phase1-{runtime_label}-{ts_slug}"

    tasks_jsonl = output_dir / f"{runtime_label}_tasks.jsonl"
    responses_jsonl = output_dir / f"{runtime_label}_responses.jsonl"
    macmon_jsonl = output_dir / f"{runtime_label}_macmon.jsonl"
    summary_json = output_dir / f"{runtime_label}_summary.json"

    for p in (tasks_jsonl, responses_jsonl, macmon_jsonl):
        if p.exists():
            p.unlink()

    host_before = collect_system_snapshot(disk_paths=(Path("/"), Path("/Volumes/SSD480")))
    baseline_swap_mib = host_before.swap.used_mib if host_before.swap else None

    # 1) Warmup request (outside measured macmon slices)
    warmup_adapter = OpenAICompatAdapter(
        base_url=base_url,
        timeout_sec=timeout_sec,
        max_retries=2,
        stream=True,
        extra_body=extra_body,
    )
    try:
        if not warmup_adapter.healthcheck():
            raise RuntimeError(f"Runtime at {base_url} failed /models healthcheck")
        warmup_req = CompletionRequest(
            messages=[
                Message(role="system", content="You are a concise assistant."),
                Message(role="user", content="Reply with OK in one word."),
            ],
            model=model,
            max_tokens=16,
            temperature=0.0,
            timeout_sec=min(timeout_sec, 60.0),
        )
        warmup_resp = warmup_adapter.generate(warmup_req)
        print(
            f"[{runtime_label}] warmup ok: model={warmup_resp.model} "
            f"ttft={warmup_resp.ttft_ms}ms decode={warmup_resp.decode_tok_s}tok/s",
            flush=True,
        )
    finally:
        warmup_adapter.close()

    # Wait briefly for warmup idle settle and sample post-warmup baseline RSS/swap
    time.sleep(1.0)
    post_warmup_rss_mib = (
        read_process_tree_rss_mib(server_pid) if server_pid is not None else None
    )
    swap_after_warmup = read_swapusage()
    baseline_swap_mib = (
        swap_after_warmup.used_mib if swap_after_warmup is not None else baseline_swap_mib
    )

    collector = MacmonCollector(
        interval_ms=macmon_interval_ms,
        server_pid=server_pid,
        raw_log_path=macmon_jsonl,
    )
    collector.start()
    time.sleep(0.75)

    c1_records: list[TaskBenchmarkRecord] = []
    c2_4k_records: list[TaskBenchmarkRecord] = []
    c2_8k_records: list[TaskBenchmarkRecord] = []

    def _log_record(rec: TaskBenchmarkRecord, dbg: dict[str, Any]) -> None:
        write_jsonl_record(tasks_jsonl, rec)
        with responses_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dbg, ensure_ascii=False) + "\n")

    try:
        # 2) Concurrency=1 measured trials
        c1_start_idx = collector.sample_count()
        c1_start_wall = time.perf_counter()
        for trial in range(1, c1_trials + 1):
            for spec in tasks:
                salt = f"{runtime_label}-c1-t{trial}-{spec.task_id}"
                rec, dbg = _execute_single_task(
                    runtime_label=runtime_label,
                    run_id=run_id,
                    spec=spec,
                    base_url=base_url,
                    model=model,
                    concurrency=1,
                    trial=trial,
                    salt_tag=salt,
                    timeout_sec=timeout_sec,
                    extra_body=extra_body,
                    collector=collector,
                    server_pid=server_pid,
                    baseline_swap_mib=baseline_swap_mib,
                    use_response_format=use_response_format,
                )
                _log_record(rec, dbg)
                c1_records.append(rec)
                print(
                    f"[{runtime_label}] C1 t{trial} {spec.task_id:20s} "
                    f"pass={rec.success!s:5s} q={rec.quality_score:.2f} "
                    f"ptok={rec.prompt_tokens:4d} ctok={rec.completion_tokens:3d} "
                    f"ttft={rec.ttft_ms:7.1f}ms pf={rec.prefill_tok_s:6.1f} "
                    f"dec={rec.decode_tok_s:5.1f} rss={rec.server_rss_mib or 0:.0f}MiB "
                    f"ane={rec.ane_avg_watts or 0:.2f}W",
                    flush=True,
                )
        c1_wall_sec = time.perf_counter() - c1_start_wall
        c1_telem = collector.summarize(start_index=c1_start_idx)

        # 3) Concurrency=2 measured trials (4K and 8K context)
        spec_4k = next((t for t in tasks if t.category == "long_context_4k"), None)
        spec_8k = next((t for t in tasks if t.category == "long_context_8k"), None)

        c2_start_idx = collector.sample_count()
        c2_start_wall = time.perf_counter()

        c2_4k_start_idx = collector.sample_count()
        c2_4k_start_wall = time.perf_counter()
        if spec_4k is not None:
            for trial in range(1, c2_trials + 1):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [
                        pool.submit(
                            _execute_single_task,
                            runtime_label=runtime_label,
                            run_id=run_id,
                            spec=spec_4k,
                            base_url=base_url,
                            model=model,
                            concurrency=2,
                            trial=trial,
                            salt_tag=f"{runtime_label}-c2-4k-t{trial}-slot{slot}",
                            timeout_sec=timeout_sec,
                            extra_body=extra_body,
                            collector=collector,
                            server_pid=server_pid,
                            baseline_swap_mib=baseline_swap_mib,
                            use_response_format=use_response_format,
                        )
                        for slot in (1, 2)
                    ]
                    for fut in futs:
                        rec, dbg = fut.result()
                        _log_record(rec, dbg)
                        c2_4k_records.append(rec)
                        print(
                            f"[{runtime_label}] C2-4K t{trial} pass={rec.success!s:5s} "
                            f"q={rec.quality_score:.2f} ptok={rec.prompt_tokens:4d} "
                            f"ttft={rec.ttft_ms:7.1f}ms pf={rec.prefill_tok_s:6.1f} "
                            f"dec={rec.decode_tok_s:5.1f} rss={rec.server_rss_mib or 0:.0f}MiB",
                            flush=True,
                        )
        c2_4k_wall_sec = time.perf_counter() - c2_4k_start_wall
        c2_4k_telem = collector.summarize(start_index=c2_4k_start_idx)

        c2_8k_start_idx = collector.sample_count()
        c2_8k_start_wall = time.perf_counter()
        if spec_8k is not None:
            for trial in range(1, c2_trials + 1):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [
                        pool.submit(
                            _execute_single_task,
                            runtime_label=runtime_label,
                            run_id=run_id,
                            spec=spec_8k,
                            base_url=base_url,
                            model=model,
                            concurrency=2,
                            trial=trial,
                            salt_tag=f"{runtime_label}-c2-8k-t{trial}-slot{slot}",
                            timeout_sec=timeout_sec,
                            extra_body=extra_body,
                            collector=collector,
                            server_pid=server_pid,
                            baseline_swap_mib=baseline_swap_mib,
                            use_response_format=use_response_format,
                        )
                        for slot in (1, 2)
                    ]
                    for fut in futs:
                        rec, dbg = fut.result()
                        _log_record(rec, dbg)
                        c2_8k_records.append(rec)
                        print(
                            f"[{runtime_label}] C2-8K t{trial} pass={rec.success!s:5s} "
                            f"q={rec.quality_score:.2f} ptok={rec.prompt_tokens:4d} "
                            f"ttft={rec.ttft_ms:7.1f}ms pf={rec.prefill_tok_s:6.1f} "
                            f"dec={rec.decode_tok_s:5.1f} rss={rec.server_rss_mib or 0:.0f}MiB",
                            flush=True,
                        )
        c2_8k_wall_sec = time.perf_counter() - c2_8k_start_wall
        c2_8k_telem = collector.summarize(start_index=c2_8k_start_idx)

        c2_wall_sec = time.perf_counter() - c2_start_wall
        c2_telem = collector.summarize(start_index=c2_start_idx)
    finally:
        overall_telem = collector.stop()

    host_after = collect_system_snapshot(disk_paths=(Path("/"), Path("/Volumes/SSD480")))
    all_records = c1_records + c2_4k_records + c2_8k_records
    total_wall = c1_wall_sec + c2_wall_sec

    summary_payload: dict[str, Any] = {
        "run_id": run_id,
        "runtime_label": runtime_label,
        "model": model,
        "base_url": base_url,
        "tasks_path": str(tasks_path),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "server_pid": server_pid,
        "post_warmup_server_rss_mib": post_warmup_rss_mib,
        "extra_body": extra_body or {},
        "use_response_format": use_response_format,
        "host_before": host_before.model_dump(),
        "host_after": host_after.model_dump(),
        "overall": _summarize_phase(all_records, total_wall, overall_telem),
        "concurrency_1": _summarize_phase(c1_records, c1_wall_sec, c1_telem),
        "concurrency_2": _summarize_phase(
            c2_4k_records + c2_8k_records, c2_wall_sec, c2_telem
        ),
        "concurrency_2_4k": _summarize_phase(c2_4k_records, c2_4k_wall_sec, c2_4k_telem),
        "concurrency_2_8k": _summarize_phase(c2_8k_records, c2_8k_wall_sec, c2_8k_telem),
        "artifacts": {
            "tasks_jsonl": str(tasks_jsonl),
            "responses_jsonl": str(responses_jsonl),
            "macmon_jsonl": str(macmon_jsonl),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def aggregate_summaries(output_dir: Path) -> dict[str, Any]:
    """Aggregate all ``*_summary.json`` files in ``output_dir`` into a comparison table."""
    summaries: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("*_summary.json")):
        if path.name == "comparison_summary.json":
            continue
        summaries.append(json.loads(path.read_text(encoding="utf-8")))

    rows: list[dict[str, Any]] = []
    for s in summaries:
        c1 = s["concurrency_1"]
        c2 = s["concurrency_2"]
        ov = s["overall"]
        c1_t = c1["telemetry"]
        ov_t = ov["telemetry"]
        cat_4k = c1["by_category"].get("long_context_4k", {})
        cat_8k = c1["by_category"].get("long_context_8k", {})
        rows.append(
            {
                "runtime": s["runtime_label"],
                "model": s["model"],
                "c1_pass": f"{c1['succeeded_tasks']}/{c1['total_tasks']}",
                "c1_quality": c1["mean_quality_score"],
                "c1_tasks_per_hr": c1["successful_tasks_per_hour"],
                "c1_median_ttft_ms": c1["median_ttft_ms"],
                "c1_4k_prefill_tok_s": cat_4k.get("mean_prefill_tok_s", 0.0),
                "c1_8k_prefill_tok_s": cat_8k.get("mean_prefill_tok_s", 0.0),
                "c1_mean_decode_tok_s": c1["mean_decode_tok_s"],
                "c2_pass": f"{c2['succeeded_tasks']}/{c2['total_tasks']}",
                "c2_tasks_per_hr": c2["successful_tasks_per_hour"],
                "peak_server_rss_mib": ov["peak_server_rss_mib"],
                "peak_gpu_mem_mib": ov_t.get("peak_gpu_mem_in_use_mib"),
                "swap_delta_mib": ov_t.get("swap_delta_mib"),
                "swap_peak_delta_mib": ov_t.get("swap_peak_delta_mib"),
                "ane_mean_w": c1_t.get("ane_power", {}).get("mean_watts"),
                "ane_peak_w": ov_t.get("ane_power", {}).get("peak_watts"),
                "chip_mean_w": c1_t.get("chip_power", {}).get("mean_watts"),
                "sys_mean_w": c1_t.get("sys_power", {}).get("mean_watts"),
                "c1_chip_j_per_task": c1["chip_j_per_successful_task"],
                "c1_sys_j_per_task": c1["sys_j_per_successful_task"],
                "disk_write_mb": ov_t.get("disk_write_delta_mb"),
            }
        )

    result = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "output_dir": str(output_dir),
        "runtimes": rows,
    }
    comp_path = output_dir / "comparison_summary.json"
    comp_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 AAR multi-runtime benchmark runner")
    parser.add_argument("--runtime-label", type=str, default=None)
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", type=str, default="qwen3.5-4b")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_PHASE1_TASKS_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--c1-trials", type=int, default=2)
    parser.add_argument("--c2-trials", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--extra-body-json", type=str, default=None)
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args(argv)

    if args.aggregate:
        agg = aggregate_summaries(args.output_dir)
        print(json.dumps(agg, indent=2, ensure_ascii=False))
        return 0

    if not args.runtime_label:
        parser.error("--runtime-label is required unless --aggregate is specified")

    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    summary = run_phase1_runtime(
        runtime_label=args.runtime_label,
        base_url=args.base_url,
        model=args.model,
        tasks_path=args.tasks,
        output_dir=args.output_dir,
        server_pid=args.server_pid,
        c1_trials=args.c1_trials,
        c2_trials=args.c2_trials,
        timeout_sec=args.timeout_sec,
        extra_body=extra_body,
        use_response_format=not args.no_response_format,
    )
    c1 = summary["concurrency_1"]
    c2 = summary["concurrency_2"]
    print(
        f"[{args.runtime_label}] DONE: "
        f"C1={c1['succeeded_tasks']}/{c1['total_tasks']} "
        f"C2={c2['succeeded_tasks']}/{c2['total_tasks']} "
        f"peak_rss={summary['overall']['peak_server_rss_mib']}MiB "
        f"summary={summary['artifacts']['summary_json']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
