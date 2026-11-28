"""Phase 5 live ADR-001 Option C hybrid verification & benchmark harness.

Verifies hybrid Tier-1 local (Apple M1 16GB Kapitsa ANE ON ``qwen3.5-4b``) +
Tier-2 remote (M5 Max Tailscale peer ``qwen3-coder:30b``) end-to-end through an
isolated AAR Gateway on ``127.0.0.1:18091`` without ever stopping or modifying
the production LaunchAgent on ``127.0.0.1:18090``.

Test suites executed:
- Test A (Tier-1 Fast Local): 3 office/JSON/tool tasks routed automatically to
  ``tier1_local`` (M1 4B) with Kapitsa ANE active and tool-call schema coercion.
- Test B (Tier-2 M5 Max Escalation): exact 5 Phase 1.5 hard reasoning/coding
  tasks (``benchmarks/tasks/phase15_hard_tasks.jsonl``) auto-escalated to
  ``tier2_remote`` (M5 Max ``qwen3-coder:30b``) and graded with the exact
  Phase 1.5 deterministic grader (``verify_phase15_output``), while measuring
  M1 local RAM/swap/SSD/power via ``macmon``.
- Test C (Sleep/Unreachable Failover): isolated gateway pointed at a closed
  loopback remote port proves AAR catches remote failures and cleanly completes
  on ``tier1_local`` with HTTP 200, ``X-AAR-Fallback-Reason`` header, and
  ``/aar/status`` fallback telemetry.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import httpx

from aar.adapters.base import CompletionResponse, ToolCall
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.config import AARConfig
from aar.gateway import AARGateway, AARGatewayServer
from aar.telemetry.macmon import MacmonCollector
from aar.telemetry.metrics import collect_system_snapshot
from benchmarks.phase15_inkling_eval import (
    DEFAULT_PHASE15_HARD_TASKS_PATH,
    Phase15TaskSpec,
    load_phase15_tasks,
    verify_phase15_output,
)
from benchmarks.runner import DEFAULT_PHASE1_TASKS_PATH, verify_task_output

DEFAULT_PHASE5_OUTPUT_DIR = Path(
    "/Volumes/SSD480/aar-eval/benchmarks/phase5-option-c-m5max-20261127"
)
DEFAULT_TEST_A_TASK_IDS = (
    "p1-ja-json-meeting",
    "p1-tool-ops-triage",
    "p1-en-ja-code-edit",
)


def _append_jsonl_dict(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_openai_completion_response(
    data: dict[str, Any],
    *,
    fallback_model: str,
    wall_time_ms: float,
) -> CompletionResponse:
    """Convert an AAR Gateway OpenAI chat.completion JSON payload into CompletionResponse."""
    choices = data.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    finish_reason = str(choices[0].get("finish_reason") or "stop") if choices else "stop"
    text = message.get("content") or ""

    tool_calls: list[ToolCall] = []
    for raw_tc in message.get("tool_calls") or []:
        fn = raw_tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {"value": raw_args}
        tool_calls.append(
            ToolCall(
                id=str(raw_tc.get("id") or "call_1"),
                name=str(fn.get("name") or ""),
                arguments=parsed_args,
            )
        )

    usage = data.get("usage") or {}
    aar_meta = data.get("aar") if isinstance(data.get("aar"), dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    ttft_ms = float(aar_meta.get("ttft_ms") or wall_time_ms)
    decode_tok_s = float(aar_meta.get("decode_tok_s") or 0.0)
    if decode_tok_s <= 0.0 and completion_tokens > 0 and wall_time_ms > 0.0:
        decode_tok_s = round(completion_tokens / (wall_time_ms / 1000.0), 2)

    prefill_tok_s = (
        round(prompt_tokens / (ttft_ms / 1000.0), 2)
        if prompt_tokens > 0 and ttft_ms > 0.0
        else 0.0
    )

    return CompletionResponse(
        text=text,
        model=str(data.get("model") or fallback_model),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=round(ttft_ms, 2),
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=round(decode_tok_s, 2),
        wall_time_ms=round(wall_time_ms, 2),
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        raw_metadata={"aar": aar_meta},
    )


def build_chat_payload(
    spec: Phase15TaskSpec,
    *,
    model: str,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Build an OpenAI ``/v1/chat/completions`` request payload from a benchmark task spec."""
    messages: list[dict[str, str]] = []
    if spec.system_prompt:
        messages.append({"role": "system", "content": spec.system_prompt})
    messages.append({"role": "user", "content": spec.prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens_override or spec.max_tokens,
        "temperature": 0.0,
    }
    if spec.tools:
        payload["tools"] = spec.tools
    return payload


def _allocate_closed_loopback_port() -> int:
    """Return an unused loopback port that is immediately closed for failover testing."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _detect_live_kapitsa_pid(prod_gateway_url: str = "http://127.0.0.1:18090") -> int | None:
    """Read Kapitsa PID from production gateway status without touching it."""
    try:
        resp = httpx.get(f"{prod_gateway_url.rstrip('/')}/aar/status", timeout=3.0)
        if resp.status_code == 200:
            rm = resp.json().get("runtime_manager") or {}
            pid = rm.get("pid")
            if isinstance(pid, int) and pid > 0:
                return pid
    except Exception:
        pass
    return None


def _start_isolated_gateway(
    *,
    host: str,
    port: int,
    upstream_url: str,
    tier2_remote_url: str,
    tier2_remote_model: str,
    tier2_remote_api_key_file: Path | None,
    tier2_remote_thinking_mode: str,
    request_timeout_sec: float,
    log_path: Path,
) -> subprocess.Popen[str]:
    if port == 18090:
        raise ValueError("Refusing to spawn test gateway on production port 18090")
    if _is_port_open(host, port):
        raise RuntimeError(f"Isolated test port {host}:{port} is already in use")

    cmd = [
        sys.executable,
        "-m",
        "aar.cli",
        "serve",
        "--host",
        host,
        "--port",
        str(port),
        "--upstream",
        upstream_url,
        "--tier2-remote-url",
        tier2_remote_url,
        "--tier2-remote-model",
        tier2_remote_model,
        "--tier2-remote-thinking-mode",
        tier2_remote_thinking_mode,
        "--auto-escalate-deep-reasoning",
        "--request-timeout",
        str(request_timeout_sec),
        "--ephemeral-context",
    ]
    if tier2_remote_api_key_file is not None:
        cmd.extend(["--tier2-remote-api-key-file", str(tier2_remote_api_key_file)])

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )

    health_url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_file.close()
            tail = log_path.read_text(encoding="utf-8")[-800:]
            raise RuntimeError(
                f"Isolated test gateway exited early (rc={proc.returncode}): {tail}"
            )
        try:
            r = httpx.get(health_url, timeout=1.5)
            if r.status_code == 200:
                log_file.close()
                return proc
        except Exception:
            pass
        time.sleep(0.25)

    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    log_file.close()
    raise RuntimeError(f"Timed out waiting for isolated test gateway at {health_url}")


def _stop_isolated_gateway(proc: subprocess.Popen[str], *, host: str, port: int) -> bool:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _is_port_open(host, port):
            return True
        time.sleep(0.2)
    return not _is_port_open(host, port)


def run_test_a_tier1_local(
    *,
    gateway_url: str,
    model: str,
    tasks_path: Path,
    output_dir: Path,
    kapitsa_pid: int | None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Test A: 3 office/JSON/tool tasks routed to Tier-1 local M1 4B."""
    all_office = load_phase15_tasks(tasks_path)
    selected = [t for t in all_office if t.task_id in DEFAULT_TEST_A_TASK_IDS]
    if len(selected) != len(DEFAULT_TEST_A_TASK_IDS):
        selected = all_office[:3]

    macmon_path = output_dir / "test_a_tier1_macmon.jsonl"
    responses_path = output_dir / "test_a_tier1_responses.jsonl"
    responses_path.unlink(missing_ok=True)
    collector = MacmonCollector(
        interval_ms=500,
        server_pid=kapitsa_pid,
        raw_log_path=macmon_path,
    )
    collector.start()
    time.sleep(0.8)

    records: list[dict[str, Any]] = []
    suite_start = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_sec)) as client:
            for spec in selected:
                payload = build_chat_payload(spec, model=model)
                t0 = time.perf_counter()
                resp = client.post(
                    f"{gateway_url.rstrip('/')}/v1/chat/completions",
                    json=payload,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code != 200:
                    rec = {
                        "task_id": spec.task_id,
                        "category": spec.category,
                        "http_status": resp.status_code,
                        "passed": False,
                        "quality_score": 0.0,
                        "feedback": f"HTTP {resp.status_code}: {resp.text[:240]}",
                        "wall_time_ms": wall_ms,
                    }
                    records.append(rec)
                    _append_jsonl_dict(responses_path, rec)
                    continue

                data = resp.json()
                completion = parse_openai_completion_response(
                    data,
                    fallback_model=model,
                    wall_time_ms=wall_ms,
                )
                verdict = verify_task_output(spec, completion)
                aar_meta = data.get("aar") or {}
                routed_tier = resp.headers.get("X-AAR-Tier", aar_meta.get("tier", ""))
                thinking_hdr = resp.headers.get("X-AAR-Thinking", "")
                coerced_hdr = int(resp.headers.get("X-AAR-Coerced-Fields", "0") or 0)
                eff_tok_s = (
                    round(completion.completion_tokens / (wall_ms / 1000.0), 2)
                    if completion.completion_tokens > 0 and wall_ms > 0
                    else 0.0
                )

                rec = {
                    "task_id": spec.task_id,
                    "category": spec.category,
                    "http_status": resp.status_code,
                    "routed_tier": routed_tier,
                    "model_used": completion.model,
                    "task_kind": aar_meta.get("task_kind"),
                    "enable_thinking": aar_meta.get("enable_thinking"),
                    "thinking_header": thinking_hdr,
                    "coerced_fields_count": coerced_hdr,
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "ttft_ms": completion.ttft_ms,
                    "decode_tok_s": completion.decode_tok_s,
                    "effective_tok_s": eff_tok_s,
                    "wall_time_ms": wall_ms,
                    "passed": verdict.passed,
                    "quality_score": verdict.score,
                    "feedback": verdict.feedback,
                    "response_text": completion.text,
                    "tool_calls": [tc.model_dump() for tc in completion.tool_calls],
                }
                records.append(rec)
                _append_jsonl_dict(responses_path, rec)
    finally:
        time.sleep(0.5)
        macmon_summary = collector.stop()

    total_wall_sec = round(time.perf_counter() - suite_start, 2)
    passed_count = sum(1 for r in records if r.get("passed"))
    tier1_routed_count = sum(1 for r in records if r.get("routed_tier") == "tier1_local")
    return {
        "suite": "test_a_tier1_local",
        "total_tasks": len(records),
        "passed_tasks": passed_count,
        "pass_rate": round(passed_count / len(records), 4) if records else 0.0,
        "tier1_routed_count": tier1_routed_count,
        "all_routed_tier1_local": tier1_routed_count == len(records),
        "mean_quality_score": round(mean([float(r["quality_score"]) for r in records]), 4)
        if records
        else 0.0,
        "total_wall_sec": total_wall_sec,
        "median_wall_ms": round(median([float(r["wall_time_ms"]) for r in records]), 2)
        if records
        else 0.0,
        "median_ttft_ms": round(
            median([float(r.get("ttft_ms", r["wall_time_ms"])) for r in records]), 2
        )
        if records
        else 0.0,
        "mean_decode_tok_s": round(
            mean([float(r.get("decode_tok_s", 0.0)) for r in records]), 2
        )
        if records
        else 0.0,
        "macmon": macmon_summary.model_dump(),
        "tasks": records,
    }


def run_test_b_tier2_remote_hard_tasks(
    *,
    gateway_url: str,
    request_model: str,
    tasks_path: Path,
    output_dir: Path,
    kapitsa_pid: int | None,
    timeout_sec: float = 180.0,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Test B: exact 5 Phase 1.5 hard tasks auto-escalated to Tier-2 remote M5 Max."""
    hard_tasks = load_phase15_tasks(tasks_path)
    macmon_path = output_dir / "test_b_tier2_m5max_macmon.jsonl"
    responses_path = output_dir / "test_b_tier2_m5max_responses.jsonl"
    responses_path.unlink(missing_ok=True)

    collector = MacmonCollector(
        interval_ms=500,
        server_pid=kapitsa_pid,
        raw_log_path=macmon_path,
    )
    collector.start()
    time.sleep(0.8)

    records: list[dict[str, Any]] = []
    suite_start = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_sec)) as client:
            for spec in hard_tasks:
                payload = build_chat_payload(
                    spec,
                    model=request_model,
                    max_tokens_override=max_tokens_override,
                )
                # Let AAR CapabilityRouter auto-escalate via category + prompt (no forced tier)
                headers = {"X-AAR-Category": spec.category}
                t0 = time.perf_counter()
                resp = client.post(
                    f"{gateway_url.rstrip('/')}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                if resp.status_code != 200:
                    rec = {
                        "task_id": spec.task_id,
                        "category": spec.category,
                        "http_status": resp.status_code,
                        "passed": False,
                        "quality_score": 0.0,
                        "feedback": f"HTTP {resp.status_code}: {resp.text[:240]}",
                        "wall_time_ms": wall_ms,
                    }
                    records.append(rec)
                    _append_jsonl_dict(responses_path, rec)
                    continue

                data = resp.json()
                completion = parse_openai_completion_response(
                    data,
                    fallback_model=request_model,
                    wall_time_ms=wall_ms,
                )
                verdict = verify_phase15_output(spec, completion)
                aar_meta = data.get("aar") or {}
                routed_tier = resp.headers.get("X-AAR-Tier", aar_meta.get("tier", ""))
                eff_tok_s = (
                    round(completion.completion_tokens / (wall_ms / 1000.0), 2)
                    if completion.completion_tokens > 0 and wall_ms > 0
                    else 0.0
                )

                rec = {
                    "task_id": spec.task_id,
                    "category": spec.category,
                    "http_status": resp.status_code,
                    "routed_tier": routed_tier,
                    "model_used": completion.model,
                    "task_kind": aar_meta.get("task_kind"),
                    "enable_thinking": aar_meta.get("enable_thinking"),
                    "fallback_from": aar_meta.get("fallback_from"),
                    "fallback_reason": resp.headers.get("X-AAR-Fallback-Reason"),
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "ttft_ms": completion.ttft_ms,
                    "decode_tok_s": completion.decode_tok_s,
                    "effective_tok_s": eff_tok_s,
                    "wall_time_ms": wall_ms,
                    "passed": verdict.passed,
                    "quality_score": verdict.score,
                    "feedback": verdict.feedback,
                    "response_text": completion.text,
                }
                records.append(rec)
                _append_jsonl_dict(responses_path, rec)
    finally:
        time.sleep(0.5)
        macmon_summary = collector.stop()

    total_wall_sec = round(time.perf_counter() - suite_start, 2)
    passed_count = sum(1 for r in records if r.get("passed"))
    remote_routed_count = sum(1 for r in records if r.get("routed_tier") == "tier2_remote")
    tasks_per_hour = (
        round((passed_count / total_wall_sec) * 3600.0, 2) if total_wall_sec > 0 else 0.0
    )

    return {
        "suite": "test_b_tier2_m5max_hard_tasks",
        "total_tasks": len(records),
        "passed_tasks": passed_count,
        "pass_rate": round(passed_count / len(records), 4) if records else 0.0,
        "tier2_remote_routed_count": remote_routed_count,
        "all_routed_tier2_remote": remote_routed_count == len(records),
        "mean_quality_score": round(mean([float(r["quality_score"]) for r in records]), 4)
        if records
        else 0.0,
        "total_wall_sec": total_wall_sec,
        "successful_tasks_per_hour": tasks_per_hour,
        "median_wall_ms": round(median([float(r["wall_time_ms"]) for r in records]), 2)
        if records
        else 0.0,
        "mean_effective_tok_s": round(
            mean([float(r.get("effective_tok_s", 0.0)) for r in records]), 2
        )
        if records
        else 0.0,
        "macmon": macmon_summary.model_dump(),
        "tasks": records,
    }


def run_test_c_sleep_failover(
    *,
    tier1_upstream_url: str,
    tier1_model: str,
    output_dir: Path,
    closed_remote_port: int | None = None,
) -> dict[str, Any]:
    """Test C: unreachable/sleeping remote peer gracefully falls back to Tier-1 local."""
    dead_port = closed_remote_port or _allocate_closed_loopback_port()
    dead_remote_url = f"http://127.0.0.1:{dead_port}/v1"

    cfg = AARConfig(
        adapter_base_url=tier1_upstream_url,
        tier1_model=tier1_model,
        default_model=tier1_model,
        tier2_remote_base_url=dead_remote_url,
        tier2_remote_model="qwen3-coder:30b",
        tier2_remote_thinking_mode="none",
        tier2_remote_connect_timeout_sec=2.0,
        auto_escalate_deep_reasoning=True,
        request_timeout_sec=60.0,
        max_retries=0,
    )
    local_adapter = OpenAICompatAdapter(
        base_url=tier1_upstream_url,
        timeout_sec=60.0,
        max_retries=1,
        coerce_tool_args=True,
    )
    dead_remote_adapter = OpenAICompatAdapter(
        base_url=dead_remote_url,
        timeout_sec=5.0,
        connect_timeout_sec=2.0,
        max_retries=0,
        allow_non_loopback=True,
        coerce_tool_args=True,
    )
    gateway = AARGateway(
        adapter=local_adapter,
        config=cfg,
        tier2_remote_adapter=dead_remote_adapter,
    )

    cases = [
        {
            "case_id": "failover-explicit-tier2-remote",
            "headers": {"X-AAR-Tier": "tier2_remote", "X-AAR-Thinking": "false"},
            "messages": [
                {
                    "role": "user",
                    "content": "Respond with exactly FAILOVER_OK_EXPLICIT.",
                }
            ],
        },
        {
            "case_id": "failover-auto-escalate-deep-reasoning",
            "headers": {"X-AAR-Thinking": "false"},
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Perform a concise root cause analysis of a mutex deadlock in 2 sentences."
                    ),
                }
            ],
        },
    ]

    results: list[dict[str, Any]] = []
    status_snapshot: dict[str, Any] = {}
    responses_path = output_dir / "test_c_failover_responses.jsonl"
    responses_path.unlink(missing_ok=True)

    with (
        AARGatewayServer(gateway, host="127.0.0.1", port=0) as srv,
        httpx.Client(timeout=httpx.Timeout(60.0)) as client,
    ):
        for case in cases:
            t0 = time.perf_counter()
            resp = client.post(
                f"{srv.base_url}/v1/chat/completions",
                headers=case["headers"],
                json={
                    "model": tier1_model,
                    "messages": case["messages"],
                    "max_tokens": 128,
                    "temperature": 0.0,
                },
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            data = resp.json() if resp.status_code == 200 else {"raw": resp.text[:240]}
            aar_meta = data.get("aar") if isinstance(data, dict) else {}
            choices = data.get("choices") if isinstance(data, dict) else []
            content = (
                choices[0].get("message", {}).get("content", "")
                if isinstance(choices, list) and choices
                else ""
            )
            fb_reason = resp.headers.get("X-AAR-Fallback-Reason", "")
            fb_from = resp.headers.get("X-AAR-Fallback-From", "")
            routed_tier = resp.headers.get("X-AAR-Tier", "")
            passed = (
                resp.status_code == 200
                and routed_tier == "tier1_local"
                and fb_from == "tier2_remote"
                and bool(fb_reason)
                and bool(content.strip())
            )
            rec = {
                "case_id": case["case_id"],
                "http_status": resp.status_code,
                "routed_tier": routed_tier,
                "fallback_from": fb_from,
                "fallback_reason": fb_reason,
                "model_used": data.get("model") if isinstance(data, dict) else None,
                "wall_time_ms": wall_ms,
                "passed": passed,
                "aar": aar_meta,
                "response_text": content,
            }
            results.append(rec)
            _append_jsonl_dict(responses_path, rec)

        status_resp = client.get(f"{srv.base_url}/aar/status")
        status_snapshot = status_resp.json() if status_resp.status_code == 200 else {}

    routing_stats = status_snapshot.get("routing") or {}
    fb_count = int(routing_stats.get("remote_fallback_count") or 0)
    last_err = routing_stats.get("last_remote_error")
    all_passed = (
        all(r["passed"] for r in results)
        and fb_count == len(cases)
        and bool(last_err)
    )

    return {
        "suite": "test_c_sleep_failover",
        "dead_remote_url": dead_remote_url,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "all_passed": all_passed,
        "remote_fallback_count": fb_count,
        "last_remote_error": last_err,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5 Live ADR-001 Option C Hybrid Verification & Benchmark"
    )
    parser.add_argument("--gateway-host", type=str, default="127.0.0.1")
    parser.add_argument("--gateway-port", type=int, default=18091)
    parser.add_argument("--upstream", type=str, default="http://127.0.0.1:18080/v1")
    parser.add_argument("--tier1-model", type=str, default="qwen3.5-4b")
    parser.add_argument(
        "--tier2-remote-url",
        type=str,
        default="http://100.64.0.10:11434/v1",
    )
    parser.add_argument("--tier2-remote-model", type=str, default="qwen3-coder:30b")
    parser.add_argument("--tier2-remote-api-key-file", type=Path, default=None)
    parser.add_argument(
        "--tier2-remote-thinking-mode",
        choices=["none", "chat_template_kwargs"],
        default="none",
    )
    parser.add_argument("--spawn-isolated-gateway", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens-hard", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE5_OUTPUT_DIR)
    args = parser.parse_args(argv)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    gateway_url = f"http://{args.gateway_host}:{args.gateway_port}"

    kapitsa_pid = _detect_live_kapitsa_pid()
    pre_snapshot = collect_system_snapshot(disk_paths=(Path("/"), Path("/Volumes/SSD480/aar-eval")))
    proc: subprocess.Popen[str] | None = None
    gateway_status_after: dict[str, Any] = {}
    port_freed: bool | None = None

    try:
        if args.spawn_isolated_gateway:
            print(
                f"=== Starting isolated Option C test gateway on {gateway_url} "
                f"(tier1={args.upstream}, tier2={args.tier2_remote_url} "
                f"[{args.tier2_remote_model}]) ===",
                flush=True,
            )
            proc = _start_isolated_gateway(
                host=args.gateway_host,
                port=args.gateway_port,
                upstream_url=args.upstream,
                tier2_remote_url=args.tier2_remote_url,
                tier2_remote_model=args.tier2_remote_model,
                tier2_remote_api_key_file=args.tier2_remote_api_key_file,
                tier2_remote_thinking_mode=args.tier2_remote_thinking_mode,
                request_timeout_sec=args.request_timeout,
                log_path=output_dir / "isolated_gateway_18091.log",
            )

        print("=== [Test A] Tier-1 Fast Local (3 office/JSON/tool tasks) ===", flush=True)
        test_a = run_test_a_tier1_local(
            gateway_url=gateway_url,
            model=args.tier1_model,
            tasks_path=DEFAULT_PHASE1_TASKS_PATH,
            output_dir=output_dir,
            kapitsa_pid=kapitsa_pid,
            timeout_sec=args.request_timeout,
        )
        print(
            f"  Test A: {test_a['passed_tasks']}/{test_a['total_tasks']} passed "
            f"(tier1_routed={test_a['tier1_routed_count']}/{test_a['total_tasks']}, "
            f"wall={test_a['total_wall_sec']}s, median_wall={test_a['median_wall_ms']}ms)",
            flush=True,
        )

        print(
            "=== [Test B] Tier-2 M5 Max Auto-Escalation (5 Phase 1.5 hard tasks) ===",
            flush=True,
        )
        test_b = run_test_b_tier2_remote_hard_tasks(
            gateway_url=gateway_url,
            request_model=args.tier1_model,
            tasks_path=DEFAULT_PHASE15_HARD_TASKS_PATH,
            output_dir=output_dir,
            kapitsa_pid=kapitsa_pid,
            timeout_sec=args.request_timeout,
            max_tokens_override=args.max_tokens_hard,
        )
        print(
            f"  Test B: {test_b['passed_tasks']}/{test_b['total_tasks']} passed "
            f"(tier2_remote_routed={test_b['tier2_remote_routed_count']}/{test_b['total_tasks']}, "
            f"wall={test_b['total_wall_sec']}s, mean_eff_tok_s={test_b['mean_effective_tok_s']})",
            flush=True,
        )
        for t in test_b["tasks"]:
            print(
                f"    - {t['task_id']}: passed={t['passed']} score={t['quality_score']} "
                f"tier={t.get('routed_tier')} model={t.get('model_used')} "
                f"wall={t['wall_time_ms']}ms tok={t.get('completion_tokens')} "
                f"eff_tok_s={t.get('effective_tok_s')} | {t['feedback'][:100]}",
                flush=True,
            )

        status_resp = httpx.get(f"{gateway_url}/aar/status", timeout=5.0)
        if status_resp.status_code == 200:
            gateway_status_after = status_resp.json()

        print("=== [Test C] Sleep/Unreachable Remote Failover to Tier-1 Local ===", flush=True)
        test_c = run_test_c_sleep_failover(
            tier1_upstream_url=args.upstream,
            tier1_model=args.tier1_model,
            output_dir=output_dir,
        )
        print(
            f"  Test C: {test_c['passed_cases']}/{test_c['total_cases']} passed "
            f"(remote_fallback_count={test_c['remote_fallback_count']}, "
            f"last_remote_error={test_c['last_remote_error']})",
            flush=True,
        )
    finally:
        if proc is not None:
            port_freed = _stop_isolated_gateway(
                proc,
                host=args.gateway_host,
                port=args.gateway_port,
            )
            print(
                f"=== Stopped isolated gateway {args.gateway_host}:{args.gateway_port} "
                f"(port_freed={port_freed}) ===",
                flush=True,
            )

    post_snapshot = collect_system_snapshot(
        disk_paths=(Path("/"), Path("/Volumes/SSD480/aar-eval"))
    )
    prod_health_ok = False
    try:
        prod_r = httpx.get("http://127.0.0.1:18090/health", timeout=3.0)
        prod_health_ok = prod_r.status_code == 200
    except Exception:
        prod_health_ok = False

    summary = {
        "phase": "phase5_option_c_m5max_hybrid",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gateway_url": gateway_url,
        "tier1_upstream": args.upstream,
        "tier1_model": args.tier1_model,
        "tier2_remote_url": args.tier2_remote_url,
        "tier2_remote_model": args.tier2_remote_model,
        "kapitsa_pid": kapitsa_pid,
        "isolated_port_freed": port_freed,
        "production_18090_healthy": prod_health_ok,
        "pre_snapshot": pre_snapshot.model_dump(),
        "post_snapshot": post_snapshot.model_dump(),
        "gateway_status_after_ab": gateway_status_after,
        "test_a": test_a,
        "test_b": test_b,
        "test_c": test_c,
    }
    summary_path = output_dir / "phase5_option_c_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved Phase 5 summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
