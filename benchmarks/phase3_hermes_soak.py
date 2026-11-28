"""Phase 3 live Hermes real-demand & soak benchmark for AAR on Apple M1 16GB.

Executes a 4-stage live benchmark through the real ``hermes`` CLI (profile
``aar-local``) -> AAR Gateway (``127.0.0.1:18090``) -> Kapitsa ANE ON
(``127.0.0.1:18080``) with continuous ``macmon`` hardware telemetry:

- Stage 1 (Prompt & Toolset Probe): default 19-toolset vs ``-t terminal,file``
  vs ``-t file`` vs ``-t file --ignore-rules`` vs minimal no-tool baseline.
- Stage 2 (Real Hermes Functional Suite): Japanese office Q&A/summarization,
  Japanese structured JSON extraction, real Hermes tool-calling loop, and
  3-turn ``--continue`` session continuity.
- Stage 3 (Concurrent Burst Demand): simultaneous C2 (2x) and C3 (3x) real
  Hermes requests hitting AAR's ``max_concurrency=1`` scheduler queue.
- Stage 4 (Sustained Soak Wave): 10 back-to-back mixed Hermes & gateway
  requests (including tool calls, multi-turn, and boolean tool coercion).

All raw JSONL records, ``macmon`` samples, and ``/aar/status`` snapshots are
saved under ``/Volumes/SSD480/aar-eval/benchmarks/phase3-hermes-soak-20261126/``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import httpx

from aar.telemetry.macmon import MacmonCollector, MacmonTelemetrySummary
from aar.telemetry.metrics import collect_system_snapshot


def _extract_json_str(raw_text: str) -> str:
    """Extract JSON payload from plain text or fenced markdown code blocks."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

DEFAULT_GATEWAY_URL = "http://127.0.0.1:18090"
DEFAULT_PROFILE = "aar-local"
DEFAULT_OUTPUT_DIR = Path(
    "/Volumes/SSD480/aar-eval/benchmarks/phase3-hermes-soak-20261126"
)
DEFAULT_HERMES_WORKSPACE_DIR = (
    Path.home() / ".hermes" / "profiles" / "aar-local" / "workspace"
)


def parse_hermes_stream_json(raw_stdout: str) -> dict[str, Any]:
    """Parse newline-delimited JSON events emitted by ``hermes chat --format stream-json``."""
    events: list[dict[str, Any]] = []
    tool_uses: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    result_event: dict[str, Any] | None = None
    text_parts: list[str] = []
    session_id: str | None = None

    for line in raw_stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Session:") and not session_id:
            session_id = stripped.split(":", 1)[1].strip()
            continue
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        events.append(obj)
        etype = obj.get("type")
        if etype == "tool_use":
            tool_uses.append(obj)
        elif etype == "tool_result":
            tool_results.append(obj)
        elif etype == "text" and isinstance(obj.get("text"), str):
            text_parts.append(obj["text"])
        elif etype == "result":
            result_event = obj
            if isinstance(obj.get("session_id"), str) and obj["session_id"]:
                session_id = obj["session_id"]

    final_text = ""
    tokens: dict[str, Any] = {}
    duration_ms: float | None = None
    exit_code: int | None = None
    error_text: str | None = None
    if result_event is not None:
        final_text = str(result_event.get("text") or "")
        tokens = dict(result_event.get("tokens") or {})
        raw_dur = result_event.get("duration_ms")
        duration_ms = float(raw_dur) if raw_dur is not None else None
        raw_ec = result_event.get("exit_code")
        exit_code = int(raw_ec) if raw_ec is not None else None
        raw_err = result_event.get("error")
        error_text = str(raw_err) if raw_err else None
    elif text_parts:
        final_text = "".join(text_parts).strip()

    return {
        "session_id": session_id,
        "text": final_text,
        "tokens": tokens,
        "duration_ms": duration_ms,
        "exit_code": exit_code,
        "error": error_text,
        "tool_uses": tool_uses,
        "tool_results": tool_results,
        "event_count": len(events),
    }


def verify_japanese_office_qa(text: str) -> tuple[bool, list[str]]:
    """Verify Stage 2.1 Japanese office summary includes required facts and Japanese prose."""
    reasons: list[str] = []
    has_ja = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    if not has_ja:
        reasons.append("missing Japanese text")
    for token in ("AAR-2026", "6", "12/15"):
        if token.lower() not in text.lower() and token.replace("/", "月") not in text:
            reasons.append(f"missing fact: {token}")
    if "佐藤" not in text:
        reasons.append("missing owner: 佐藤")
    return len(reasons) == 0, reasons


def verify_japanese_json_extraction(text: str) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Verify Stage 2.2 strict Japanese JSON extraction output."""
    reasons: list[str] = []
    extracted = _extract_json_str(text)
    try:
        parsed = json.loads(extracted)
    except json.JSONDecodeError as exc:
        return False, [f"invalid JSON: {exc}"], None
    if not isinstance(parsed, dict):
        return False, ["JSON root is not an object"], None

    for key in ("project", "owner", "budget_gib", "deadline", "risks"):
        if key not in parsed:
            reasons.append(f"missing key: {key}")

    if "佐藤" not in str(parsed.get("owner", "")):
        reasons.append(f"owner mismatch: {parsed.get('owner')!r}")
    budget_val = parsed.get("budget_gib")
    if not isinstance(budget_val, (int, float)) or abs(float(budget_val) - 6.0) > 0.01:
        reasons.append(f"budget_gib mismatch: {budget_val!r}")
    deadline_str = str(parsed.get("deadline", ""))
    if "12-15" not in deadline_str and "12/15" not in deadline_str:
        reasons.append(f"deadline mismatch: {deadline_str!r}")
    if not isinstance(parsed.get("risks"), list) or len(parsed["risks"]) == 0:
        reasons.append("risks must be a non-empty list")

    return len(reasons) == 0, reasons, parsed


def verify_tool_loop(parsed: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify Stage 2.3 real Hermes read_file tool-calling loop executed cleanly."""
    reasons: list[str] = []
    if not parsed["tool_uses"]:
        reasons.append("no tool_use emitted")
    else:
        names = [str(tu.get("name", "")) for tu in parsed["tool_uses"]]
        if "read_file" not in names:
            reasons.append(f"expected read_file tool, got {names}")
    if not parsed["tool_results"]:
        reasons.append("no tool_result returned")
    elif any(bool(tr.get("is_error")) for tr in parsed["tool_results"]):
        reasons.append("tool_result reported is_error=true")

    text = parsed["text"]
    for fact in ("INC-2026-8841", "Tanaka", "MITIGATED"):
        if fact.lower() not in text.lower():
            reasons.append(f"missing file fact in final reply: {fact}")
    return len(reasons) == 0, reasons


def verify_multiturn_recall(text: str) -> tuple[bool, list[str]]:
    """Verify Stage 2.4 3-turn session continuity recall."""
    reasons: list[str] = []
    for fact in ("ALPHA-77", "4.2", "鈴木", "2026-12-20"):
        alt = fact.replace("2026-12-20", "12月20日")
        if fact.lower() not in text.lower() and alt not in text:
            reasons.append(f"missing recalled fact: {fact}")
    return len(reasons) == 0, reasons


def fetch_gateway_status(gateway_url: str) -> dict[str, Any]:
    resp = httpx.get(f"{gateway_url.rstrip('/')}/aar/status", timeout=10.0)
    resp.raise_for_status()
    return dict(resp.json())


def run_hermes_query(
    *,
    profile: str,
    prompt: str,
    toolsets: str | None = None,
    ignore_rules: bool = False,
    continue_session: str | None = None,
    create_if_missing: bool = False,
    yolo: bool = False,
    timeout_sec: float = 200.0,
) -> dict[str, Any]:
    """Execute one real ``hermes -p <profile> chat --format stream-json -Q`` invocation."""
    cmd = ["hermes", "-p", profile, "chat", "--format", "stream-json", "-Q"]
    if toolsets:
        cmd.extend(["-t", toolsets])
    if ignore_rules:
        cmd.append("--ignore-rules")
    if continue_session:
        cmd.extend(["-c", continue_session])
        if create_if_missing:
            cmd.append("--create-if-missing")
    if yolo:
        cmd.append("--yolo")
    cmd.extend(["-q", prompt])

    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -1
        stdout = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else str(exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else str(exc.stderr or "")
        )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    parsed = parse_hermes_stream_json(stdout)
    ok = (
        not timed_out
        and rc == 0
        and parsed["exit_code"] in (None, 0)
        and not parsed["error"]
        and bool(parsed["text"].strip())
    )
    return {
        "cmd": cmd,
        "returncode": rc,
        "timed_out": timed_out,
        "wall_ms": wall_ms,
        "ok": ok,
        "parsed": parsed,
        "stderr_preview": stderr.strip()[:300],
    }


def run_direct_gateway_request(
    gateway_url: str,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Send a direct OpenAI-compatible request to AAR Gateway."""
    payload: dict[str, Any] = {
        "model": "qwen3.5-4b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools is not None:
        payload["tools"] = tools

    t0 = time.perf_counter()
    try:
        resp = httpx.post(
            f"{gateway_url.rstrip('/')}/v1/chat/completions",
            json=payload,
            timeout=httpx.Timeout(timeout_sec),
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "wall_ms": wall_ms,
                "error": resp.text[:300],
            }
        data = resp.json()
        return {
            "ok": True,
            "status_code": 200,
            "wall_ms": wall_ms,
            "data": data,
            "headers": dict(resp.headers),
        }
    except httpx.HTTPError as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status_code": 0,
            "wall_ms": wall_ms,
            "error": str(exc),
        }


def prepare_workspace_fixtures(workspace_dir: Path) -> Path:
    """Create tiny deterministic fixture files inside the isolated aar-local workspace."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    ops_file = workspace_dir / "ops_status.txt"
    ops_file.write_text(
        "\n".join(
            [
                "INCIDENT_ID: INC-2026-8841",
                "OWNER: Tanaka",
                "BUDGET_GIB: 6",
                "STATUS: MITIGATED",
                "NOTES: Kapitsa ANE ON stayed under 4.2 GiB with zero swap growth.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return ops_file


def _macmon_slice_dict(summary: MacmonTelemetrySummary, succeeded: int) -> dict[str, Any]:
    d = summary.model_dump()
    d["chip_j_per_success"] = summary.joules_per_successful_task(succeeded, rail="chip")
    d["sys_j_per_success"] = summary.joules_per_successful_task(succeeded, rail="sys")
    return d


def run_phase3_soak(
    *,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = DEFAULT_PROFILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    workspace_dir: Path = DEFAULT_HERMES_WORKSPACE_DIR,
) -> dict[str, Any]:
    """Execute full Phase 3 Stages 1-4 live soak test and persist all artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"phase3-hermes-soak-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    records_jsonl = output_dir / f"{run_id}_records.jsonl"
    macmon_jsonl = output_dir / f"{run_id}_macmon.jsonl"
    summary_json = output_dir / f"{run_id}_summary.json"

    ops_file = prepare_workspace_fixtures(workspace_dir)

    # Verify gateway health and discover Kapitsa PID for ri_phys_footprint tracking
    health = httpx.get(f"{gateway_url.rstrip('/')}/health", timeout=5.0)
    health.raise_for_status()
    status_before = fetch_gateway_status(gateway_url)
    kapitsa_pid = (status_before.get("runtime_manager") or {}).get("pid")
    host_before = collect_system_snapshot(
        disk_paths=(Path("/"), Path("/Volumes/SSD480/aar-eval"))
    )

    (output_dir / f"{run_id}_status_before.json").write_text(
        json.dumps(status_before, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    collector = MacmonCollector(
        interval_ms=500,
        server_pid=int(kapitsa_pid) if kapitsa_pid else None,
        raw_log_path=macmon_jsonl,
    )
    collector.start()
    time.sleep(1.2)  # Capture clean baseline samples

    results: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gateway_url": gateway_url,
        "profile": profile,
        "kapitsa_pid": kapitsa_pid,
        "host_before": host_before.model_dump(),
        "status_before": status_before,
        "stages": {},
    }

    try:
        # =====================================================================
        # STAGE 1: Prompt & Toolset Probe
        # =====================================================================
        print("=== [Stage 1/4] Prompt & Toolset Probe ===", flush=True)
        s1_start_idx = collector.sample_count()
        s1_records: list[dict[str, Any]] = []

        probe_cases = [
            ("default_19tools", None, False),
            ("terminal_file_8tools", "terminal,file", False),
            ("file_4tools", "file", False),
            ("file_4tools_ignore_rules", "file", True),
        ]
        for label, toolsets, ignore_rules in probe_cases:
            before_st = fetch_gateway_status(gateway_url)
            res = run_hermes_query(
                profile=profile,
                prompt="Reply with the single word OK only.",
                toolsets=toolsets,
                ignore_rules=ignore_rules,
                timeout_sec=200.0,
            )
            after_st = fetch_gateway_status(gateway_url)
            lt = after_st.get("latest_telemetry") or {}
            req_delta = after_st["requests"]["total"] - before_st["requests"]["total"]
            rec = {
                "stage": "stage1_probe",
                "case": label,
                "toolsets": toolsets or "default (19 tools)",
                "ignore_rules": ignore_rules,
                "passed": bool(res["ok"]),
                "returncode": res["returncode"],
                "timed_out": res["timed_out"],
                "wall_ms": res["wall_ms"],
                "hermes_duration_ms": res["parsed"]["duration_ms"],
                "gateway_requests_delta": req_delta,
                "prompt_tokens": lt.get("prompt_tokens"),
                "completion_tokens": lt.get("completion_tokens"),
                "ttft_ms": lt.get("ttft_ms"),
                "prefill_tok_s": lt.get("prefill_tok_s"),
                "decode_tok_s": lt.get("decode_tok_s"),
                "gateway_wall_ms": lt.get("wall_time_ms"),
                "output_preview": res["parsed"]["text"].strip()[:120],
                "error": res["parsed"]["error"] or res["stderr_preview"],
            }
            s1_records.append(rec)
            _append_jsonl(records_jsonl, rec)
            print(
                f"  [S1] {label}: ok={rec['passed']} prompt_tok={rec['prompt_tokens']} "
                f"ttft={rec['ttft_ms']}ms wall={rec['wall_ms']}ms",
                flush=True,
            )

        # Direct minimal no-tool baseline via gateway
        direct_res = run_direct_gateway_request(
            gateway_url,
            messages=[
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Reply with the single word OK only."},
            ],
            max_tokens=32,
        )
        after_direct = fetch_gateway_status(gateway_url)
        lt_d = after_direct.get("latest_telemetry") or {}
        rec_direct = {
            "stage": "stage1_probe",
            "case": "gateway_minimal_0tools",
            "toolsets": "none (direct gateway)",
            "ignore_rules": True,
            "passed": bool(direct_res["ok"]),
            "returncode": 0 if direct_res["ok"] else 1,
            "timed_out": False,
            "wall_ms": direct_res["wall_ms"],
            "hermes_duration_ms": None,
            "gateway_requests_delta": 1 if direct_res["ok"] else 0,
            "prompt_tokens": lt_d.get("prompt_tokens"),
            "completion_tokens": lt_d.get("completion_tokens"),
            "ttft_ms": lt_d.get("ttft_ms"),
            "prefill_tok_s": lt_d.get("prefill_tok_s"),
            "decode_tok_s": lt_d.get("decode_tok_s"),
            "gateway_wall_ms": lt_d.get("wall_time_ms"),
            "output_preview": (
                direct_res["data"]["choices"][0]["message"]["content"].strip()[:120]
                if direct_res["ok"]
                else ""
            ),
            "error": direct_res.get("error", ""),
        }
        s1_records.append(rec_direct)
        _append_jsonl(records_jsonl, rec_direct)
        print(
            f"  [S1] gateway_minimal_0tools: ok={rec_direct['passed']} "
            f"prompt_tok={rec_direct['prompt_tokens']} ttft={rec_direct['ttft_ms']}ms "
            f"wall={rec_direct['wall_ms']}ms",
            flush=True,
        )

        s1_macmon = collector.summarize(start_index=s1_start_idx)
        s1_passed = sum(1 for r in s1_records if r["passed"])
        results["stages"]["stage1_probe"] = {
            "passed": s1_passed,
            "total": len(s1_records),
            "records": s1_records,
            "macmon": _macmon_slice_dict(s1_macmon, s1_passed),
        }

        # =====================================================================
        # STAGE 2: Real Hermes Functional Suite
        # =====================================================================
        print("=== [Stage 2/4] Real Hermes Functional Suite ===", flush=True)
        s2_start_idx = collector.sample_count()
        s2_records: list[dict[str, Any]] = []

        # 2.1 Japanese office Q&A & summarization
        qa_prompt = (
            "以下の社内メモを日本語の箇条書き3点以内で要約し、"
            "プロジェクト名・担当者・メモリ上限・期限を必ず含めてください。"
            "ツールは使わずに回答してください。\n\n"
            "【社内メモ】プロジェクト AAR-2026"
            "（Apple M1 16GB ローカルAI基盤）は担当の佐藤が主導している。"
            "メモリ上限は 6 GiB、スワップ増分ゼロを維持しつつ、"
            "12/15 までにオフィス実運用へ移行する予定。"
        )
        r_qa = run_hermes_query(profile=profile, prompt=qa_prompt, toolsets="file")
        qa_ok, qa_reasons = verify_japanese_office_qa(r_qa["parsed"]["text"])
        st_qa = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
        rec_qa = {
            "stage": "stage2_functional",
            "case": "s2_ja_office_qa",
            "passed": bool(r_qa["ok"] and qa_ok),
            "verify_reasons": qa_reasons,
            "wall_ms": r_qa["wall_ms"],
            "hermes_duration_ms": r_qa["parsed"]["duration_ms"],
            "prompt_tokens": st_qa.get("prompt_tokens"),
            "completion_tokens": st_qa.get("completion_tokens"),
            "ttft_ms": st_qa.get("ttft_ms"),
            "decode_tok_s": st_qa.get("decode_tok_s"),
            "output_preview": r_qa["parsed"]["text"].strip()[:240],
        }
        s2_records.append(rec_qa)
        _append_jsonl(records_jsonl, rec_qa)
        print(
            f"  [S2.1] ja_office_qa: ok={rec_qa['passed']} wall={rec_qa['wall_ms']}ms",
            flush=True,
        )

        # 2.2 Japanese structured JSON extraction
        json_prompt = (
            "以下の議事録から JSON オブジェクトのみを出力してください"
            "（説明文・ツール呼び出し不要）。\n"
            "必須キー: project (string), owner (string), budget_gib (number), "
            "deadline (string YYYY-MM-DD), risks (string array)。\n\n"
            "【議事録】AAR-2026 の本番展開について、"
            "担当の佐藤が 2026-12-15 までに導入を完了する。"
            "メモリ予算は 6 GiB。主なリスクは「外部SSD未マウント時の起動失敗」と"
            "「同時リクエスト時のキュー待ち増加」の2点。"
        )
        r_json = run_hermes_query(profile=profile, prompt=json_prompt, toolsets="file")
        json_ok, json_reasons, parsed_json = verify_japanese_json_extraction(
            r_json["parsed"]["text"]
        )
        st_json = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
        rec_json = {
            "stage": "stage2_functional",
            "case": "s2_ja_json_extract",
            "passed": bool(r_json["ok"] and json_ok),
            "verify_reasons": json_reasons,
            "parsed_json": parsed_json,
            "wall_ms": r_json["wall_ms"],
            "hermes_duration_ms": r_json["parsed"]["duration_ms"],
            "prompt_tokens": st_json.get("prompt_tokens"),
            "completion_tokens": st_json.get("completion_tokens"),
            "ttft_ms": st_json.get("ttft_ms"),
            "decode_tok_s": st_json.get("decode_tok_s"),
            "output_preview": r_json["parsed"]["text"].strip()[:240],
        }
        s2_records.append(rec_json)
        _append_jsonl(records_jsonl, rec_json)
        print(
            f"  [S2.2] ja_json_extract: ok={rec_json['passed']} reasons={json_reasons} "
            f"wall={rec_json['wall_ms']}ms",
            flush=True,
        )

        # 2.3 Real Hermes tool-calling loop (read_file on isolated workspace fixture)
        tool_prompt = (
            f"read_file ツールを使って {ops_file} を読み取り、"
            "記載されている INCIDENT_ID・OWNER・STATUS を日本語で1行で報告してください。"
        )
        r_tool = run_hermes_query(profile=profile, prompt=tool_prompt, toolsets="file")
        tool_ok, tool_reasons = verify_tool_loop(r_tool["parsed"])
        st_tool = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
        rec_tool = {
            "stage": "stage2_functional",
            "case": "s2_tool_call_loop",
            "passed": bool(r_tool["ok"] and tool_ok),
            "verify_reasons": tool_reasons,
            "tool_calls_executed": [tu.get("name") for tu in r_tool["parsed"]["tool_uses"]],
            "tool_results_count": len(r_tool["parsed"]["tool_results"]),
            "wall_ms": r_tool["wall_ms"],
            "hermes_duration_ms": r_tool["parsed"]["duration_ms"],
            "prompt_tokens": st_tool.get("prompt_tokens"),
            "completion_tokens": st_tool.get("completion_tokens"),
            "ttft_ms": st_tool.get("ttft_ms"),
            "decode_tok_s": st_tool.get("decode_tok_s"),
            "output_preview": r_tool["parsed"]["text"].strip()[:240],
        }
        s2_records.append(rec_tool)
        _append_jsonl(records_jsonl, rec_tool)
        print(
            f"  [S2.3] tool_call_loop: ok={rec_tool['passed']} "
            f"tools={rec_tool['tool_calls_executed']} wall={rec_tool['wall_ms']}ms",
            flush=True,
        )

        # 2.4 Multi-turn Hermes session (--continue) across 3 turns
        mt_name = f"aar-soak-mt-{int(time.time())}"
        t1 = run_hermes_query(
            profile=profile,
            prompt=(
                "次の3つのプロジェクト情報を記憶して「了解」とだけ答えてください"
                "（ツール不要）：コード=ALPHA-77、メモリ予算=4.2GiB、責任者=鈴木。"
            ),
            toolsets="file",
            continue_session=mt_name,
            create_if_missing=True,
        )
        t2 = run_hermes_query(
            profile=profile,
            prompt=(
                "追加情報として期限は 2026-12-20 です。"
                "今の時点で責任者の名前だけ答えてください（ツール不要）。"
            ),
            toolsets="file",
            continue_session=mt_name,
        )
        t3 = run_hermes_query(
            profile=profile,
            prompt=(
                "これまでに記憶した4つの情報（コード・メモリ予算・責任者・期限）を"
                "すべて1行の日本語で回答してください（ツール不要）。"
            ),
            toolsets="file",
            continue_session=mt_name,
        )
        mt_ok, mt_reasons = verify_multiturn_recall(t3["parsed"]["text"])
        st_mt = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
        rec_mt = {
            "stage": "stage2_functional",
            "case": "s2_multiturn_3turns",
            "session_name": mt_name,
            "passed": bool(t1["ok"] and t2["ok"] and t3["ok"] and mt_ok),
            "verify_reasons": mt_reasons,
            "turn_walls_ms": [t1["wall_ms"], t2["wall_ms"], t3["wall_ms"]],
            "wall_ms": round(t1["wall_ms"] + t2["wall_ms"] + t3["wall_ms"], 2),
            "turn2_has_owner": "鈴木" in t2["parsed"]["text"],
            "prompt_tokens_turn3": st_mt.get("prompt_tokens"),
            "ttft_ms_turn3": st_mt.get("ttft_ms"),
            "decode_tok_s_turn3": st_mt.get("decode_tok_s"),
            "output_preview": t3["parsed"]["text"].strip()[:240],
        }
        s2_records.append(rec_mt)
        _append_jsonl(records_jsonl, rec_mt)
        print(
            f"  [S2.4] multiturn_3turns: ok={rec_mt['passed']} turns_ms={rec_mt['turn_walls_ms']} "
            f"reasons={mt_reasons}",
            flush=True,
        )

        s2_macmon = collector.summarize(start_index=s2_start_idx)
        s2_passed = sum(1 for r in s2_records if r["passed"])
        results["stages"]["stage2_functional"] = {
            "passed": s2_passed,
            "total": len(s2_records),
            "records": s2_records,
            "macmon": _macmon_slice_dict(s2_macmon, s2_passed),
        }

        # =====================================================================
        # STAGE 3: Concurrent Burst Demand (C2 and C3 hitting max_concurrency=1)
        # =====================================================================
        print("=== [Stage 3/4] Concurrent Burst Demand (C2 & C3) ===", flush=True)
        stage3_data: dict[str, Any] = {}
        for burst_label, n_workers in (("c2_burst", 2), ("c3_burst", 3)):
            b_start_idx = collector.sample_count()
            st_before_burst = fetch_gateway_status(gateway_url)
            prompts = [
                (
                    f"リクエスト番号 B-{n_workers}-{idx + 1}: "
                    "M1 16GB で単一スロット直列化（max_concurrency=1）が有効な理由を"
                    "日本語で2文以内で説明してください（ツール不要）。"
                )
                for idx in range(n_workers)
            ]
            t_burst = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [
                    pool.submit(
                        run_hermes_query,
                        profile=profile,
                        prompt=p,
                        toolsets="file",
                        timeout_sec=200.0,
                    )
                    for p in prompts
                ]
                burst_outputs = [f.result() for f in futs]
            burst_wall_ms = round((time.perf_counter() - t_burst) * 1000.0, 2)
            st_after_burst = fetch_gateway_status(gateway_url)
            b_macmon = collector.summarize(start_index=b_start_idx)

            b_passed = sum(1 for item in burst_outputs if item["ok"])
            b_errors = sum(1 for item in burst_outputs if not item["ok"])
            b_timeouts = sum(1 for item in burst_outputs if item["timed_out"])
            sched_before = st_before_burst["scheduler"]
            sched_after = st_after_burst["scheduler"]
            burst_rec = {
                "stage": "stage3_burst",
                "case": burst_label,
                "concurrency": n_workers,
                "passed": b_passed,
                "total": n_workers,
                "errors": b_errors,
                "timeouts": b_timeouts,
                "burst_wall_ms": burst_wall_ms,
                "individual_walls_ms": [item["wall_ms"] for item in burst_outputs],
                "max_observed_concurrency": sched_after["max_observed_concurrency"],
                "scheduler_max_queue_wait_ms": sched_after["max_queue_wait_ms"],
                "scheduler_last_queue_wait_ms": sched_after["last_queue_wait_ms"],
                "scheduler_timed_out_delta": (
                    sched_after["total_timed_out"] - sched_before["total_timed_out"]
                ),
                "scheduler_rejected_delta": (
                    sched_after["total_rejected_full"] - sched_before["total_rejected_full"]
                ),
                "macmon": _macmon_slice_dict(b_macmon, b_passed),
            }
            stage3_data[burst_label] = burst_rec
            _append_jsonl(records_jsonl, burst_rec)
            print(
                f"  [S3] {burst_label}: {b_passed}/{n_workers} passed, "
                f"burst_wall={burst_wall_ms}ms, indiv={burst_rec['individual_walls_ms']}, "
                f"max_qwait={sched_after['max_queue_wait_ms']}ms, "
                f"swap_delta={b_macmon.swap_delta_mib:+.1f}MiB",
                flush=True,
            )

        results["stages"]["stage3_burst"] = stage3_data

        # =====================================================================
        # STAGE 4: Sustained Soak Wave (10 back-to-back mixed requests)
        # =====================================================================
        print("=== [Stage 4/4] Sustained Soak Wave (10 mixed requests) ===", flush=True)
        s4_start_idx = collector.sample_count()
        s4_status_before = fetch_gateway_status(gateway_url)
        s4_records: list[dict[str, Any]] = []
        soak_session = f"aar-soak-wave-{int(time.time())}"

        soak_plan: list[tuple[str, str, dict[str, Any]]] = [
            (
                "soak_01_ja_qa",
                "hermes",
                {
                    "toolsets": "file",
                    "prompt": (
                        "Apple Silicon M1 16GB で外部 SSD へキャッシュを隔離する利点を"
                        "日本語で2点述べてください（ツール不要）。"
                    ),
                },
            ),
            (
                "soak_02_ja_json",
                "hermes",
                {
                    "toolsets": "file",
                    "prompt": (
                        "次の文を JSON のみで構造化してください"
                        "（キー: service, port, loopback_only）。"
                        "「AAR Gateway は 127.0.0.1 のポート 18090 でのみ待ち受ける」"
                        "（ツール不要）。"
                    ),
                },
            ),
            (
                "soak_03_read_file_tool",
                "hermes",
                {
                    "toolsets": "file",
                    "prompt": (
                        f"read_file ツールで {ops_file} の 2〜3 行目"
                        "（offset=2, limit=2）を読み取り、"
                        "OWNER と BUDGET_GIB を1行で答えてください。"
                    ),
                },
            ),
            (
                "soak_04_search_files_tool",
                "hermes",
                {
                    "toolsets": "file",
                    "prompt": (
                        f"search_files ツールで {workspace_dir} 内の 'INC-2026-8841' を検索し、"
                        "一致したファイル名を日本語で答えてください。"
                    ),
                },
            ),
            (
                "soak_05_terminal_readonly",
                "hermes",
                {
                    "toolsets": "terminal,file",
                    "yolo": True,
                    "prompt": (
                        "terminal ツールで `uname -m` を実行し、"
                        "アーキテクチャ名を日本語で1行で答えてください。"
                    ),
                },
            ),
            (
                "soak_06_mt_turn1",
                "hermes",
                {
                    "toolsets": "file",
                    "continue_session": soak_session,
                    "create_if_missing": True,
                    "prompt": (
                        "会議メモを記憶してください（ツール不要）："
                        "案件=BETA-99、担当=高橋、目標TTFT=10秒以内。"
                        "「記憶しました」とだけ返答してください。"
                    ),
                },
            ),
            (
                "soak_07_mt_turn2",
                "hermes",
                {
                    "toolsets": "file",
                    "continue_session": soak_session,
                    "prompt": (
                        "先ほど記憶した案件コードと担当者を"
                        "1行で答えてください（ツール不要）。"
                    ),
                },
            ),
            (
                "soak_08_mt_turn3",
                "hermes",
                {
                    "toolsets": "file",
                    "continue_session": soak_session,
                    "prompt": (
                        "目標TTFTも含めて3項目すべてを日本語の箇条書きで"
                        "答えてください（ツール不要）。"
                    ),
                },
            ),
            (
                "soak_09_gateway_bool_coercion",
                "direct_tool",
                {},
            ),
            (
                "soak_10_ja_summary",
                "hermes",
                {
                    "toolsets": "file",
                    "prompt": (
                        "M1 16GB でローカル LLM を使う際の3大注意点"
                        "（メモリ・同時実行・コンテキスト長）を"
                        "日本語で3行にまとめてください（ツール不要）。"
                    ),
                },
            ),
        ]

        for label, kind, cfg in soak_plan:
            if kind == "hermes":
                res = run_hermes_query(
                    profile=profile,
                    prompt=cfg["prompt"],
                    toolsets=cfg.get("toolsets"),
                    continue_session=cfg.get("continue_session"),
                    create_if_missing=bool(cfg.get("create_if_missing")),
                    yolo=bool(cfg.get("yolo")),
                    timeout_sec=200.0,
                )
                extra_ok = True
                note = ""
                txt = res["parsed"]["text"]
                if label == "soak_03_read_file_tool":
                    extra_ok = bool(res["parsed"]["tool_uses"]) and "Tanaka" in txt
                elif label == "soak_04_search_files_tool":
                    extra_ok = bool(res["parsed"]["tool_uses"]) and "ops_status" in txt
                elif label == "soak_05_terminal_readonly":
                    extra_ok = bool(res["parsed"]["tool_uses"]) and "arm64" in txt.lower()
                elif label == "soak_07_mt_turn2":
                    extra_ok = "BETA-99" in txt and "高橋" in txt
                elif label == "soak_08_mt_turn3":
                    extra_ok = "BETA-99" in txt and "高橋" in txt and "10" in txt
                elif label == "soak_02_ja_json":
                    try:
                        parsed_obj = json.loads(_extract_json_str(txt))
                        extra_ok = (
                            isinstance(parsed_obj, dict)
                            and str(parsed_obj.get("port")) == "18090"
                        )
                    except json.JSONDecodeError:
                        extra_ok = False
                        note = "json_parse_failed"

                st_now = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
                rec = {
                    "stage": "stage4_soak",
                    "case": label,
                    "kind": "hermes",
                    "passed": bool(res["ok"] and extra_ok),
                    "wall_ms": res["wall_ms"],
                    "hermes_duration_ms": res["parsed"]["duration_ms"],
                    "tool_calls": [tu.get("name") for tu in res["parsed"]["tool_uses"]],
                    "prompt_tokens": st_now.get("prompt_tokens"),
                    "completion_tokens": st_now.get("completion_tokens"),
                    "ttft_ms": st_now.get("ttft_ms"),
                    "decode_tok_s": st_now.get("decode_tok_s"),
                    "output_preview": txt.strip()[:160],
                    "note": note,
                }
            else:
                # Direct gateway boolean-arg tool call to verify live AAR tool_coercion
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "create_incident_ticket",
                            "description": "Create an operations incident ticket.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "service": {"type": "string"},
                                    "severity": {"type": "integer"},
                                    "notify_oncall": {"type": "boolean"},
                                },
                                "required": ["service", "severity", "notify_oncall"],
                            },
                        },
                    }
                ]
                dres = run_direct_gateway_request(
                    gateway_url,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Call create_incident_ticket for service='billing', "
                                "severity=1, notify_oncall=true."
                            ),
                        }
                    ],
                    tools=tools,
                    max_tokens=128,
                )
                coerced_cnt = 0
                bool_valid = False
                if dres["ok"]:
                    msg = dres["data"]["choices"][0]["message"]
                    tcs = msg.get("tool_calls") or []
                    if tcs:
                        args = json.loads(tcs[0]["function"]["arguments"])
                        bool_valid = (
                            args.get("notify_oncall") is True
                            and isinstance(args.get("severity"), int)
                            and args.get("severity") == 1
                        )
                    coerced_cnt = len(dres["data"].get("aar", {}).get("coerced_fields") or [])
                st_now = fetch_gateway_status(gateway_url).get("latest_telemetry") or {}
                rec = {
                    "stage": "stage4_soak",
                    "case": label,
                    "kind": "direct_tool",
                    "passed": bool(dres["ok"] and bool_valid),
                    "wall_ms": dres["wall_ms"],
                    "hermes_duration_ms": None,
                    "tool_calls": ["create_incident_ticket"] if bool_valid else [],
                    "coerced_fields_count": coerced_cnt,
                    "prompt_tokens": st_now.get("prompt_tokens"),
                    "completion_tokens": st_now.get("completion_tokens"),
                    "ttft_ms": st_now.get("ttft_ms"),
                    "decode_tok_s": st_now.get("decode_tok_s"),
                    "output_preview": (
                        json.dumps(
                            dres["data"]["choices"][0]["message"].get("tool_calls"),
                            ensure_ascii=False,
                        )[:160]
                        if dres["ok"]
                        else str(dres.get("error", ""))
                    ),
                }

            s4_records.append(rec)
            _append_jsonl(records_jsonl, rec)
            print(
                f"  [S4] {label}: ok={rec['passed']} wall={rec['wall_ms']}ms "
                f"tools={rec.get('tool_calls')}",
                flush=True,
            )

        s4_status_after = fetch_gateway_status(gateway_url)
        s4_macmon = collector.summarize(start_index=s4_start_idx)
        s4_passed = sum(1 for r in s4_records if r["passed"])
        s4_walls = [r["wall_ms"] for r in s4_records]
        results["stages"]["stage4_soak"] = {
            "passed": s4_passed,
            "total": len(s4_records),
            "mean_wall_ms": round(mean(s4_walls), 2) if s4_walls else 0.0,
            "median_wall_ms": round(median(s4_walls), 2) if s4_walls else 0.0,
            "max_wall_ms": round(max(s4_walls), 2) if s4_walls else 0.0,
            "coerced_fields_delta": (
                s4_status_after["tool_coercion"]["coerced_fields_total"]
                - s4_status_before["tool_coercion"]["coerced_fields_total"]
            ),
            "records": s4_records,
            "macmon": _macmon_slice_dict(s4_macmon, s4_passed),
        }
    finally:
        overall_macmon = collector.stop()

    status_after = fetch_gateway_status(gateway_url)
    host_after = collect_system_snapshot(
        disk_paths=(Path("/"), Path("/Volumes/SSD480/aar-eval"))
    )
    (output_dir / f"{run_id}_status_after.json").write_text(
        json.dumps(status_after, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_passed = (
        results["stages"]["stage1_probe"]["passed"]
        + results["stages"]["stage2_functional"]["passed"]
        + results["stages"]["stage3_burst"]["c2_burst"]["passed"]
        + results["stages"]["stage3_burst"]["c3_burst"]["passed"]
        + results["stages"]["stage4_soak"]["passed"]
    )
    total_cases = (
        results["stages"]["stage1_probe"]["total"]
        + results["stages"]["stage2_functional"]["total"]
        + results["stages"]["stage3_burst"]["c2_burst"]["total"]
        + results["stages"]["stage3_burst"]["c3_burst"]["total"]
        + results["stages"]["stage4_soak"]["total"]
    )

    results["status_after"] = status_after
    results["host_after"] = host_after.model_dump()
    results["overall"] = {
        "passed": total_passed,
        "total": total_cases,
        "pass_rate": round(total_passed / total_cases, 4) if total_cases else 0.0,
        "gateway_requests_delta": (
            status_after["requests"]["total"] - status_before["requests"]["total"]
        ),
        "gateway_failed_delta": (
            status_after["requests"]["failed"] - status_before["requests"]["failed"]
        ),
        "macmon": _macmon_slice_dict(overall_macmon, total_passed),
    }
    results["artifacts"] = {
        "records_jsonl": str(records_jsonl),
        "macmon_jsonl": str(macmon_jsonl),
        "summary_json": str(summary_json),
        "status_before_json": str(output_dir / f"{run_id}_status_before.json"),
        "status_after_json": str(output_dir / f"{run_id}_status_after.json"),
    }

    summary_json.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"\n=== Phase 3 Soak Complete: {total_passed}/{total_cases} passed "
        f"(gateway_reqs=+{results['overall']['gateway_requests_delta']}, "
        f"failed=+{results['overall']['gateway_failed_delta']}, "
        f"peak_rss={overall_macmon.peak_server_rss_mib}MiB, "
        f"swap_delta={overall_macmon.swap_delta_mib:+.1f}MiB) ===",
        flush=True,
    )
    print(f"Summary saved: {summary_json}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 live Hermes real-demand & soak benchmark against AAR Gateway."
    )
    parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workspace-dir", type=Path, default=DEFAULT_HERMES_WORKSPACE_DIR)
    args = parser.parse_args(argv)
    res = run_phase3_soak(
        gateway_url=args.gateway_url,
        profile=args.profile,
        output_dir=args.output_dir,
        workspace_dir=args.workspace_dir,
    )
    return 0 if res["overall"]["passed"] == res["overall"]["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
