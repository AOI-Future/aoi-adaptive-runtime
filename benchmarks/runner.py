"""Reproducible benchmark runner for AOI Adaptive Runtime (AAR).

Executes a JSONL task suite through ``AgentEngine`` + ``ContextStore`` +
``MemoryGovernor`` + ``CacheCoordinator``, and writes:
- ``<run_id>.jsonl`` (per-task structured telemetry & quality records)
- ``<run_id>_summary.md`` (Drive ``03_Benchmarks`` compatible Markdown summary)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from aar.adapters.base import CompletionResponse, RuntimeAdapter
from aar.adapters.mock import MockAdapter
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.cache_coordinator import CacheCoordinator
from aar.config import AARConfig
from aar.context_compiler.store import ContextStore
from aar.engine.runner import AgentEngine, AgentTask, VerificationResult
from aar.memory_governor.governor import MemoryGovernor
from aar.telemetry.macmon import read_process_tree_rss_mib
from aar.telemetry.metrics import (
    EnergySampler,
    NullEnergySampler,
    RunSummary,
    SystemSnapshot,
    TaskBenchmarkRecord,
    collect_system_snapshot,
    summarize_records,
    write_jsonl_record,
)

DEFAULT_SMOKE_TASKS_PATH = Path(__file__).resolve().parent / "tasks" / "smoke_tasks.jsonl"
DEFAULT_PHASE1_TASKS_PATH = Path(__file__).resolve().parent / "tasks" / "phase1_office_tasks.jsonl"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*([\s\S]*?)```", re.IGNORECASE)


class BenchmarkTaskSpec(BaseModel):
    """Schema of a single line in a benchmark JSONL task file."""

    task_id: str
    category: str
    prompt: str
    target_context_tokens: int = 4096
    max_tokens: int = 512
    system_prompt: str = (
        "You are AOI Adaptive Runtime (AAR), optimizing local inference "
        "and bounded agent execution."
    )
    required_keywords: list[str] = Field(default_factory=list)
    require_japanese: bool = False
    expected_schema: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    expected_tool_name: str | None = None
    expected_tool_args: dict[str, Any] | None = None
    python_tests: str | None = None


class BenchmarkRunResult(BaseModel):
    """Paths and summary produced by a benchmark execution."""

    run_id: str
    jsonl_path: Path
    markdown_path: Path
    summary: RunSummary
    records: list[TaskBenchmarkRecord]


def load_tasks(path: Path) -> list[BenchmarkTaskSpec]:
    """Load benchmark tasks from a JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark task file not found: {path}")
    tasks: list[BenchmarkTaskSpec] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            tasks.append(BenchmarkTaskSpec.model_validate(data))
        except Exception as exc:
            raise ValueError(f"Invalid task JSON at {path}:{line_no}: {exc}") from exc
    return tasks


def _contains_japanese(text: str) -> bool:
    return any(
        ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff")
        for ch in text
    )


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _extract_json_text(text: str) -> tuple[str, bool]:
    """Return candidate JSON string and whether it was raw (not fenced)."""
    cleaned = _strip_think_tags(text)
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned, True
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        return fence.group(1).strip(), False
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        return cleaned[brace_start : brace_end + 1].strip(), False
    return cleaned, True


def _extract_python_code(text: str) -> str:
    cleaned = _strip_think_tags(text)
    fence = _PY_FENCE_RE.search(cleaned)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _validate_simple_schema(data: Any, schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Output JSON root must be an object"]
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    for key in required:
        if key not in data:
            errors.append(f"Missing required key: {key}")
    for key, prop in properties.items():
        if key not in data:
            continue
        expected_type = prop.get("type")
        if expected_type and not _matches_json_type(data[key], expected_type):
            got_type = type(data[key]).__name__
            errors.append(f"Key '{key}' expected type {expected_type}, got {got_type}")
        enum_vals = prop.get("enum")
        if enum_vals and data[key] not in enum_vals:
            errors.append(f"Key '{key}' value {data[key]!r} not in allowed enum {enum_vals}")
        if expected_type == "array" and isinstance(data[key], list):
            min_items = prop.get("minItems")
            if isinstance(min_items, int) and len(data[key]) < min_items:
                errors.append(f"Key '{key}' expected at least {min_items} items")
            item_schema = prop.get("items")
            if isinstance(item_schema, dict) and item_schema.get("type") == "object":
                for idx, item in enumerate(data[key]):
                    sub_errs = _validate_simple_schema(item, item_schema)
                    errors.extend(f"{key}[{idx}]: {err}" for err in sub_errs)
    return errors


def _lookup_tool_parameters(
    tools: list[dict[str, Any]] | None,
    tool_name: str,
) -> dict[str, Any]:
    if not tools:
        return {}
    for tool in tools:
        fn = tool.get("function") or {}
        if fn.get("name") == tool_name:
            return fn.get("parameters") or {}
    return tools[0].get("function", {}).get("parameters", {})


def _run_python_tests(code_text: str, test_script: str) -> tuple[bool, list[str]]:
    """Verify generated Python code parses cleanly and passes deterministic assertions."""
    source = _extract_python_code(code_text)
    if not source:
        return False, ["No Python code found in response"]
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return False, [f"Python syntax error: {exc}"]

    namespace: dict[str, Any] = {}
    try:
        exec(compile(source, "<generated>", "exec"), namespace)
        exec(compile(test_script, "<tests>", "exec"), namespace)
    except AssertionError as exc:
        return False, [f"Code test assertion failed: {exc or 'assertion error'}"]
    except Exception as exc:
        return False, [f"Code execution error ({type(exc).__name__}): {exc}"]
    return True, []


def verify_task_output(
    spec: BenchmarkTaskSpec,
    response: CompletionResponse,
) -> VerificationResult:
    """Objective verifier covering Japanese, JSON schema, tool-call, and code criteria."""
    checks_total = 0
    checks_passed = 0
    issues: list[str] = []
    cleaned_text = _strip_think_tags(response.text)

    if spec.expected_tool_name:
        checks_total += 2
        matching = [tc for tc in response.tool_calls if tc.name == spec.expected_tool_name]
        if matching:
            checks_passed += 1
            expected_params = _lookup_tool_parameters(spec.tools, spec.expected_tool_name)
            arg_errors = _validate_simple_schema(matching[0].arguments, expected_params)
            if not arg_errors:
                checks_passed += 1
            else:
                issues.extend(arg_errors)
            if spec.expected_tool_args:
                for key, expected_val in spec.expected_tool_args.items():
                    checks_total += 1
                    actual = matching[0].arguments.get(key)
                    if isinstance(expected_val, str) and isinstance(actual, str):
                        matched = expected_val.lower() in actual.lower()
                    else:
                        matched = actual == expected_val
                    if matched:
                        checks_passed += 1
                    else:
                        issues.append(
                            f"Tool arg '{key}' expected {expected_val!r}, got {actual!r}"
                        )
        else:
            called = [tc.name for tc in response.tool_calls]
            issues.append(f"Expected tool call '{spec.expected_tool_name}', got {called}")
            if spec.expected_tool_args:
                checks_total += len(spec.expected_tool_args)

    if spec.expected_schema:
        checks_total += 2
        candidate_json, _is_raw = _extract_json_text(response.text)
        try:
            parsed = json.loads(candidate_json)
            checks_passed += 1
            schema_errors = _validate_simple_schema(parsed, spec.expected_schema)
            if not schema_errors:
                checks_passed += 1
            else:
                issues.extend(schema_errors)
        except json.JSONDecodeError as exc:
            issues.append(f"Response is not valid JSON: {exc}")

    if spec.python_tests:
        checks_total += 2
        source = _extract_python_code(response.text)
        syntax_ok = False
        try:
            ast.parse(source)
            syntax_ok = bool(source.strip())
        except SyntaxError as exc:
            issues.append(f"Python syntax error: {exc}")
        if syntax_ok:
            checks_passed += 1
            tests_ok, test_errors = _run_python_tests(response.text, spec.python_tests)
            if tests_ok:
                checks_passed += 1
            else:
                issues.extend(test_errors)

    if spec.require_japanese:
        checks_total += 1
        if _contains_japanese(cleaned_text):
            checks_passed += 1
        else:
            issues.append("Response does not contain Japanese text")

    for kw in spec.required_keywords:
        checks_total += 1
        if kw.lower() in cleaned_text.lower():
            checks_passed += 1
        else:
            issues.append(f"Missing required keyword: {kw}")

    if checks_total == 0:
        passed = bool(cleaned_text)
        return VerificationResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            feedback="ok" if passed else "Empty output",
        )

    score = round(checks_passed / checks_total, 4)
    return VerificationResult(
        passed=(checks_passed == checks_total),
        score=score,
        feedback="ok" if not issues else "; ".join(issues),
    )


def _seed_context_store(store: ContextStore) -> None:
    """Populate a deterministic local ContextStore with AAR invariants and reference notes."""
    store.pin_prefix(
        "aar-system-invariants",
        (
            "AOI Adaptive Runtime (AAR) Invariants: "
            "Target <= 6 GiB inference-related memory on M1 Mac mini 16GB, "
            "avoid sustained swap growth, enforce loopback-only binding (127.0.0.1), "
            "and use bounded execute/verify/fix retries."
        ),
        priority=100,
    )
    store.add_document(
        "aar-memory-policy",
        (
            "M1 Mac mini 16GB の Memory Governor は RSS 6 GiB 以下と"
            "スワップ増分抑制を監視し、超過時に負荷制限する。"
        ),
        priority=50,
    )
    store.add_document(
        "aar-kv-cache-policy",
        (
            "Context Compiler は固定プレフィックスのハッシュを維持し、"
            "Cache Coordinator が KV キャッシュ再利用率を追跡する。"
        ),
        priority=50,
    )
    store.add_document(
        "aar-storage-policy",
        "モデル重みとキャッシュは外部SSD (/Volumes/SSD480/aar-eval) に分離配置する。",
        priority=40,
    )


def render_markdown_summary(
    *,
    summary: RunSummary,
    records: list[TaskBenchmarkRecord],
    host: SystemSnapshot,
    tasks_path: Path,
    jsonl_path: Path,
) -> str:
    """Render a Drive ``03_Benchmarks`` archival-ready Markdown summary."""
    joules_display = (
        f"{summary.joules_per_successful_task:.3f} J"
        if summary.joules_per_successful_task is not None
        else "N/A (energy hook placeholder)"
    )
    swap_display = (
        f"used {host.swap.used_mib:.1f} / {host.swap.total_mib:.1f} MiB"
        if host.swap
        else "unavailable"
    )
    disk_lines = [
        f"- `{d.path}`: "
        + (
            f"{d.free_gib:.1f} GiB free / {d.total_gib:.1f} GiB total"
            if d.free_gib is not None and d.total_gib is not None
            else "not mounted"
        )
        for d in host.disks
    ]

    header_cols = (
        "| Task ID | Category | Ctx | Pass | Attempts | Quality "
        "| TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | RSS (MiB) | Swap Δ (MiB) |"
    )
    rows = [
        header_cols,
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in records:
        rows.append(
            f"| `{rec.task_id}` | {rec.category} | {rec.target_context_tokens} | "
            f"{'PASS' if rec.success else 'FAIL'} | {rec.attempts} | {rec.quality_score:.2f} | "
            f"{rec.ttft_ms:.1f} | {rec.prefill_tok_s:.1f} | {rec.decode_tok_s:.1f} | "
            f"{rec.process_rss_mib:.1f} | {rec.swap_delta_mib:+.1f} |"
        )

    lines = [
        f"# AAR Benchmark Summary — `{summary.run_id}`",
        "",
        "## Run Metadata",
        f"- **Timestamp (UTC)**: `{host.timestamp_utc}`",
        f"- **Adapter**: `{summary.adapter}`",
        f"- **Model**: `{summary.model}`",
        f"- **Task Suite**: `{tasks_path}`",
        f"- **JSONL Log**: `{jsonl_path.name}`",
        "",
        "## Host Environment",
        f"- **Hardware**: `{host.cpu_brand}` ({host.machine}), RAM `{host.total_ram_gib:.1f} GiB`",
        f"- **OS**: `{host.os_name} {host.os_release}`",
        f"- **Host Swap at Start**: {swap_display}",
        *disk_lines,
        "",
        "## Charter KPIs",
        "| Metric | Value |",
        "|---|---|",
        f"| Success Rate | {summary.succeeded_tasks}/{summary.total_tasks} "
        f"({summary.success_rate * 100:.1f}%) |",
        f"| Successful Tasks / Hour | {summary.successful_tasks_per_hour:.2f} |",
        f"| Joules / Successful Task | {joules_display} |",
        f"| Mean Quality Score | {summary.mean_quality_score:.4f} |",
        f"| Median TTFT | {summary.median_ttft_ms:.2f} ms |",
        f"| Mean Prefill Throughput | {summary.mean_prefill_tok_s:.2f} tok/s |",
        f"| Mean Decode Throughput | {summary.mean_decode_tok_s:.2f} tok/s |",
        f"| Peak Process RSS | {summary.peak_rss_mib:.2f} MiB |",
        f"| Max Swap Delta | {summary.max_swap_delta_mib:+.2f} MiB |",
        f"| Sustained Swap Growth | `{summary.any_sustained_swap_growth}` |",
        f"| Memory Budget Breach | `{summary.any_budget_breach}` |",
        f"| Prefix Cache Hit Rate | {summary.prefix_cache_hit_rate * 100:.1f}% |",
        "",
        "## Per-Task Results",
        *rows,
        "",
    ]
    return "\n".join(lines)


def run_benchmark(
    *,
    adapter: RuntimeAdapter,
    tasks_path: Path = DEFAULT_SMOKE_TASKS_PATH,
    output_dir: Path | None = None,
    config: AARConfig | None = None,
    model: str | None = None,
    energy_sampler: EnergySampler | None = None,
    run_id: str | None = None,
    use_context_store: bool = True,
    server_pid: int | None = None,
) -> BenchmarkRunResult:
    """Execute a full benchmark suite and emit JSONL + Markdown artifacts."""
    cfg = config or AARConfig.load()
    tasks = load_tasks(tasks_path)
    effective_model = model or cfg.default_model
    ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    effective_run_id = run_id or f"aar-{adapter.name}-{ts_slug}"

    out_dir = output_dir if output_dir is not None else (cfg.artifacts_dir / "benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{effective_run_id}.jsonl"
    markdown_path = out_dir / f"{effective_run_id}_summary.md"

    host_snapshot = collect_system_snapshot(disk_paths=(Path("/"), cfg.eval_root))
    sampler = energy_sampler or NullEnergySampler()
    governor = MemoryGovernor(
        memory_budget_gib=cfg.memory_budget_gib,
        max_swap_delta_mib=cfg.max_swap_delta_mib,
        sustained_growth_samples=cfg.sustained_swap_growth_samples,
    )
    governor.record_baseline()

    cache = CacheCoordinator()
    records: list[TaskBenchmarkRecord] = []

    with ContextStore(":memory:") as store:
        if use_context_store:
            _seed_context_store(store)
        engine = AgentEngine(
            adapter=adapter,
            config=cfg,
            context_store=store if use_context_store else None,
            memory_governor=governor,
            cache_coordinator=cache,
        )

        for spec in tasks:
            response_format: dict[str, Any] | None = None
            if spec.expected_schema is not None:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": spec.task_id, "schema": spec.expected_schema},
                }

            agent_task = AgentTask(
                task_id=spec.task_id,
                category=spec.category,
                prompt=spec.prompt,
                system_prompt=spec.system_prompt,
                model=effective_model,
                max_tokens=spec.max_tokens,
                response_format=response_format,
                tools=spec.tools,
                target_context_tokens=spec.target_context_tokens,
                metadata={
                    "required_keywords": spec.required_keywords,
                    "expected_schema": spec.expected_schema,
                },
            )

            sampler.start()
            exec_res = engine.run(
                agent_task,
                verifier=lambda _t, resp, s=spec: verify_task_output(s, resp),
            )
            energy = sampler.stop()
            mem_decision = governor.sample()
            srv_rss = read_process_tree_rss_mib(server_pid) if server_pid is not None else None

            record = TaskBenchmarkRecord(
                run_id=effective_run_id,
                task_id=spec.task_id,
                category=spec.category,
                adapter=adapter.name,
                model=exec_res.model,
                target_context_tokens=spec.target_context_tokens,
                success=exec_res.success,
                attempts=exec_res.attempts,
                quality_score=exec_res.quality_score,
                ttft_ms=exec_res.ttft_ms,
                prefill_tok_s=exec_res.prefill_tok_s,
                decode_tok_s=exec_res.decode_tok_s,
                prompt_tokens=exec_res.prompt_tokens,
                completion_tokens=exec_res.completion_tokens,
                wall_time_ms=exec_res.total_wall_time_ms,
                process_rss_mib=mem_decision.rss_mib,
                server_rss_mib=srv_rss,
                swap_used_mib=mem_decision.swap_used_mib,
                swap_delta_mib=mem_decision.swap_delta_mib,
                sustained_swap_growth=mem_decision.sustained_swap_growth,
                budget_breached=mem_decision.budget_breached,
                prefix_cache_hit=exec_res.prefix_cache_hit,
                energy_joules=energy.joules,
                sys_energy_joules=energy.sys_joules,
                ane_avg_watts=energy.ane_avg_power_watts,
                chip_avg_watts=energy.avg_power_watts,
                error=exec_res.aborted_reason,
            )
            write_jsonl_record(jsonl_path, record)
            records.append(record)

    summary = summarize_records(
        records,
        run_id=effective_run_id,
        adapter=adapter.name,
        model=effective_model,
    )
    markdown = render_markdown_summary(
        summary=summary,
        records=records,
        host=host_snapshot,
        tasks_path=tasks_path,
        jsonl_path=jsonl_path,
    )
    markdown_path.write_text(markdown, encoding="utf-8")

    return BenchmarkRunResult(
        run_id=effective_run_id,
        jsonl_path=jsonl_path,
        markdown_path=markdown_path,
        summary=summary,
        records=records,
    )


def build_adapter(
    adapter_name: str,
    *,
    config: AARConfig,
    base_url: str | None = None,
    model: str | None = None,
) -> RuntimeAdapter:
    """Instantiate a runtime adapter from CLI parameters."""
    if adapter_name == "mock":
        return MockAdapter(model_name=model or config.default_model)
    if adapter_name in {"openai", "openai_compat"}:
        return OpenAICompatAdapter(
            base_url=base_url or config.adapter_base_url,
            timeout_sec=config.request_timeout_sec,
            max_retries=config.max_retries,
            allow_non_loopback=config.allow_non_loopback,
        )
    raise ValueError(f"Unsupported adapter: {adapter_name!r}. Choose 'mock' or 'openai'.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AAR reproducible benchmark runner")
    parser.add_argument("--adapter", choices=["mock", "openai"], default="mock")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_SMOKE_TASKS_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = AARConfig.load()
    adapter = build_adapter(args.adapter, config=cfg, base_url=args.base_url, model=args.model)
    try:
        result = run_benchmark(
            adapter=adapter,
            tasks_path=args.tasks,
            output_dir=args.output_dir,
            config=cfg,
            model=args.model,
        )
    finally:
        adapter.close()

    print(
        f"[AAR bench] run_id={result.run_id} "
        f"passed={result.summary.succeeded_tasks}/{result.summary.total_tasks} "
        f"quality={result.summary.mean_quality_score:.3f} "
        f"peak_rss={result.summary.peak_rss_mib:.1f}MiB "
        f"swap_delta={result.summary.max_swap_delta_mib:+.1f}MiB"
    )
    print(f"  JSONL   : {result.jsonl_path}")
    print(f"  Markdown: {result.markdown_path}")
    return 0 if result.summary.succeeded_tasks == result.summary.total_tasks else 1


if __name__ == "__main__":
    sys.exit(main())
