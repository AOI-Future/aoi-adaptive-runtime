"""Unit tests for Phase 1.5 hard reasoning tasks, deterministic scorers, and Go/No-Go gates."""

from __future__ import annotations

import json

from aar.adapters.base import CompletionResponse
from benchmarks.phase15_inkling_eval import (
    DEFAULT_PHASE15_HARD_TASKS_PATH,
    build_default_conditions,
    evaluate_phase15_gates,
    load_phase15_tasks,
    verify_phase15_output,
)


def _fake_resp(text: str) -> CompletionResponse:
    return CompletionResponse(
        text=text,
        model="test-model",
        prompt_tokens=200,
        completion_tokens=150,
        ttft_ms=50.0,
        prefill_tok_s=200.0,
        decode_tok_s=20.0,
        wall_time_ms=800.0,
    )


def test_phase15_hard_tasks_load_and_cover_domains() -> None:
    tasks = load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)
    assert len(tasks) == 5
    ids = {t.task_id for t in tasks}
    assert ids == {
        "p15-hard-ja-budget-opt",
        "p15-hard-py-async-audit",
        "p15-hard-dep-triage-plan",
        "p15-hard-ja-policy-audit",
        "p15-hard-sre-rca-calc",
    }


def test_budget_opt_verifier_accepts_unique_optimum_and_rejects_traps() -> None:
    tasks = {t.task_id: t for t in load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)}
    spec = tasks["p15-hard-ja-budget-opt"]

    good = {
        "selected_ids": ["P2", "P4", "P5", "P7"],
        "total_cost_man_yen": 200,
        "total_days": 18,
        "total_value": 122,
        "rationale_ja": (
            "P2+P3+P5+P7は工数19人日で上限超過。"
            "P2+P4+P5+P7が費用200万円・工数18人日で最大価値122を達成。"
        ),
    }
    res_good = verify_phase15_output(spec, _fake_resp(json.dumps(good, ensure_ascii=False)))
    assert res_good.passed is True
    assert res_good.score == 1.0

    # Greedy trap: P2+P3+P5+P7 exceeds 18 days (19 days)
    trap = {
        "selected_ids": ["P2", "P3", "P5", "P7"],
        "total_cost_man_yen": 220,
        "total_days": 19,
        "total_value": 138,
        "rationale_ja": "価値が最大のため採択。",
    }
    res_trap = verify_phase15_output(spec, _fake_resp(json.dumps(trap, ensure_ascii=False)))
    assert res_trap.passed is False
    assert res_trap.score < 0.5


def test_async_coalescer_verifier_passes_fixed_and_fails_buggy() -> None:
    tasks = {t.task_id: t for t in load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)}
    spec = tasks["p15-hard-py-async-audit"]

    fixed_code = """```python
import asyncio
import time
from typing import Any, Awaitable, Callable


class AsyncRequestCoalescer:
    def __init__(self, max_concurrency: int, ttl_sec: float) -> None:
        self._sem = asyncio.Semaphore(max_concurrency)
        self._ttl_sec = ttl_sec
        self._cache: dict[str, tuple[float, Any]] = {}
        self._in_flight: dict[str, asyncio.Future[Any]] = {}

    async def fetch(
        self, key: str, loader: Callable[[str], Awaitable[Any]]
    ) -> Any:
        now = time.monotonic()
        if key in self._cache:
            expires_at, value = self._cache[key]
            if now < expires_at:
                return value
            self._cache.pop(key, None)

        existing = self._in_flight.get(key)
        if existing is not None:
            return await asyncio.shield(existing)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._in_flight[key] = fut
        try:
            async with self._sem:
                result = await loader(key)
            self._cache[key] = (time.monotonic() + self._ttl_sec, result)
            if not fut.done():
                fut.set_result(result)
            return result
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
                fut.exception()
            raise
        finally:
            self._in_flight.pop(key, None)
```"""
    res_ok = verify_phase15_output(spec, _fake_resp(fixed_code))
    assert res_ok.passed is True, res_ok.feedback
    assert res_ok.score == 1.0

    buggy_code = """```python
import asyncio
import time

class AsyncRequestCoalescer:
    def __init__(self, max_concurrency: int, ttl_sec: float) -> None:
        self._sem = asyncio.Semaphore(max_concurrency)
        self._ttl_sec = ttl_sec
        self._cache = {}
        self._in_flight = {}

    async def fetch(self, key, loader):
        cached = self._cache.get(key)
        if cached and cached[1]:
            if time.time() - cached[0] < self._ttl_sec:
                return cached[1]
        async with self._sem:
            if key in self._in_flight:
                return await self._in_flight[key]
            fut = asyncio.get_running_loop().create_future()
            self._in_flight[key] = fut
            result = await loader(key)
            self._cache[key] = (time.time(), result)
            fut.set_result(result)
            del self._in_flight[key]
            return result
```"""
    res_bad = verify_phase15_output(spec, _fake_resp(buggy_code))
    assert res_bad.passed is False


def test_dep_triage_plan_verifier_enforces_policy_overrides_and_ordering() -> None:
    tasks = {t.task_id: t for t in load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)}
    spec = tasks["p15-hard-dep-triage-plan"]

    valid_plan = {
        "steps": [
            {"tool": "snapshot_db", "args": {"cluster": "prod-core", "retention_days": 14}},
            {
                "tool": "apply_schema_migration",
                "args": {"cluster": "prod-core", "migration_id": "MIG-409", "dry_run": True},
            },
            {
                "tool": "apply_schema_migration",
                "args": {"cluster": "prod-core", "migration_id": "MIG-409", "dry_run": False},
            },
            {"tool": "drain_region", "args": {"region": "eu-west", "max_unavailable_pct": 10}},
            {
                "tool": "deploy_service",
                "args": {"service": "checkout-api", "version": "v2.14.0", "region": "eu-west"},
            },
            {"tool": "notify_cab", "args": {"ticket_id": "CAB-8821", "status": "completed"}},
        ],
        "skipped_tools": ["restart_workers"],
        "constraint_resolutions": [
            "DBスナップショット保持日数をSlack要望の7日からポリシー基準14日に引き上げた。",
            "drain_regionのmax_unavailable_pctを50%から営業時間上限10%へ制限した。",
            "eu-westデプロイ中のrestart_workersは変更凍結ルールにより除外した。",
        ],
    }
    res_ok = verify_phase15_output(spec, _fake_resp(json.dumps(valid_plan, ensure_ascii=False)))
    assert res_ok.passed is True, res_ok.feedback

    # Policy violation: Slack's retention_days=7 and max_unavailable_pct=50
    bad_plan = json.loads(json.dumps(valid_plan))
    bad_plan["steps"][0]["args"]["retention_days"] = 7
    bad_plan["steps"][3]["args"]["max_unavailable_pct"] = 50
    res_bad = verify_phase15_output(spec, _fake_resp(json.dumps(bad_plan, ensure_ascii=False)))
    assert res_bad.passed is False


def test_policy_audit_and_sre_calc_verifiers() -> None:
    tasks = {t.task_id: t for t in load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)}

    # Policy contradiction audit (order-insensitive + fullwidth tolerant)
    policy_ok = {
        "contradiction_count": 3,
        "contradictions": [
            {"clause_a": "第9条", "clause_b": "第３条", "explanation_ja": "L2外部送信禁止と矛盾"},
            {"clause_a": "第4条", "clause_b": "第10条", "explanation_ja": "権限分離と矛盾"},
            {"clause_a": "第11条", "clause_b": "第5条", "explanation_ja": "365日保全と90日削除"},
        ],
        "clean_clauses": ["第1条", "第2条", "第6条", "第7条", "第8条", "第12条"],
    }
    res_pol = verify_phase15_output(
        tasks["p15-hard-ja-policy-audit"],
        _fake_resp(json.dumps(policy_ok, ensure_ascii=False)),
    )
    assert res_pol.passed is True, res_pol.feedback

    # False positive pair should fail
    policy_fp = json.loads(json.dumps(policy_ok))
    policy_fp["contradictions"].append(
        {"clause_a": "第2条", "clause_b": "第3条", "explanation_ja": "誤検知"}
    )
    res_pol_fp = verify_phase15_output(
        tasks["p15-hard-ja-policy-audit"],
        _fake_resp(json.dumps(policy_fp, ensure_ascii=False)),
    )
    assert res_pol_fp.passed is False

    # SRE capacity & SLA math
    sre_ok = {
        "active_nodes": 5,
        "daily_local_capacity": 9600,
        "daily_overflow_requests": 960,
        "monthly_cloud_cost_jpy": 16320,
        "allowed_downtime_min": 43.2,
        "total_downtime_min": 45.0,
        "remaining_error_budget_min": -1.8,
        "sla_breached": True,
        "recommended_action": "freeze_feature_releases",
        "summary_ja": "残りエラーバジェットが-1.8分でSLA違反のため機能リリースを凍結する。",
    }
    res_sre = verify_phase15_output(
        tasks["p15-hard-sre-rca-calc"],
        _fake_resp(json.dumps(sre_ok, ensure_ascii=False)),
    )
    assert res_sre.passed is True, res_sre.feedback


def test_phase15_gate_evaluator_and_isolation_invariants() -> None:
    go = evaluate_phase15_gates(
        inkling_decode_tok_s=15.2,
        inkling_swap_delta_mib=120.0,
        inkling_disk_write_mb=420.0,
        inkling_office_pass_rate=1.0,
        inkling_hard_pass_rate=0.8,
        inkling_hard_quality=0.92,
        baseline_4b_hard_pass_rate=0.4,
        baseline_4b_hard_quality=0.65,
        swap_converged=True,
    )
    assert go["overall_go"] is True
    assert go["verdict"] == "GO_OPTION_A"

    nogo_speed = evaluate_phase15_gates(
        inkling_decode_tok_s=9.4,
        inkling_swap_delta_mib=50.0,
        inkling_disk_write_mb=300.0,
        inkling_office_pass_rate=1.0,
        inkling_hard_pass_rate=0.8,
        inkling_hard_quality=0.90,
        baseline_4b_hard_pass_rate=0.4,
        baseline_4b_hard_quality=0.65,
        swap_converged=True,
    )
    assert nogo_speed["overall_go"] is False
    assert nogo_speed["gates"]["decode_speed"]["passed"] is False

    conds = build_default_conditions()
    for cond in conds.values():
        cmd_str = " ".join(cond.cmd)
        assert "127.0.0.1" in cmd_str
        assert "18080" in cmd_str
        assert "/opt/homebrew/bin/llama-server" not in cmd_str
        assert cond.env_overrides["HF_HOME"].startswith("/Volumes/SSD480/aar-eval/")
