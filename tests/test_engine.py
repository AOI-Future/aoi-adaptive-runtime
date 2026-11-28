"""Tests for bounded AgentEngine execution loop and OpenAICompatAdapter."""

from __future__ import annotations

import json

import httpx
import pytest

from aar.adapters.base import AdapterError, CompletionRequest, Message
from aar.adapters.mock import MockAdapter
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.config import AARConfig
from aar.engine.runner import AgentEngine, AgentTask, VerificationResult
from aar.memory_governor.governor import MemoryGovernor


def test_engine_verify_fix_loop_succeeds_within_cap() -> None:
    adapter = MockAdapter(
        scripted_responses=[
            "invalid draft without token",
            "FINAL_OK: verified answer",
        ]
    )
    engine = AgentEngine(adapter=adapter, config=AARConfig(max_loop_steps=4))
    task = AgentTask(task_id="t-repair", prompt="Produce FINAL_OK")

    def verifier(_task, resp) -> VerificationResult:
        ok = "FINAL_OK" in resp.text
        return VerificationResult(
            passed=ok,
            score=1.0 if ok else 0.2,
            feedback="ok" if ok else "Missing FINAL_OK marker",
        )

    result = engine.run(task, verifier=verifier)
    assert result.success is True
    assert result.attempts == 2
    assert result.quality_score == 1.0
    assert result.aborted_reason is None


def test_engine_enforces_max_steps_cap() -> None:
    adapter = MockAdapter(scripted_responses=["always wrong"])
    engine = AgentEngine(adapter=adapter, config=AARConfig(max_loop_steps=3))
    task = AgentTask(task_id="t-cap", prompt="Impossible task")

    result = engine.run(
        task,
        verifier=lambda _t, _r: VerificationResult(passed=False, score=0.0, feedback="nope"),
        max_steps=2,
    )
    assert result.success is False
    assert result.attempts == 2
    assert result.aborted_reason is not None
    assert "max_steps_reached" in result.aborted_reason


def test_engine_enforces_timeout_cap() -> None:
    adapter = MockAdapter(scripted_responses=["wrong"], simulated_sleep_sec=0.06)
    engine = AgentEngine(adapter=adapter, config=AARConfig(max_loop_steps=5))
    task = AgentTask(task_id="t-timeout", prompt="Slow loop")

    result = engine.run(
        task,
        verifier=lambda _t, _r: VerificationResult(passed=False, score=0.0, feedback="retry"),
        timeout_sec=0.05,
    )
    assert result.success is False
    assert result.aborted_reason is not None
    assert "timeout" in result.aborted_reason
    assert result.attempts < 5


def test_engine_aborts_when_memory_governor_sheds_load() -> None:
    samples = iter([(500.0, 100.0), (7000.0, 100.0)])  # 7000 MiB > 6 GiB budget
    gov = MemoryGovernor(memory_budget_gib=6.0, sampler=lambda: next(samples))
    gov.record_baseline()

    adapter = MockAdapter()
    engine = AgentEngine(adapter=adapter, memory_governor=gov)
    result = engine.run(AgentTask(task_id="t-oom", prompt="Run task"))

    assert result.success is False
    assert result.aborted_reason is not None
    assert "memory_governor" in result.aborted_reason
    assert adapter.call_count == 0


def test_openai_compat_rejects_non_loopback_by_default() -> None:
    with pytest.raises(ValueError, match="Non-loopback endpoint host"):
        OpenAICompatAdapter(base_url="http://10.0.0.5:18080/v1")


def test_openai_compat_retries_transient_503_and_parses_response() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "local-test"}]})
        if attempts == 1:
            return httpx.Response(503, text="busy")
        body = {
            "model": "local-test",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"status": "ok"}),
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 24},
            "timings": {
                "prompt_ms": 40.0,
                "prompt_per_second": 3000.0,
                "predicted_per_second": 55.0,
            },
        }
        return httpx.Response(200, json=body)

    adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:18080/v1",
        max_retries=2,
        retry_backoff_sec=0.001,
        transport=httpx.MockTransport(handler),
    )
    try:
        req = CompletionRequest(
            messages=[Message(role="user", content="ping")],
            model="local-test",
        )
        resp = adapter.generate(req)
        assert attempts == 2
        assert resp.model == "local-test"
        assert resp.prompt_tokens == 120
        assert resp.completion_tokens == 24
        assert resp.ttft_ms == 40.0
        assert resp.decode_tok_s == 55.0
        assert adapter.healthcheck() is True
    finally:
        adapter.close()


def test_openai_compat_fails_cleanly_after_max_retries() -> None:
    calls = 0

    def always_500(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text="internal error")

    adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:18080/v1",
        max_retries=1,
        retry_backoff_sec=0.001,
        transport=httpx.MockTransport(always_500),
    )
    try:
        with pytest.raises(AdapterError, match="HTTP 500"):
            adapter.generate(
                CompletionRequest(messages=[Message(role="user", content="hi")])
            )
        assert calls == 2  # initial attempt + 1 retry
    finally:
        adapter.close()
