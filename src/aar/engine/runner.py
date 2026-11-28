"""Agent Execution Engine — bounded execute / verify / fix loop with timeouts & retry caps."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from aar.adapters.base import (
    AdapterError,
    CompletionRequest,
    CompletionResponse,
    Message,
    RuntimeAdapter,
)
from aar.cache_coordinator import CacheCoordinator
from aar.config import AARConfig
from aar.context_compiler.store import ContextStore
from aar.memory_governor.governor import GovernorSummary, MemoryGovernor
from aar.router import CapabilityRouter


class AgentTask(BaseModel):
    """Single unit of agent work executed by ``AgentEngine``."""

    task_id: str
    prompt: str
    system_prompt: str = "You are AOI Adaptive Runtime (AAR), a precise local agent."
    category: str = "general"
    model: str | None = None
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    target_context_tokens: int = Field(default=4096, ge=64, le=131072)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Result of verifying a single agent step output."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    feedback: str = ""


VerifierFn = Callable[[AgentTask, CompletionResponse], VerificationResult]


class StepTrace(BaseModel):
    """Observability trace for one execute/verify iteration."""

    step: int
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    wall_time_ms: float = 0.0
    verified: bool = False
    score: float = 0.0
    feedback: str = ""
    error: str | None = None
    governor_action: str = "ok"


class ExecutionResult(BaseModel):
    """Final outcome of a bounded ``AgentEngine.run`` invocation."""

    task_id: str
    success: bool
    final_output: str = ""
    model: str
    attempts: int
    quality_score: float = Field(ge=0.0, le=1.0)
    total_wall_time_ms: float = Field(ge=0.0)
    ttft_ms: float = Field(ge=0.0)
    prefill_tok_s: float = Field(ge=0.0)
    decode_tok_s: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    prefix_cache_hit: bool = False
    aborted_reason: str | None = None
    traces: list[StepTrace] = Field(default_factory=list)
    memory_summary: GovernorSummary | None = None


def _default_verifier(_task: AgentTask, response: CompletionResponse) -> VerificationResult:
    passed = bool(response.text.strip()) or bool(response.tool_calls)
    return VerificationResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        feedback="ok" if passed else "Empty output",
    )


class AgentEngine:
    """Executes tasks in a strictly bounded execute / verify / fix loop."""

    def __init__(
        self,
        adapter: RuntimeAdapter,
        config: AARConfig | None = None,
        *,
        context_store: ContextStore | None = None,
        memory_governor: MemoryGovernor | None = None,
        cache_coordinator: CacheCoordinator | None = None,
        router: CapabilityRouter | None = None,
    ) -> None:
        self.adapter = adapter
        self.config = config or AARConfig()
        self.context_store = context_store
        self.memory_governor = memory_governor
        self.cache_coordinator = cache_coordinator or CacheCoordinator()
        self.router = router or CapabilityRouter(primary_model=self.config.default_model)

    def run(
        self,
        task: AgentTask,
        *,
        verifier: VerifierFn | None = None,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
    ) -> ExecutionResult:
        """Execute ``task`` with bounded retries, wall-clock timeout, and memory checks."""
        verify = verifier or _default_verifier
        step_cap = max_steps if max_steps is not None else self.config.max_loop_steps
        if step_cap < 1:
            raise ValueError("max_steps must be >= 1")
        total_timeout_sec = timeout_sec if timeout_sec is not None else self.config.step_timeout_sec
        if total_timeout_sec <= 0:
            raise ValueError("timeout_sec must be > 0")

        start_ts = time.perf_counter()
        deadline = start_ts + total_timeout_sec

        if self.memory_governor is not None and not self.memory_governor.samples:
            self.memory_governor.record_baseline()

        prefix_cache_hit = False
        messages = self._build_initial_messages(task)
        if self.context_store is not None:
            compiled = self.context_store.compile_context(
                task.prompt,
                max_tokens=max(512, task.target_context_tokens // 2),
            )
            prefix_cache_hit = self.cache_coordinator.lookup_or_register(compiled.prefix_hash)
            messages = self._build_messages_from_compiled(
                task,
                compiled.render_system_prefix(),
                compiled.render_retrieved_context(),
            )

        traces: list[StepTrace] = []
        last_output = ""
        last_score = 0.0
        last_response: CompletionResponse | None = None
        selected_model = task.model or self.config.default_model
        aborted_reason: str | None = None

        for step in range(1, step_cap + 1):
            remaining_sec = deadline - time.perf_counter()
            if remaining_sec <= 0:
                aborted_reason = f"timeout: exceeded {total_timeout_sec:.2f}s wall-clock cap"
                break

            governor_action = "ok"
            if self.memory_governor is not None:
                decision = self.memory_governor.sample()
                governor_action = decision.action
                if decision.action == "shed_load":
                    aborted_reason = "memory_governor: " + "; ".join(decision.reasons)
                    traces.append(
                        StepTrace(
                            step=step,
                            model=selected_model,
                            error=aborted_reason,
                            governor_action=governor_action,
                        )
                    )
                    break

            route = self.router.select(
                attempt=step,
                last_score=last_score if step > 1 else None,
                prompt=task.prompt,
                messages=messages,
                tools=task.tools,
                response_format=task.response_format,
                category=task.category,
            )
            selected_model = task.model or route.model

            req_timeout = min(self.config.request_timeout_sec, max(0.05, remaining_sec))
            request = CompletionRequest(
                messages=list(messages),
                model=selected_model,
                max_tokens=task.max_tokens,
                temperature=task.temperature,
                response_format=task.response_format,
                tools=task.tools,
                timeout_sec=req_timeout,
                target_context_tokens=task.target_context_tokens,
                extra_body=dict(route.extra_body),
                metadata=dict(task.metadata),
            )

            try:
                response = self.adapter.generate(request)
            except (AdapterError, RuntimeError) as exc:
                traces.append(
                    StepTrace(
                        step=step,
                        model=selected_model,
                        error=str(exc),
                        governor_action=governor_action,
                    )
                )
                if time.perf_counter() >= deadline:
                    aborted_reason = f"timeout: exceeded {total_timeout_sec:.2f}s wall-clock cap"
                    break
                continue

            last_response = response
            last_output = response.text
            verdict = verify(task, response)
            last_score = verdict.score

            traces.append(
                StepTrace(
                    step=step,
                    model=response.model,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    ttft_ms=response.ttft_ms,
                    prefill_tok_s=response.prefill_tok_s,
                    decode_tok_s=response.decode_tok_s,
                    wall_time_ms=response.wall_time_ms,
                    verified=verdict.passed,
                    score=verdict.score,
                    feedback=verdict.feedback,
                    governor_action=governor_action,
                )
            )

            if self.memory_governor is not None:
                post_decision = self.memory_governor.sample()
                if post_decision.action == "shed_load" and not verdict.passed:
                    aborted_reason = "memory_governor: " + "; ".join(post_decision.reasons)
                    break

            if verdict.passed:
                return self._finalize(
                    task=task,
                    success=True,
                    final_output=last_output,
                    model=response.model,
                    quality_score=verdict.score,
                    start_ts=start_ts,
                    last_response=response,
                    prefix_cache_hit=prefix_cache_hit,
                    aborted_reason=None,
                    traces=traces,
                )

            if step < step_cap:
                messages.append(Message(role="assistant", content=response.text))
                messages.append(
                    Message(
                        role="user",
                        content=(
                            f"Verification failed (score={verdict.score:.2f}): {verdict.feedback}. "
                            "Fix the output concisely and satisfy all requirements."
                        ),
                    )
                )

        if aborted_reason is None:
            aborted_reason = f"max_steps_reached: exhausted {step_cap} attempts"

        return self._finalize(
            task=task,
            success=False,
            final_output=last_output,
            model=last_response.model if last_response else selected_model,
            quality_score=last_score,
            start_ts=start_ts,
            last_response=last_response,
            prefix_cache_hit=prefix_cache_hit,
            aborted_reason=aborted_reason,
            traces=traces,
        )

    @staticmethod
    def _build_initial_messages(task: AgentTask) -> list[Message]:
        return [
            Message(role="system", content=task.system_prompt),
            Message(role="user", content=task.prompt),
        ]

    @staticmethod
    def _build_messages_from_compiled(
        task: AgentTask,
        pinned_prefix: str,
        retrieved_context: str,
    ) -> list[Message]:
        system_content = pinned_prefix if pinned_prefix else task.system_prompt
        user_content = (
            f"Reference Context:\n{retrieved_context}\n\nTask:\n{task.prompt}"
            if retrieved_context
            else task.prompt
        )
        return [
            Message(role="system", content=system_content),
            Message(role="user", content=user_content),
        ]

    def _finalize(
        self,
        *,
        task: AgentTask,
        success: bool,
        final_output: str,
        model: str,
        quality_score: float,
        start_ts: float,
        last_response: CompletionResponse | None,
        prefix_cache_hit: bool,
        aborted_reason: str | None,
        traces: list[StepTrace],
    ) -> ExecutionResult:
        total_wall_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
        mem_summary = self.memory_governor.summary() if self.memory_governor is not None else None
        return ExecutionResult(
            task_id=task.task_id,
            success=success,
            final_output=final_output,
            model=model,
            attempts=len(traces),
            quality_score=round(quality_score, 4),
            total_wall_time_ms=max(total_wall_ms, 0.1),
            ttft_ms=last_response.ttft_ms if last_response else 0.0,
            prefill_tok_s=last_response.prefill_tok_s if last_response else 0.0,
            decode_tok_s=last_response.decode_tok_s if last_response else 0.0,
            prompt_tokens=sum(t.prompt_tokens for t in traces),
            completion_tokens=sum(t.completion_tokens for t in traces),
            prefix_cache_hit=prefix_cache_hit,
            aborted_reason=aborted_reason,
            traces=traces,
            memory_summary=mem_summary,
        )
