"""Local OpenAI-compatible HTTP gateway for AOI Adaptive Runtime (AAR).

Exposes ``http://127.0.0.1:18090/v1`` so coding and office agents (OpenCode,
Hermes, Pi, Codex, Python OpenAI SDK) can route requests through:
1. ``AdaptiveComputeScheduler`` (``max_concurrency=1`` on M1 16GB + priority queue)
2. ``ContextCompiler`` + ``CacheCoordinator`` (optional via ``X-AAR-Session-Id``)
3. ``CapabilityRouter`` (auto ``enable_thinking`` + 3-tier routing)
4. Optional ``RuntimeManager`` (exclusive Tier-1/Tier-2 local subprocess lifecycle)
5. Upstream runtime adapter with deterministic **Tool-Call schema type coercion**
6. ``MemoryGovernor`` & live telemetry via ``GET /aar/status``

Security invariants:
- Strictly refuses non-loopback bind hosts (e.g. ``0.0.0.0``) unless BOTH
  ``allow_non_loopback=True`` AND a non-empty ``api_key`` are provided.
- Never logs API keys or Authorization headers.
- Enforces body size caps and per-request timeouts.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from aar import __version__
from aar.adapters.base import (
    AdapterError,
    CompletionRequest,
    CompletionResponse,
    Message,
    RuntimeAdapter,
)
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.adapters.tool_coercer import coerce_tool_calls
from aar.cache_coordinator import CacheCoordinator
from aar.config import AARConfig, is_loopback_host
from aar.context_compiler import ContextCompiler, ContextStore
from aar.memory_governor import MemoryGovernor
from aar.router import CapabilityRouter
from aar.router.policy import build_thinking_extra_body
from aar.runtime import RuntimeManager
from aar.scheduler import (
    AdaptiveComputeScheduler,
    QueueFullError,
    QueueTimeoutError,
)

MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB safety cap


def _extract_message_content(raw_content: Any) -> str:
    """Normalize OpenAI string or multi-part content arrays into plain text."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(raw_content)


def _parse_optional_bool_header(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return None


def _parse_optional_int_header(raw: str | None, default: int = 0) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_reasoning_effort_thinking(raw: Any) -> bool | None:
    """Map OpenAI/Hermes ``reasoning_effort`` to AAR ``enable_thinking`` override."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"none", "off", "false", "0", "minimal"}:
        return False
    if val in {"low", "medium", "high", "xhigh", "max", "ultra"}:
        return True
    return None


def _classify_remote_error(exc: AdapterError) -> tuple[str, str]:
    """Return ``(header_safe_reason, sanitized_detail)`` for a Tier-2 remote failure."""
    if exc.status_code is not None:
        reason = f"tier2_remote_http_{exc.status_code}"
    else:
        msg_lower = str(exc).lower()
        if "timed out" in msg_lower or "timeout" in msg_lower:
            reason = "tier2_remote_timeout"
        else:
            reason = "tier2_remote_unreachable"
    detail = " ".join(str(exc).split())[:240]
    return reason, detail


def _format_openai_chat_completion(
    response: CompletionResponse,
    *,
    completion_id: str,
    created_ts: int,
    aar_meta: dict[str, Any],
) -> dict[str, Any]:
    """Serialize ``CompletionResponse`` into standard OpenAI chat.completion JSON."""
    effective_finish = (
        "tool_calls"
        if response.tool_calls and response.finish_reason == "stop"
        else response.finish_reason
    )
    message_obj: dict[str, Any] = {
        "role": "assistant",
        "content": response.text if (response.text or not response.tool_calls) else None,
    }
    if response.tool_calls:
        message_obj["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in response.tool_calls
        ]

    reasoning = response.raw_metadata.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        message_obj["reasoning_content"] = reasoning

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": response.model,
        "choices": [
            {
                "index": 0,
                "message": message_obj,
                "finish_reason": effective_finish,
            }
        ],
        "usage": {
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.prompt_tokens + response.completion_tokens,
        },
        "aar": aar_meta,
    }


def _format_openai_sse_chunks(
    response: CompletionResponse,
    *,
    completion_id: str,
    created_ts: int,
) -> list[bytes]:
    """Format a normalized completion into standard OpenAI SSE chunks + ``[DONE]``."""
    chunks: list[bytes] = []
    effective_finish = (
        "tool_calls"
        if response.tool_calls and response.finish_reason == "stop"
        else response.finish_reason
    )

    def _encode(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    # Role delta
    chunks.append(
        _encode(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": response.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            }
        )
    )

    if response.text:
        chunks.append(
            _encode(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": response.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": response.text},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )

    if response.tool_calls:
        delta_tcs = [
            {
                "index": idx,
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for idx, tc in enumerate(response.tool_calls)
        ]
        chunks.append(
            _encode(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": response.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": delta_tcs},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )

    # Final chunk with finish_reason + usage
    chunks.append(
        _encode(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": response.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": effective_finish,
                    }
                ],
                "usage": {
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "total_tokens": response.prompt_tokens + response.completion_tokens,
                },
            }
        )
    )
    chunks.append(b"data: [DONE]\n\n")
    return chunks


class AARGateway:
    """Stateful request pipeline backing the local OpenAI-compatible HTTP gateway."""

    def __init__(
        self,
        *,
        adapter: RuntimeAdapter,
        config: AARConfig | None = None,
        scheduler: AdaptiveComputeScheduler | None = None,
        router: CapabilityRouter | None = None,
        context_compiler: ContextCompiler | None = None,
        cache_coordinator: CacheCoordinator | None = None,
        memory_governor: MemoryGovernor | None = None,
        runtime_manager: RuntimeManager | None = None,
        tier2_local_adapter: RuntimeAdapter | None = None,
        tier2_remote_adapter: RuntimeAdapter | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config = config or AARConfig()
        self.adapter = adapter
        self.tier2_local_adapter = tier2_local_adapter
        self.tier2_remote_adapter = tier2_remote_adapter
        self.api_key = api_key if api_key is not None else self.config.gateway_api_key

        self.memory_governor = memory_governor or MemoryGovernor(
            memory_budget_gib=self.config.memory_budget_gib,
            max_swap_delta_mib=self.config.max_swap_delta_mib,
            sustained_growth_samples=self.config.sustained_swap_growth_samples,
        )
        self.memory_governor.record_baseline()

        self.cache_coordinator = cache_coordinator or CacheCoordinator()
        self.context_compiler = context_compiler or ContextCompiler(
            store=ContextStore(":memory:"),
            cache_coordinator=self.cache_coordinator,
        )
        self.scheduler = scheduler or AdaptiveComputeScheduler(
            hardware_profile=self.config.hardware_profile,
            max_concurrency=self.config.max_concurrency,
            max_queue_depth=self.config.max_queue_depth,
            default_timeout_sec=self.config.request_timeout_sec,
        )
        self.router = router or CapabilityRouter(
            primary_model=self.config.tier1_model,
            tier2_local_enabled=self.config.tier2_local_enabled,
            tier2_local_model=self.config.tier2_local_model,
            tier2_remote_enabled=bool(
                self.tier2_remote_adapter or self.config.tier2_remote_base_url
            ),
            tier2_remote_model=self.config.tier2_remote_model,
            thinking_param_modes={"tier2_remote": self.config.tier2_remote_thinking_mode},
            memory_governor=self.memory_governor,
            tier2_max_pressure_pct=self.config.tier2_local_max_pressure_pct,
            tier2_min_free_swap_mib=self.config.tier2_local_min_free_swap_mib,
            auto_escalate_deep_reasoning=self.config.auto_escalate_deep_reasoning,
        )
        self.runtime_manager = runtime_manager

        self._stats_lock = threading.Lock()
        self._active_tier: str = "tier1_local"
        self._total_requests = 0
        self._failed_requests = 0
        self._coerced_tool_calls = 0
        self._coerced_fields_total = 0
        self._tier_counts: dict[str, int] = {
            "tier1_local": 0,
            "tier2_local_burst": 0,
            "tier2_remote": 0,
        }
        self._thinking_enabled_count = 0
        self._thinking_disabled_count = 0
        self._remote_fallback_count = 0
        self._last_remote_error: str | None = None
        self._latest_telemetry: dict[str, Any] = {}

    def verify_auth(self, authorization_header: str | None) -> bool:
        """Verify optional Bearer API key using constant-time comparison."""
        if not self.api_key:
            return True
        if not authorization_header:
            return False
        prefix = "Bearer "
        if not authorization_header.startswith(prefix):
            return False
        supplied = authorization_header[len(prefix) :].strip()
        return hmac.compare_digest(supplied, self.api_key)

    def list_models(self) -> dict[str, Any]:
        """Return OpenAI-compatible ``GET /v1/models`` response."""
        models: list[dict[str, Any]] = []
        seen: set[str] = set()

        if isinstance(self.adapter, OpenAICompatAdapter):
            for entry in self.adapter.list_models():
                mid = str(entry.get("id", ""))
                if mid and mid not in seen:
                    seen.add(mid)
                    models.append(entry)

        now_ts = int(time.time())
        defaults = [self.config.tier1_model, self.config.default_model]
        if self.config.tier2_local_enabled and self.config.tier2_local_model:
            defaults.append(self.config.tier2_local_model)
        if self.config.tier2_remote_model:
            defaults.append(self.config.tier2_remote_model)

        for model_id in defaults:
            if model_id and model_id not in seen:
                seen.add(model_id)
                models.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "aar-local",
                    }
                )

        return {"object": "list", "data": models}

    def handle_chat_completions(
        self,
        body: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any] | list[bytes], dict[str, str], bool]:
        """Process a ``POST /v1/chat/completions`` payload.

        Returns ``(http_status, payload_or_sse_chunks, extra_headers, is_stream)``.
        """
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            return (
                int(HTTPStatus.BAD_REQUEST),
                {
                    "error": {
                        "message": "'messages' must be a non-empty list",
                        "type": "invalid_request_error",
                    }
                },
                {},
                False,
            )

        messages: list[Message] = []
        for entry in raw_messages:
            if not isinstance(entry, dict):
                return (
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "message": "Each message must be an object",
                            "type": "invalid_request_error",
                        }
                    },
                    {},
                    False,
                )
            role = str(entry.get("role", "user"))
            if role == "developer":
                role = "system"
            elif role not in {"system", "user", "assistant", "tool"}:
                role = "user"
            content = _extract_message_content(entry.get("content"))
            raw_tool_calls = entry.get("tool_calls")
            msg_tool_calls = (
                [tc for tc in raw_tool_calls if isinstance(tc, dict)]
                if isinstance(raw_tool_calls, list) and raw_tool_calls
                else None
            )
            raw_tc_id = entry.get("tool_call_id")
            msg_tc_id = str(raw_tc_id) if isinstance(raw_tc_id, str) and raw_tc_id else None
            raw_name = entry.get("name")
            msg_name = str(raw_name) if isinstance(raw_name, str) and raw_name else None
            messages.append(
                Message(
                    role=role,
                    content=content,
                    tool_calls=msg_tool_calls,
                    tool_call_id=msg_tc_id,
                    name=msg_name,
                )
            )

        requested_model = body.get("model")
        model_str = (
            str(requested_model)
            if isinstance(requested_model, str) and requested_model
            else None
        )
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
        max_tokens = max(1, min(32768, max_tokens))
        temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.0)
        temperature = max(0.0, min(2.0, temperature))
        raw_top_p = body.get("top_p")
        top_p = max(0.0, min(1.0, float(raw_top_p))) if raw_top_p is not None else None
        raw_stop = body.get("stop")
        stop = raw_stop if isinstance(raw_stop, (str, list)) else None
        raw_rf = body.get("response_format")
        response_format = raw_rf if isinstance(raw_rf, dict) else None
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        raw_tc = body.get("tool_choice")
        tool_choice = raw_tc if isinstance(raw_tc, (str, dict)) else None
        is_stream = bool(body.get("stream", False))

        # Collect caller extra_body / chat_template_kwargs
        caller_extra: dict[str, Any] = {}
        if isinstance(body.get("extra_body"), dict):
            caller_extra.update(body["extra_body"])
        if isinstance(body.get("chat_template_kwargs"), dict):
            caller_extra["chat_template_kwargs"] = dict(body["chat_template_kwargs"])

        meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        session_id = hdrs.get("x-aar-session-id") or (
            str(meta["session_id"]) if meta.get("session_id") else None
        )
        priority = _parse_optional_int_header(hdrs.get("x-aar-priority"), default=0)
        requested_tier = hdrs.get("x-aar-tier") or (
            str(meta["tier"]) if meta.get("tier") else None
        )
        explicit_thinking = _parse_optional_bool_header(hdrs.get("x-aar-thinking"))
        if explicit_thinking is None:
            explicit_thinking = _parse_reasoning_effort_thinking(body.get("reasoning_effort"))
        category = hdrs.get("x-aar-category") or (
            str(meta["category"]) if meta.get("category") else None
        )
        max_ctx_tokens = _parse_optional_int_header(
            hdrs.get("x-aar-max-context-tokens"), default=2048
        )

        # Optional ContextCompiler session compression
        prefix_cache_hit = False
        prefix_hash = ""
        tokens_saved = 0
        compiled_messages = messages
        if session_id:
            compiled = self.context_compiler.compile_messages(
                messages,
                session_id=session_id,
                max_context_tokens=max(256, max_ctx_tokens),
            )
            compiled_messages = compiled.messages
            prefix_cache_hit = compiled.prefix_cache_hit
            prefix_hash = compiled.prefix_hash
            tokens_saved = compiled.tokens_saved

        # Route tier + thinking mode
        route = self.router.route_request(
            messages=compiled_messages,
            tools=tools,
            response_format=response_format,
            category=category,
            requested_tier=requested_tier,
            explicit_enable_thinking=explicit_thinking,
            extra_body=caller_extra,
            requested_model=model_str,
        )

        def _execute_inference() -> tuple[
            CompletionResponse,
            str,
            list[dict[str, Any]],
            str | None,
            str | None,
        ]:
            effective_tier = route.tier
            effective_model = route.model
            effective_extra_body = dict(route.extra_body)
            fallback_from = route.fallback_from
            fallback_reason: str | None = None

            # Optional exclusive RuntimeManager lifecycle check
            if self.runtime_manager is not None:
                switch = self.runtime_manager.ensure_tier(effective_tier)
                if not switch.admitted and switch.fallback_tier != "none":
                    fallback_from = effective_tier
                    fallback_reason = switch.reason
                    effective_tier = switch.fallback_tier
                    if effective_tier == "tier1_local":
                        effective_model = self.config.tier1_model
                    elif effective_tier == "tier2_remote" and self.config.tier2_remote_model:
                        effective_model = self.config.tier2_remote_model
                    fallback_mode = self.router.thinking_param_modes.get(
                        effective_tier, "chat_template_kwargs"
                    )
                    effective_extra_body = build_thinking_extra_body(
                        enable_thinking=route.enable_thinking,
                        thinking_param_mode=fallback_mode,
                        base_extra_body=caller_extra,
                    )

            chosen_adapter = self._select_adapter_for_tier(effective_tier)
            req = CompletionRequest(
                messages=compiled_messages,
                model=effective_model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                timeout_sec=self.config.request_timeout_sec,
                extra_body=effective_extra_body,
                metadata=dict(meta),
            )
            try:
                resp = chosen_adapter.generate(req)
            except AdapterError as remote_exc:
                if effective_tier != "tier2_remote":
                    raise
                # Resilient ADR-001 Option C failover: if remote peer is sleeping,
                # unreachable, 401/403/404, 5xx, or times out, fall back cleanly to Tier-1 local.
                fb_reason, detail = _classify_remote_error(remote_exc)
                with self._stats_lock:
                    self._remote_fallback_count += 1
                    self._last_remote_error = f"{fb_reason}: {detail}"
                fallback_from = "tier2_remote"
                fallback_reason = fb_reason
                effective_tier = "tier1_local"
                effective_model = self.config.tier1_model
                if self.runtime_manager is not None:
                    self.runtime_manager.ensure_tier("tier1_local")
                tier1_mode = self.router.thinking_param_modes.get(
                    "tier1_local", "chat_template_kwargs"
                )
                tier1_extra = build_thinking_extra_body(
                    enable_thinking=route.enable_thinking,
                    thinking_param_mode=tier1_mode,
                    base_extra_body=caller_extra,
                )
                fallback_req = CompletionRequest(
                    messages=compiled_messages,
                    model=effective_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    timeout_sec=self.config.request_timeout_sec,
                    extra_body=tier1_extra,
                    metadata=dict(meta),
                )
                resp = self.adapter.generate(fallback_req)

            # Guarantee tool-call schema coercion even if adapter did not coerce internally
            coerced_fields = list(resp.raw_metadata.get("coerced_fields") or [])
            if resp.tool_calls and tools and not coerced_fields:
                coerced_calls, newly_coerced = coerce_tool_calls(resp.tool_calls, tools)
                resp.tool_calls = coerced_calls
                if newly_coerced:
                    coerced_fields = newly_coerced
                    resp.raw_metadata["coerced_fields"] = coerced_fields

            return resp, effective_tier, coerced_fields, fallback_from, fallback_reason

        try:
            (
                response,
                effective_tier,
                coerced_fields,
                effective_fallback_from,
                effective_fallback_reason,
            ), sched_metrics = self.scheduler.execute_with_metrics(
                _execute_inference,
                priority=priority,
                timeout_sec=self.config.request_timeout_sec,
            )
        except QueueFullError as exc:
            with self._stats_lock:
                self._failed_requests += 1
            return (
                int(HTTPStatus.TOO_MANY_REQUESTS),
                {"error": {"message": str(exc), "type": "rate_limit_error"}},
                {},
                False,
            )
        except QueueTimeoutError as exc:
            with self._stats_lock:
                self._failed_requests += 1
            return (
                int(HTTPStatus.GATEWAY_TIMEOUT),
                {"error": {"message": str(exc), "type": "timeout_error"}},
                {},
                False,
            )
        except AdapterError as exc:
            with self._stats_lock:
                self._failed_requests += 1
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                return (
                    int(exc.status_code),
                    {"error": {"message": str(exc), "type": "invalid_request_error"}},
                    {},
                    False,
                )
            return (
                int(HTTPStatus.BAD_GATEWAY),
                {"error": {"message": str(exc), "type": "upstream_error"}},
                {},
                False,
            )

        # Persist completed turn in session memory when session tracking is active
        if session_id:
            last_user = next(
                (m.content for m in reversed(messages) if m.role == "user"),
                "",
            )
            self.context_compiler.record_turn(
                session_id,
                user_text=last_user,
                assistant_text=response.text,
            )

        # Sample MemoryGovernor and update throttle state + telemetry
        gov_decision = self.memory_governor.sample()
        self.scheduler.set_throttled(gov_decision.action in {"throttle", "shed_load"})

        coerced_call_ids = {entry["call_id"] for entry in coerced_fields}
        resolved_fallback_reason = effective_fallback_reason or (
            route.reason if effective_fallback_from else None
        )
        aar_meta: dict[str, Any] = {
            "tier": effective_tier,
            "task_kind": route.task_kind,
            "enable_thinking": route.enable_thinking,
            "thinking_overridden": route.thinking_overridden,
            "fallback_from": effective_fallback_from,
            "fallback_reason": resolved_fallback_reason,
            "coerced_fields": coerced_fields,
            "prefix_cache_hit": prefix_cache_hit,
            "prefix_hash": prefix_hash or None,
            "tokens_saved": tokens_saved,
            "queue_wait_ms": sched_metrics.queue_wait_ms,
            "ttft_ms": response.ttft_ms,
            "decode_tok_s": response.decode_tok_s,
            "governor_action": gov_decision.action,
        }

        with self._stats_lock:
            self._active_tier = effective_tier
            self._total_requests += 1
            self._tier_counts[effective_tier] = self._tier_counts.get(effective_tier, 0) + 1
            if route.enable_thinking:
                self._thinking_enabled_count += 1
            else:
                self._thinking_disabled_count += 1
            self._coerced_fields_total += len(coerced_fields)
            self._coerced_tool_calls += len(coerced_call_ids)
            self._latest_telemetry = {
                "model": response.model,
                "tier": effective_tier,
                "task_kind": route.task_kind,
                "enable_thinking": route.enable_thinking,
                "fallback_from": effective_fallback_from,
                "fallback_reason": resolved_fallback_reason,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "ttft_ms": response.ttft_ms,
                "prefill_tok_s": response.prefill_tok_s,
                "decode_tok_s": response.decode_tok_s,
                "wall_time_ms": response.wall_time_ms,
                "queue_wait_ms": sched_metrics.queue_wait_ms,
                "coerced_field_count": len(coerced_fields),
                "tokens_saved": tokens_saved,
            }

        resp_headers = {
            "X-AAR-Tier": effective_tier,
            "X-AAR-Thinking": "true" if route.enable_thinking else "false",
            "X-AAR-Coerced-Fields": str(len(coerced_fields)),
        }
        if effective_fallback_from:
            resp_headers["X-AAR-Fallback-From"] = effective_fallback_from
        if resolved_fallback_reason:
            resp_headers["X-AAR-Fallback-Reason"] = resolved_fallback_reason
        completion_id = f"chatcmpl-aar-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if is_stream:
            sse_chunks = _format_openai_sse_chunks(
                response,
                completion_id=completion_id,
                created_ts=created_ts,
            )
            return int(HTTPStatus.OK), sse_chunks, resp_headers, True

        openai_body = _format_openai_chat_completion(
            response,
            completion_id=completion_id,
            created_ts=created_ts,
            aar_meta=aar_meta,
        )
        return int(HTTPStatus.OK), openai_body, resp_headers, False

    def status_snapshot(self) -> dict[str, Any]:
        """Return structured live telemetry for ``GET /aar/status`` (no secrets)."""
        gov_summary = self.memory_governor.summary()
        pressure_pct, free_swap_mib = self.memory_governor.read_pressure_snapshot()
        sched_stats = self.scheduler.stats()
        cache_stats = self.cache_coordinator.stats()

        with self._stats_lock:
            active_tier = (
                self.runtime_manager.active_tier
                if self.runtime_manager is not None
                and self.runtime_manager.active_tier != "stopped"
                else self._active_tier
            )
            return {
                "service": "aar-gateway",
                "version": __version__,
                "active_tier": active_tier,
                "hardware_profile": self.config.hardware_profile,
                "max_concurrency": sched_stats.max_concurrency,
                "tier1_context_tokens": self.config.tier1_context_tokens,
                "tier1_idle_unload_min": self.config.tier1_idle_unload_min,
                "request_timeout_sec": self.config.request_timeout_sec,
                "requests": {
                    "total": self._total_requests,
                    "failed": self._failed_requests,
                },
                "scheduler": sched_stats.model_dump(),
                "cache": cache_stats,
                "tool_coercion": {
                    "coerced_tool_calls": self._coerced_tool_calls,
                    "coerced_fields_total": self._coerced_fields_total,
                },
                "context_compiler": {
                    "sessions_compiled": self.context_compiler.sessions_compiled,
                    "total_tokens_saved": self.context_compiler.total_tokens_saved,
                },
                "routing": {
                    "tier_counts": dict(self._tier_counts),
                    "thinking_enabled_count": self._thinking_enabled_count,
                    "thinking_disabled_count": self._thinking_disabled_count,
                    "auto_escalate_deep_reasoning": self.router.auto_escalate_deep_reasoning,
                    "remote_fallback_count": self._remote_fallback_count,
                    "last_remote_error": self._last_remote_error,
                },
                "tier2_remote": {
                    "configured": bool(
                        self.tier2_remote_adapter or self.config.tier2_remote_base_url
                    ),
                    "base_url": self.config.tier2_remote_base_url,
                    "model": self.config.tier2_remote_model,
                    "thinking_mode": self.router.thinking_param_modes.get("tier2_remote", "none"),
                    "auth_configured": bool(
                        self.config.tier2_remote_api_key or self.config.tier2_remote_api_key_file
                    ),
                    "remote_fallback_count": self._remote_fallback_count,
                    "last_remote_error": self._last_remote_error,
                },
                "memory": {
                    "peak_rss_mib": gov_summary.peak_rss_mib,
                    "budget_mib": gov_summary.budget_mib,
                    "baseline_swap_mib": gov_summary.baseline_swap_mib,
                    "latest_swap_mib": gov_summary.latest_swap_mib,
                    "free_swap_mib": free_swap_mib,
                    "max_swap_delta_mib": gov_summary.max_swap_delta_mib,
                    "memory_pressure_pct": pressure_pct,
                    "sustained_swap_growth": gov_summary.sustained_swap_growth,
                    "budget_breached": gov_summary.budget_breached,
                },
                "runtime_manager": (
                    self.runtime_manager.status().model_dump()
                    if self.runtime_manager is not None
                    else None
                ),
                "latest_telemetry": dict(self._latest_telemetry),
            }

    def show_model_info(self, model_name: str | None = None) -> dict[str, Any]:
        """Return Ollama-compatible ``POST /api/show`` metadata for context discovery."""
        resolved = model_name or self.config.tier1_model
        ctx_len = int(self.config.tier1_context_tokens)
        return {
            "model": resolved,
            "capabilities": ["completion", "tools"],
            "model_info": {
                "general.architecture": "qwen35",
                "qwen35.context_length": ctx_len,
            },
            "details": {
                "family": "qwen3.5",
                "quantization_level": "4bit",
            },
        }

    def close(self) -> None:
        self.adapter.close()
        if self.tier2_local_adapter is not None:
            self.tier2_local_adapter.close()
        if self.tier2_remote_adapter is not None:
            self.tier2_remote_adapter.close()
        if self.runtime_manager is not None:
            self.runtime_manager.stop_all()
        self.context_compiler.store.close()

    def _select_adapter_for_tier(self, tier: str) -> RuntimeAdapter:
        if tier == "tier2_remote" and self.tier2_remote_adapter is not None:
            return self.tier2_remote_adapter
        if tier == "tier2_local_burst" and self.tier2_local_adapter is not None:
            return self.tier2_local_adapter
        return self.adapter


def _make_handler_class(gateway: AARGateway) -> type[BaseHTTPRequestHandler]:
    class _AARRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress raw access logs so Authorization headers / user prompts never leak
            return None

        def _send_json(
            self,
            status: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body_bytes)

        def _send_sse(
            self,
            status: int,
            chunks: list[bytes],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body_bytes = b"".join(chunks)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body_bytes)

        def _require_auth(self) -> bool:
            if not gateway.verify_auth(self.headers.get("Authorization")):
                self._send_json(
                    int(HTTPStatus.UNAUTHORIZED),
                    {
                        "error": {
                            "message": "Invalid or missing Bearer API key",
                            "type": "authentication_error",
                        }
                    },
                )
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "aar-gateway",
                        "version": __version__,
                    },
                )
                return

            if not self._require_auth():
                return

            if path == "/v1/models":
                self._send_json(int(HTTPStatus.OK), gateway.list_models())
                return

            if path == "/aar/status":
                self._send_json(int(HTTPStatus.OK), gateway.status_snapshot())
                return

            self._send_json(
                int(HTTPStatus.NOT_FOUND),
                {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}},
            )

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            if not self._require_auth():
                return

            if path not in {"/v1/chat/completions", "/api/show"}:
                self._send_json(
                    int(HTTPStatus.NOT_FOUND),
                    {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}},
                )
                return

            raw_len = self.headers.get("Content-Length")
            try:
                content_len = int(raw_len) if raw_len is not None else 0
            except ValueError:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "message": "Invalid Content-Length header",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            if content_len <= 0:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "message": "Request body is required",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            if content_len > MAX_REQUEST_BODY_BYTES:
                self._send_json(
                    int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                    {
                        "error": {
                            "message": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            raw_bytes = self.rfile.read(content_len)
            try:
                body = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "message": f"Malformed JSON body: {exc}",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            if not isinstance(body, dict):
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "message": "JSON root must be an object",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            if path == "/api/show":
                req_name = body.get("name") or body.get("model")
                self._send_json(
                    int(HTTPStatus.OK),
                    gateway.show_model_info(str(req_name) if isinstance(req_name, str) else None),
                )
                return

            req_headers = {k: v for k, v in self.headers.items()}
            status, result, extra_headers, is_stream = gateway.handle_chat_completions(
                body,
                headers=req_headers,
            )
            if is_stream and isinstance(result, list):
                self._send_sse(status, result, extra_headers)
            elif isinstance(result, dict):
                self._send_json(status, result, extra_headers)

    return _AARRequestHandler


def validate_gateway_bind(
    host: str,
    *,
    allow_non_loopback: bool = False,
    api_key: str | None = None,
) -> str:
    """Enforce strict loopback-only bind policy unless explicitly overridden with an API key."""
    cleaned = host.strip()
    if not is_loopback_host(cleaned):
        if not allow_non_loopback:
            raise ValueError(
                f"Refusing to bind AAR gateway to non-loopback host {cleaned!r}. "
                "Use 127.0.0.1/localhost/::1, or pass allow_non_loopback=True "
                "with a non-empty api_key."
            )
        if not api_key or not api_key.strip():
            raise ValueError(
                f"Refusing to bind AAR gateway to non-loopback host {cleaned!r} without an API key."
            )
    return cleaned


class AARGatewayServer:
    """Threaded HTTP server hosting ``AARGateway`` on loopback (or explicit authenticated host)."""

    def __init__(
        self,
        gateway: AARGateway,
        *,
        host: str = "127.0.0.1",
        port: int = 18090,
        allow_non_loopback: bool = False,
    ) -> None:
        validated_host = validate_gateway_bind(
            host,
            allow_non_loopback=allow_non_loopback,
            api_key=gateway.api_key,
        )
        self.gateway = gateway
        self.host = validated_host
        self._requested_port = port
        handler_cls = _make_handler_class(gateway)
        self._httpd = ThreadingHTTPServer((self.host, self._requested_port), handler_cls)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_forever(self) -> None:
        """Block and serve HTTP requests until ``shutdown()`` or interrupt."""
        self._httpd.serve_forever(poll_interval=0.25)

    def start_background(self) -> None:
        """Start serving in a daemon thread (useful for tests and embedded usage)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="aar-gateway-http",
            daemon=True,
        )
        self._thread.start()

    def shutdown(self) -> None:
        """Stop HTTP server and close underlying adapters/stores."""
        if self._thread is not None and self._thread.is_alive():
            self._httpd.shutdown()
            self._thread.join(timeout=3.0)
        self._thread = None
        self._httpd.server_close()
        self.gateway.close()

    def __enter__(self) -> AARGatewayServer:
        self.start_background()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()


__all__ = [
    "AARGateway",
    "AARGatewayServer",
    "MAX_REQUEST_BODY_BYTES",
    "validate_gateway_bind",
]
