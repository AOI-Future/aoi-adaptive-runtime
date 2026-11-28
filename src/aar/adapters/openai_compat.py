"""OpenAI-compatible HTTP adapter for local runtimes (Kapitsa / MLX-LM / llama.cpp).

Enforces strict loopback-only URL validation by default along with explicit
request timeout, bounded retry caps, and optional SSE streaming for accurate
client-side TTFT / prefill / decode measurement.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from aar.adapters.base import (
    AdapterError,
    CompletionRequest,
    CompletionResponse,
    RuntimeAdapter,
    ToolCall,
)
from aar.adapters.tool_coercer import coerce_tool_calls
from aar.config import validate_endpoint_url

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class OpenAICompatAdapter(RuntimeAdapter):
    """HTTP adapter targeting a local OpenAI-compatible inference endpoint."""

    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18080/v1",
        *,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        connect_timeout_sec: float | None = None,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.25,
        allow_non_loopback: bool = False,
        stream: bool = False,
        extra_body: dict[str, Any] | None = None,
        coerce_tool_args: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        if connect_timeout_sec is not None and connect_timeout_sec <= 0:
            raise ValueError("connect_timeout_sec must be positive")
        if max_retries < 0 or max_retries > 10:
            raise ValueError("max_retries must be within [0, 10]")

        self.base_url = validate_endpoint_url(base_url, allow_non_loopback=allow_non_loopback)
        self.timeout_sec = timeout_sec
        self.connect_timeout_sec = connect_timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.stream = stream
        self.extra_body = dict(extra_body) if extra_body else {}
        self.coerce_tool_args = coerce_tool_args
        self.coerced_tool_calls_total = 0
        self.coerced_fields_total = 0

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self._build_timeout(timeout_sec),
            transport=transport,
        )

    def _build_timeout(self, total_timeout_sec: float) -> httpx.Timeout:
        if self.connect_timeout_sec is not None:
            return httpx.Timeout(
                total_timeout_sec,
                connect=min(total_timeout_sec, self.connect_timeout_sec),
            )
        return httpx.Timeout(total_timeout_sec)

    def close(self) -> None:
        self._client.close()

    def healthcheck(self) -> bool:
        try:
            resp = self._client.get("/models", timeout=min(self.timeout_sec, 5.0))
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        """Query ``GET /models`` on the upstream runtime, returning an empty list on error."""
        try:
            resp = self._client.get("/models", timeout=min(self.timeout_sec, 5.0))
            if resp.status_code != 200:
                return []
            data = resp.json()
            models = data.get("data")
            return list(models) if isinstance(models, list) else []
        except (httpx.HTTPError, ValueError):
            return []

    def generate(self, request: CompletionRequest) -> CompletionResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.to_openai_dict() for m in request.messages],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        if request.tools is not None:
            payload["tools"] = request.tools
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if self.extra_body:
            payload.update(self.extra_body)
        if request.extra_body:
            for key, val in request.extra_body.items():
                if (
                    key == "chat_template_kwargs"
                    and isinstance(val, dict)
                    and isinstance(payload.get("chat_template_kwargs"), dict)
                ):
                    merged_ctk = dict(payload["chat_template_kwargs"])
                    merged_ctk.update(val)
                    payload["chat_template_kwargs"] = merged_ctk
                else:
                    payload[key] = val

        effective_timeout = min(self.timeout_sec, request.timeout_sec)
        if self.stream:
            response = self._generate_streaming(
                payload, fallback_model=request.model, timeout_sec=effective_timeout
            )
        else:
            response = self._generate_non_streaming(
                payload, fallback_model=request.model, timeout_sec=effective_timeout
            )

        if self.coerce_tool_args and response.tool_calls and request.tools:
            coerced_calls, coerced_fields = coerce_tool_calls(response.tool_calls, request.tools)
            response.tool_calls = coerced_calls
            if coerced_fields:
                response.raw_metadata["coerced_fields"] = coerced_fields
                self.coerced_fields_total += len(coerced_fields)
                coerced_ids = {entry["call_id"] for entry in coerced_fields}
                self.coerced_tool_calls_total += len(coerced_ids)

        return response

    def _generate_non_streaming(
        self,
        payload: dict[str, Any],
        *,
        fallback_model: str,
        timeout_sec: float,
    ) -> CompletionResponse:
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self._client.post(
                    "/chat/completions",
                    json=payload,
                    timeout=self._build_timeout(timeout_sec),
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                raise AdapterError(
                    f"Request to {self.base_url}/chat/completions failed after "
                    f"{attempt + 1} attempts: {exc}"
                ) from exc

            wall_time_ms = round((time.perf_counter() - start) * 1000.0, 2)

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                last_error = AdapterError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(self.retry_backoff_sec * (attempt + 1))
                continue

            if resp.status_code >= 400:
                raise AdapterError(
                    f"Runtime returned HTTP {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                )

            data = resp.json()
            return self._parse_response(
                data, fallback_model=fallback_model, wall_time_ms=wall_time_ms
            )

        raise AdapterError(f"Exhausted retries ({self.max_retries}): {last_error}")

    def _generate_streaming(
        self,
        payload: dict[str, Any],
        *,
        fallback_model: str,
        timeout_sec: float,
    ) -> CompletionResponse:
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["stream_options"] = {"include_usage": True}

        last_error: Exception | None = None
        include_stream_options = True

        for attempt in range(self.max_retries + 1):
            req_payload = dict(stream_payload)
            if not include_stream_options:
                req_payload.pop("stream_options", None)

            start = time.perf_counter()
            first_token_ts: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_acc: dict[int, dict[str, str]] = {}
            finish_reason = "stop"
            model_name = fallback_model
            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}
            chunk_count = 0

            try:
                with self._client.stream(
                    "POST",
                    "/chat/completions",
                    json=req_payload,
                    timeout=self._build_timeout(timeout_sec),
                ) as resp:
                    if resp.status_code in {400, 422} and include_stream_options:
                        body_preview = resp.read().decode("utf-8", errors="replace")[:300]
                        if "stream_options" in body_preview.lower():
                            include_stream_options = False
                            continue
                        raise AdapterError(
                            f"Runtime returned HTTP {resp.status_code}: {body_preview}",
                            status_code=resp.status_code,
                        )

                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                        body_preview = resp.read().decode("utf-8", errors="replace")[:200]
                        last_error = AdapterError(f"HTTP {resp.status_code}: {body_preview}")
                        time.sleep(self.retry_backoff_sec * (attempt + 1))
                        continue

                    if resp.status_code >= 400:
                        body_preview = resp.read().decode("utf-8", errors="replace")[:300]
                        raise AdapterError(
                            f"Runtime returned HTTP {resp.status_code}: {body_preview}",
                            status_code=resp.status_code,
                        )

                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("model"):
                            model_name = str(chunk["model"])
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        if chunk.get("timings"):
                            timings = chunk["timings"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}

                        delta_content = delta.get("content")
                        delta_reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        delta_tools = delta.get("tool_calls") or []

                        has_token = bool(delta_content) or bool(delta_reasoning) or bool(
                            delta_tools
                        )
                        if has_token:
                            if first_token_ts is None:
                                first_token_ts = time.perf_counter()
                            chunk_count += 1

                        if delta_content:
                            content_parts.append(str(delta_content))
                        if delta_reasoning:
                            reasoning_parts.append(str(delta_reasoning))
                        for raw_tc in delta_tools:
                            idx = int(raw_tc.get("index", 0))
                            entry = tool_acc.setdefault(
                                idx, {"id": "call_1", "name": "", "arguments": ""}
                            )
                            if raw_tc.get("id"):
                                entry["id"] = str(raw_tc["id"])
                            fn = raw_tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments"] += str(fn["arguments"])
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                raise AdapterError(
                    f"Streaming request to {self.base_url}/chat/completions failed after "
                    f"{attempt + 1} attempts: {exc}"
                ) from exc

            end_ts = time.perf_counter()
            wall_time_ms = round((end_ts - start) * 1000.0, 2)
            client_ttft_ms = (
                round((first_token_ts - start) * 1000.0, 2)
                if first_token_ts is not None
                else wall_time_ms
            )
            decode_sec = (
                max(end_ts - first_token_ts, 1e-6)
                if first_token_ts is not None
                else max(wall_time_ms / 1000.0, 1e-6)
            )

            tool_calls: list[ToolCall] = []
            for idx in sorted(tool_acc):
                entry = tool_acc[idx]
                raw_args = entry["arguments"]
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}
                tool_calls.append(
                    ToolCall(
                        id=entry["id"],
                        name=entry["name"],
                        arguments=parsed_args,
                    )
                )

            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or chunk_count)

            prefill_tok_s = float(timings.get("prompt_per_second") or 0.0)
            decode_tok_s = float(timings.get("predicted_per_second") or 0.0)
            kapitsa_meta = usage.get("kapitsa") if isinstance(usage.get("kapitsa"), dict) else {}
            ttft_ms = float(
                timings.get("prompt_ms")
                or kapitsa_meta.get("prefill_ms")
                or client_ttft_ms
            )

            if prefill_tok_s == 0.0 and prompt_tokens > 0 and ttft_ms > 0.0:
                prefill_tok_s = round(prompt_tokens / (ttft_ms / 1000.0), 2)
            if decode_tok_s == 0.0 and completion_tokens > 0:
                effective_decode_sec = decode_sec
                # If the server buffered a tool_call into <=2 chunks, use wall - prefill
                if chunk_count <= 2 and wall_time_ms > ttft_ms:
                    effective_decode_sec = max((wall_time_ms - ttft_ms) / 1000.0, 1e-6)
                effective_decode_tokens = (
                    completion_tokens if chunk_count <= 2 else max(completion_tokens - 1, 1)
                )
                decode_tok_s = round(effective_decode_tokens / effective_decode_sec, 2)

            raw_meta: dict[str, Any] = {
                "client_ttft_ms": client_ttft_ms,
                "stream_chunks": chunk_count,
            }
            if timings:
                raw_meta["timings"] = timings
            if kapitsa_meta:
                raw_meta["kapitsa"] = kapitsa_meta
            if reasoning_parts:
                raw_meta["reasoning_content"] = "".join(reasoning_parts)

            return CompletionResponse(
                text="".join(content_parts),
                model=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=round(ttft_ms, 2),
                prefill_tok_s=round(prefill_tok_s, 2),
                decode_tok_s=round(decode_tok_s, 2),
                wall_time_ms=wall_time_ms,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                raw_metadata=raw_meta,
            )

        raise AdapterError(f"Exhausted retries ({self.max_retries}): {last_error}")

    @staticmethod
    def _parse_response(
        data: dict[str, Any],
        *,
        fallback_model: str,
        wall_time_ms: float,
    ) -> CompletionResponse:
        choices = data.get("choices") or []
        if not choices:
            raise AdapterError(f"Malformed OpenAI-compatible response (no choices): {data!r}")

        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        finish_reason = str(choice.get("finish_reason") or "stop")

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
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        kapitsa_meta = usage.get("kapitsa") if isinstance(usage.get("kapitsa"), dict) else {}

        timings = data.get("timings") or {}
        prefill_tok_s = float(timings.get("prompt_per_second") or 0.0)
        decode_tok_s = float(timings.get("predicted_per_second") or 0.0)
        ttft_ms = float(
            timings.get("prompt_ms") or kapitsa_meta.get("prefill_ms") or wall_time_ms
        )

        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        if decode_tok_s == 0.0 and completion_tokens > 0:
            if wall_time_ms > ttft_ms > 0.0:
                decode_sec = max((wall_time_ms - ttft_ms) / 1000.0, 1e-6)
            else:
                decode_sec = max(wall_time_ms / 1000.0, 1e-6)
            decode_tok_s = round(completion_tokens / decode_sec, 2)
        if prefill_tok_s == 0.0 and prompt_tokens > 0 and ttft_ms > 0:
            prefill_tok_s = round(prompt_tokens / (ttft_ms / 1000.0), 2)

        raw_meta: dict[str, Any] = {}
        if timings:
            raw_meta["timings"] = timings
        if kapitsa_meta:
            raw_meta["kapitsa"] = kapitsa_meta
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning:
            raw_meta["reasoning_content"] = reasoning

        return CompletionResponse(
            text=text,
            model=str(data.get("model") or fallback_model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            prefill_tok_s=round(prefill_tok_s, 2),
            decode_tok_s=round(decode_tok_s, 2),
            wall_time_ms=wall_time_ms,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            raw_metadata=raw_meta,
        )
