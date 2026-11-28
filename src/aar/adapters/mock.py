"""Deterministic local MockAdapter for fast development and CI testing."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from aar.adapters.base import (
    AdapterError,
    CompletionRequest,
    CompletionResponse,
    RuntimeAdapter,
    ToolCall,
)


def estimate_tokens(text: str) -> int:
    """Rough language-agnostic token estimate suitable for CJK and ASCII text."""
    if not text:
        return 0
    # CJK chars average ~1 token per 1.5 chars; ASCII ~1 token per 4 chars.
    cjk_chars = sum(1 for ch in text if ord(ch) > 0x2E80)
    ascii_chars = len(text) - cjk_chars
    return max(1, int(cjk_chars / 1.5 + ascii_chars / 4.0))


def _synthesize_json_from_schema(schema: dict[str, Any], prompt_text: str) -> dict[str, Any]:
    """Build a deterministic JSON object matching a simple JSON Schema definition."""
    properties = schema.get("properties", {})
    required = schema.get("required", list(properties.keys()))
    result: dict[str, Any] = {}
    for key in required:
        prop = properties.get(key, {})
        prop_type = prop.get("type", "string")
        enum_vals = prop.get("enum")
        if enum_vals:
            result[key] = enum_vals[0]
        elif prop_type == "integer":
            result[key] = 1
        elif prop_type == "number":
            result[key] = 0.95
        elif prop_type == "boolean":
            result[key] = True
        elif prop_type == "array":
            item_type = prop.get("items", {}).get("type", "string")
            result[key] = [1] if item_type == "integer" else ["memory_budget", "kv_cache"]
        elif prop_type == "object":
            result[key] = {"status": "ok"}
        else:
            if any(ord(ch) > 0x2E80 for ch in prompt_text):
                result[key] = f"AAR検証結果({key}): メモリ予算とスワップ抑制を満たす構成です"
            else:
                result[key] = f"aar-verified-{key}"
    return result


class MockAdapter(RuntimeAdapter):
    """Deterministic zero-weight adapter for local dev, unit tests, and smoke benchmarks.

    Supports scripted responses, simulated transient errors, structured JSON schema
    generation, tool-call simulation, and Japanese responses.
    """

    name = "mock"

    def __init__(
        self,
        *,
        model_name: str = "mock-local-small",
        scripted_responses: Sequence[str] | None = None,
        fail_first_n: int = 0,
        simulated_sleep_sec: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self._scripted_responses = list(scripted_responses) if scripted_responses else []
        self._fail_first_n = fail_first_n
        self._simulated_sleep_sec = simulated_sleep_sec
        self.call_count = 0

    def healthcheck(self) -> bool:
        return True

    def generate(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()
        self.call_count += 1

        if self._simulated_sleep_sec > 0:
            time.sleep(self._simulated_sleep_sec)

        if self.call_count <= self._fail_first_n:
            raise AdapterError(f"Simulated transient failure #{self.call_count}")

        combined_prompt = "\n".join(m.content for m in request.messages)
        measured_prompt_tokens = estimate_tokens(combined_prompt)
        effective_prompt_tokens = max(measured_prompt_tokens, request.target_context_tokens // 8)

        tool_calls: list[ToolCall] = []
        finish_reason = "stop"

        if self._scripted_responses:
            idx = min(self.call_count - 1, len(self._scripted_responses) - 1)
            text = self._scripted_responses[idx]
        elif request.tools:
            first_tool = request.tools[0]
            fn = first_tool.get("function", first_tool)
            tool_name = str(fn.get("name", "inspect_memory"))
            params_schema = fn.get("parameters", {})
            args = _synthesize_json_from_schema(params_schema, combined_prompt)
            tool_calls = [
                ToolCall(id=f"call_mock_{self.call_count}", name=tool_name, arguments=args)
            ]
            text = json.dumps({"tool_call": tool_name, "arguments": args}, ensure_ascii=False)
            finish_reason = "tool_calls"
        elif request.response_format and request.response_format.get("type") in {
            "json_object",
            "json_schema",
        }:
            default_schema = {
                "required": ["summary", "status"],
                "properties": {
                    "summary": {"type": "string"},
                    "status": {"type": "string"},
                },
            }
            schema = (
                request.response_format.get("json_schema", {}).get("schema")
                or request.metadata.get("expected_schema")
                or default_schema
            )
            payload = _synthesize_json_from_schema(schema, combined_prompt)
            text = json.dumps(payload, ensure_ascii=False)
        elif "expected_schema" in request.metadata and isinstance(
            request.metadata["expected_schema"], dict
        ):
            payload = _synthesize_json_from_schema(
                request.metadata["expected_schema"], combined_prompt
            )
            text = json.dumps(payload, ensure_ascii=False)
        else:
            required_keywords = request.metadata.get("required_keywords", [])
            kw_note = (
                " キーワード: " + " / ".join(str(k) for k in required_keywords)
                if required_keywords
                else ""
            )
            text = (
                "AOI Adaptive Runtime (AAR) のモック応答です。"
                "M1 Mac mini 16GB 環境では推論関連メモリを 6 GiB 以下に抑え、"
                "継続的なスワップ増加を防ぎつつ KV キャッシュ再利用と有界リトライで安定実行します。"
                f"{kw_note}"
            )

        completion_tokens = max(8, estimate_tokens(text))

        # Deterministic synthetic performance metrics scaled gently with target context size
        context_scale = max(1.0, request.target_context_tokens / 4096.0)
        sim_prefill_tok_s = round(420.0 / (1.0 + 0.12 * (context_scale - 1.0)), 2)
        sim_decode_tok_s = round(48.0 / (1.0 + 0.08 * (context_scale - 1.0)), 2)
        sim_ttft_ms = round((effective_prompt_tokens / sim_prefill_tok_s) * 1000.0, 2)
        actual_wall_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return CompletionResponse(
            text=text,
            model=request.model or self.model_name,
            prompt_tokens=effective_prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=sim_ttft_ms,
            prefill_tok_s=sim_prefill_tok_s,
            decode_tok_s=sim_decode_tok_s,
            wall_time_ms=max(actual_wall_ms, 0.1),
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            raw_metadata={"simulated": True, "context_scale": context_scale},
        )
