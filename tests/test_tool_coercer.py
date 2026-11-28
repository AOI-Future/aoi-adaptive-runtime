"""Tests for schema-driven tool-call type coercion and OpenAICompatAdapter wiring."""

from __future__ import annotations

import json

import httpx

from aar.adapters.base import CompletionRequest, Message, ToolCall
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.adapters.tool_coercer import coerce_tool_arguments, coerce_tool_calls

INCIDENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "Create an operations incident ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "ticket_code": {"type": "string"},
                    "severity": {"type": "integer"},
                    "confidence": {"type": "number"},
                    "notify_oncall": {"type": "boolean"},
                    "dry_run": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "port_list": {"type": "array", "items": {"type": "integer"}},
                    "options": {
                        "type": "object",
                        "properties": {
                            "escalate": {"type": "boolean"},
                            "retry_count": {"type": "integer"},
                            "note": {"type": "string"},
                        },
                    },
                    "optional_flag": {"type": ["boolean", "null"]},
                },
                "required": ["service", "severity", "notify_oncall"],
            },
        },
    }
]


def test_coerce_kapitsa_stringified_booleans_numbers_and_nested_structures() -> None:
    raw_args = {
        "service": "payments-api",
        "ticket_code": "True",  # MUST stay string because schema type is "string"!
        "severity": "2",
        "confidence": "0.925",
        "notify_oncall": "True",
        "dry_run": "False",
        "tags": '["prod", "latency"]',
        "port_list": '["18080", "18090"]',
        "options": '{"escalate": "true", "retry_count": "3", "note": "42"}',
        "optional_flag": "null",
    }

    calls = [ToolCall(id="call_kap_1", name="create_incident_ticket", arguments=raw_args)]
    coerced_calls, audit = coerce_tool_calls(calls, INCIDENT_TOOLS)

    assert len(coerced_calls) == 1
    args = coerced_calls[0].arguments

    assert args["service"] == "payments-api"
    assert args["ticket_code"] == "True"
    assert isinstance(args["ticket_code"], str)

    assert args["severity"] == 2 and type(args["severity"]) is int
    assert args["confidence"] == 0.925 and type(args["confidence"]) is float
    assert args["notify_oncall"] is True
    assert args["dry_run"] is False
    assert args["tags"] == ["prod", "latency"]
    assert args["port_list"] == [18080, 18090]
    assert args["options"] == {"escalate": True, "retry_count": 3, "note": "42"}
    assert isinstance(args["options"]["note"], str)
    assert args["optional_flag"] is None

    coerced_field_names = {entry["field"] for entry in audit}
    assert "notify_oncall" in coerced_field_names
    assert "dry_run" in coerced_field_names
    assert "severity" in coerced_field_names
    assert "confidence" in coerced_field_names
    assert "tags" in coerced_field_names
    assert "port_list[0]" in coerced_field_names
    assert "options.escalate" in coerced_field_names
    assert "options.retry_count" in coerced_field_names
    assert "ticket_code" not in coerced_field_names
    assert "options.note" not in coerced_field_names


def test_coerce_does_not_corrupt_malformed_or_string_fields() -> None:
    schema = {
        "type": "object",
        "properties": {
            "zip_code": {"type": "string"},
            "flag_str": {"type": "string"},
            "broken_arr": {"type": "array", "items": {"type": "integer"}},
            "bad_int": {"type": "integer"},
        },
    }
    res = coerce_tool_arguments(
        {
            "zip_code": "00123",
            "flag_str": "false",
            "broken_arr": "[not valid json",
            "bad_int": "forty-two",
        },
        schema,
        tool_name="demo",
        call_id="c1",
    )
    assert res.arguments["zip_code"] == "00123"
    assert res.arguments["flag_str"] == "false"
    assert res.arguments["broken_arr"] == "[not valid json"
    assert res.arguments["bad_int"] == "forty-two"
    assert res.coerced_fields == []


def test_openai_compat_adapter_coerces_non_streaming_and_streaming_tool_calls() -> None:
    def non_stream_handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "model": "qwen3.5-4b",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_ns_1",
                                "type": "function",
                                "function": {
                                    "name": "create_incident_ticket",
                                    "arguments": json.dumps(
                                        {
                                            "service": "auth",
                                            "severity": "1",
                                            "notify_oncall": "True",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 20},
        }
        return httpx.Response(200, json=body)

    adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:18080/v1",
        stream=False,
        transport=httpx.MockTransport(non_stream_handler),
    )
    try:
        req = CompletionRequest(
            messages=[Message(role="user", content="Page oncall for auth outage")],
            model="qwen3.5-4b",
            tools=INCIDENT_TOOLS,
        )
        resp = adapter.generate(req)
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].arguments["notify_oncall"] is True
        assert resp.tool_calls[0].arguments["severity"] == 1
        assert resp.tool_calls[0].arguments["service"] == "auth"
        assert len(resp.raw_metadata["coerced_fields"]) == 2
        assert adapter.coerced_tool_calls_total == 1
        assert adapter.coerced_fields_total == 2
    finally:
        adapter.close()

    # Streaming SSE variant
    def stream_handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            {
                "model": "qwen3.5-4b",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_s_1",
                                    "function": {
                                        "name": "create_incident_ticket",
                                        "arguments": '{"service": "db", "severity": "3", ',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "model": "qwen3.5-4b",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": '"notify_oncall": "False"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 18},
            },
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode("utf-8"))

    stream_adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:18080/v1",
        stream=True,
        transport=httpx.MockTransport(stream_handler),
    )
    try:
        resp_s = stream_adapter.generate(
            CompletionRequest(
                messages=[Message(role="user", content="Log low-sev db issue")],
                model="qwen3.5-4b",
                tools=INCIDENT_TOOLS,
            )
        )
        assert resp_s.tool_calls[0].arguments == {
            "service": "db",
            "severity": 3,
            "notify_oncall": False,
        }
        assert len(resp_s.raw_metadata["coerced_fields"]) == 2
    finally:
        stream_adapter.close()
