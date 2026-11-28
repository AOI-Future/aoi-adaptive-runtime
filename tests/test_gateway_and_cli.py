"""End-to-end tests for local AAR OpenAI-compatible HTTP gateway and daily CLI."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.cli import main as cli_main
from aar.config import AARConfig
from aar.gateway import AARGateway, AARGatewayServer
from aar.memory_governor import MemoryGovernor


class _FakeUpstreamState:
    def __init__(self) -> None:
        self.received_payloads: list[dict[str, Any]] = []


def _start_fake_upstream() -> tuple[ThreadingHTTPServer, threading.Thread, str, _FakeUpstreamState]:
    """Start a local fake OpenAI-compatible server on an ephemeral port (never 18080)."""
    state = _FakeUpstreamState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            if self.path.endswith("/models"):
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": "qwen3.5-4b", "object": "model", "owned_by": "kapitsa"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            state.received_payloads.append(payload)

            if payload.get("tools"):
                # Simulate Kapitsa v0.2.40 XML tool parser stringifying bool & int args!
                resp_obj = {
                    "id": "chatcmpl-fake-tool",
                    "object": "chat.completion",
                    "model": payload.get("model", "qwen3.5-4b"),
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_kapitsa_01",
                                        "type": "function",
                                        "function": {
                                            "name": "create_incident_ticket",
                                            "arguments": json.dumps(
                                                {
                                                    "service": "billing",
                                                    "severity": "2",
                                                    "notify_oncall": "True",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 22},
                }
            else:
                ctk = payload.get("chat_template_kwargs") or {}
                thinking = ctk.get("enable_thinking")
                resp_obj = {
                    "id": "chatcmpl-fake-text",
                    "object": "chat.completion",
                    "model": payload.get("model", "qwen3.5-4b"),
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": f"ok (thinking={thinking})",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 12},
                }

            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(httpd.server_address[1])
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    return httpd, thread, f"http://127.0.0.1:{port}/v1", state


def test_gateway_end_to_end_coercion_routing_session_status_and_sse() -> None:
    upstream_httpd, upstream_thread, upstream_url, upstream_state = _start_fake_upstream()
    try:
        cfg = AARConfig(adapter_base_url=upstream_url, tier1_model="qwen3.5-4b")
        adapter = OpenAICompatAdapter(base_url=upstream_url, timeout_sec=10.0, max_retries=0)
        gov = MemoryGovernor(
            sampler=lambda: (2100.0, 2000.0),
            pressure_sampler=lambda: (58.0, 2048.0),
        )
        gateway = AARGateway(adapter=adapter, config=cfg, memory_governor=gov)

        with AARGatewayServer(gateway, host="127.0.0.1", port=0) as srv:
            base = srv.base_url

            # 1. GET /health
            r_health = httpx.get(f"{base}/health", timeout=5.0)
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            # 2. GET /v1/models
            r_models = httpx.get(f"{base}/v1/models", timeout=5.0)
            assert r_models.status_code == 200
            model_ids = [m["id"] for m in r_models.json()["data"]]
            assert "qwen3.5-4b" in model_ids

            # 3. POST /v1/chat/completions with Kapitsa-style stringified bool tool-call
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "create_incident_ticket",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "service": {"type": "string"},
                                "severity": {"type": "integer"},
                                "notify_oncall": {"type": "boolean"},
                            },
                        },
                    },
                }
            ]
            r_tool = httpx.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "Billing latency alert!"}],
                    "tools": tools,
                },
                timeout=5.0,
            )
            assert r_tool.status_code == 200
            assert r_tool.headers["X-AAR-Thinking"] == "false"
            assert r_tool.headers["X-AAR-Coerced-Fields"] == "2"

            data_tool = r_tool.json()
            tc = data_tool["choices"][0]["message"]["tool_calls"][0]
            parsed_args = json.loads(tc["function"]["arguments"])
            assert parsed_args["notify_oncall"] is True
            assert parsed_args["severity"] == 2
            assert parsed_args["service"] == "billing"
            assert len(data_tool["aar"]["coerced_fields"]) == 2
            # Verify upstream received enable_thinking=False for tool-calling
            assert upstream_state.received_payloads[-1]["chat_template_kwargs"] == {
                "enable_thinking": False
            }

            # 4. Deep debugging prompt -> auto enables thinking
            r_debug = httpx.post(
                f"{base}/v1/chat/completions",
                headers={"X-AAR-Session-Id": "sess-e2e"},
                json={
                    "model": "qwen3.5-4b",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are AAR.\nCurrent time: 2026-11-26T10:00:00Z",
                        },
                        {
                            "role": "user",
                            "content": "Debug the root cause of this deadlock in our worker pool.",
                        },
                    ],
                },
                timeout=5.0,
            )
            assert r_debug.status_code == 200
            assert r_debug.headers["X-AAR-Thinking"] == "true"
            assert upstream_state.received_payloads[-1]["chat_template_kwargs"] == {
                "enable_thinking": True
            }

            # 5. Second turn on same session with new timestamp -> KV prefix cache hit + SSE stream
            r_stream = httpx.post(
                f"{base}/v1/chat/completions",
                headers={"X-AAR-Session-Id": "sess-e2e"},
                json={
                    "model": "qwen3.5-4b",
                    "stream": True,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are AAR.\nCurrent time: 2026-11-26T10:05:00Z",
                        },
                        {"role": "user", "content": "Summarize in one line."},
                    ],
                },
                timeout=5.0,
            )
            assert r_stream.status_code == 200
            assert "text/event-stream" in r_stream.headers["content-type"]
            assert "data: [DONE]" in r_stream.text

            # 6. GET /aar/status
            r_status = httpx.get(f"{base}/aar/status", timeout=5.0)
            assert r_status.status_code == 200
            status = r_status.json()
            assert status["active_tier"] == "tier1_local"
            assert status["max_concurrency"] == 1
            assert status["tool_coercion"]["coerced_tool_calls"] == 1
            assert status["tool_coercion"]["coerced_fields_total"] == 2
            assert status["cache"]["hits"] >= 1
            assert status["cache"]["hit_rate"] > 0.0
            assert status["memory"]["memory_pressure_pct"] == 58.0
            assert status["requests"]["total"] == 3

            # 7. CLI `aar ask` against running gateway (both --gateway-url and --url alias)
            rc = cli_main(
                [
                    "ask",
                    "--gateway-url",
                    f"{base}/v1",
                    "--session",
                    "sess-e2e",
                    "Hello from CLI",
                ]
            )
            assert rc == 0

            rc_alias = cli_main(
                [
                    "ask",
                    "--url",
                    base,
                    "--session",
                    "sess-e2e",
                    "Hello via --url alias",
                ]
            )
            assert rc_alias == 0
    finally:
        upstream_httpd.shutdown()
        upstream_httpd.server_close()
        upstream_thread.join(timeout=2.0)


def test_gateway_security_rejects_non_loopback_and_enforces_bearer_auth() -> None:
    from aar.adapters.mock import MockAdapter

    gw_no_key = AARGateway(adapter=MockAdapter())
    try:
        # Non-loopback rejected by default
        with pytest.raises(ValueError, match="non-loopback"):
            AARGatewayServer(gw_no_key, host="0.0.0.0", port=0)

        # Non-loopback STILL rejected if allow_non_loopback=True but no API key!
        with pytest.raises(ValueError, match="without an API key"):
            AARGatewayServer(gw_no_key, host="0.0.0.0", port=0, allow_non_loopback=True)
    finally:
        gw_no_key.close()

    # With API key configured, /v1/* and /aar/status require Bearer token
    gw_auth = AARGateway(adapter=MockAdapter(), api_key="secret-token-xyz")
    with AARGatewayServer(gw_auth, host="127.0.0.1", port=0) as srv:
        assert httpx.get(f"{srv.base_url}/health", timeout=5.0).status_code == 200
        assert httpx.get(f"{srv.base_url}/v1/models", timeout=5.0).status_code == 401
        assert (
            httpx.get(
                f"{srv.base_url}/aar/status",
                headers={"Authorization": "Bearer wrong"},
                timeout=5.0,
            ).status_code
            == 401
        )
        ok_resp = httpx.get(
            f"{srv.base_url}/aar/status",
            headers={"Authorization": "Bearer secret-token-xyz"},
            timeout=5.0,
        )
        assert ok_resp.status_code == 200
        # Ensure API key is NEVER leaked in status JSON
        assert "secret-token-xyz" not in ok_resp.text


def test_cli_doctor_ask_mock_and_serve_non_loopback_rejection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_doc = cli_main(["doctor", "--json"])
    assert rc_doc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True
    assert "recommended_profile" in doc
    assert doc["recommended_profile"]["max_concurrency"] >= 1
    assert "ssd_isolation" in doc

    rc_ask = cli_main(["ask", "--mock", "--session", "cli-test", "--json", "テスト質問"])
    assert rc_ask == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert ask_out["text"]
    assert ask_out["aar"]["tier"] == "tier1_local"

    # `aar serve --host 0.0.0.0` must refuse cleanly without --allow-non-loopback + --api-key
    rc_serve = cli_main(["serve", "--mock", "--host", "0.0.0.0", "--port", "18099"])
    assert rc_serve == 2
    assert "non-loopback" in capsys.readouterr().err


def test_gateway_server_shutdown_without_serve_forever_does_not_hang() -> None:
    from aar.adapters.mock import MockAdapter

    gw = AARGateway(adapter=MockAdapter())
    srv = AARGatewayServer(gw, host="127.0.0.1", port=0)
    # Must return immediately without deadlocking on BaseServer.shutdown()
    srv.shutdown()


def test_serve_managed_kapitsa_eager_startup_failure_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aar.runtime import RuntimeManager, SwitchResult

    stopped = {"called": False}

    def _fake_ensure_tier1(self: RuntimeManager) -> SwitchResult:
        return SwitchResult(
            requested_tier="tier1_local",
            active_tier="stopped",
            admitted=False,
            switched=False,
            fallback_tier="none",
            reason="launch_unhealthy_tier1_local",
            reasons=["simulated Kapitsa startup failure"],
        )

    def _fake_stop_all(self: RuntimeManager) -> None:
        stopped["called"] = True

    monkeypatch.setattr(RuntimeManager, "ensure_tier1", _fake_ensure_tier1)
    monkeypatch.setattr(RuntimeManager, "stop_all", _fake_stop_all)

    rc = cli_main(["serve", "--managed-kapitsa", "--host", "127.0.0.1", "--port", "18098"])
    assert rc == 1
    assert stopped["called"] is True
    assert "simulated Kapitsa startup failure" in capsys.readouterr().err


def test_doctor_reports_adr001_option_c_on_m1_16gb(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["doctor", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    rec = doc["recommended_profile"]
    assert "tier2_strategy" in rec
    if rec["hardware_profile"] == "m1_16gb":
        assert rec["tier2_strategy"] == "option_c_remote_peer"
        assert doc["memory"]["tier2_local_admitted"] is False
        assert any("ADR-001" in r for r in doc["memory"]["tier2_reasons"])
