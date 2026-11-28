"""Phase 3 tests: macOS launchd deployment, Hermes <-> AAR OpenAI compat, and soak verifiers."""

from __future__ import annotations

import json
import plistlib
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from aar.adapters.base import CompletionResponse, Message, ToolCall
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.config import AARConfig
from aar.gateway import AARGateway, AARGatewayServer
from aar.gateway.server import _format_openai_sse_chunks
from aar.runtime import build_kapitsa_launch_spec
from benchmarks.phase3_hermes_soak import (
    parse_hermes_stream_json,
    verify_japanese_json_extraction,
    verify_japanese_office_qa,
    verify_multiturn_recall,
    verify_tool_loop,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_launchd_plist_template_is_valid_loopback_and_tcc_safe(tmp_path: Path) -> None:
    tmpl_path = REPO_ROOT / "deploy" / "launchd" / "com.aoifuture.aar-gateway.plist.template"
    install_sh = REPO_ROOT / "scripts" / "install-launchd.sh"
    uninstall_sh = REPO_ROOT / "scripts" / "uninstall-launchd.sh"
    assert tmpl_path.is_file()
    assert install_sh.is_file()
    assert uninstall_sh.is_file()

    # Guardrail: never embed blocked secret assignment pattern in deployment files
    blocked_re = re.compile("OPENAI_" + r"API_KEY\s*=")
    for path in (tmpl_path, install_sh, uninstall_sh):
        content = path.read_text(encoding="utf-8")
        assert not blocked_re.search(content), f"Blocked pattern found in {path}"

    raw = tmpl_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw, (
        "plist template must use {{HOME}} placeholder, not hardcoded /Users/"
    )

    fake_home = tmp_path / "home"
    fake_repo = fake_home / "project" / "aoi-adaptive-runtime"
    rendered = (
        raw.replace("{{REPO_DIR}}", str(fake_repo))
        .replace("{{VENV_PYTHON}}", str(fake_repo / ".venv" / "bin" / "python"))
        .replace("{{HOME}}", str(fake_home))
    )
    plist = plistlib.loads(rendered.encode("utf-8"))

    assert plist["Label"] == "com.aoifuture.aar-gateway"
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 30
    assert plist["ProcessType"] == "Background"

    argv = plist["ProgramArguments"]
    assert "127.0.0.1" in argv
    assert "18090" in argv
    assert "0.0.0.0" not in argv
    assert "--managed-kapitsa" in argv
    assert "--dflash" in argv and "none" in argv
    assert "--context" in argv and "65536" in argv
    assert "--idle-unload" in argv and "10" in argv

    env = plist["EnvironmentVariables"]
    assert env["HF_HOME"] == "/Volumes/SSD480/aar-eval/hf-cache"
    assert env["KAPITSA_HOME"] == "/Volumes/SSD480/aar-eval/kapitsa-home"
    assert env["UV_CACHE_DIR"] == "/Volumes/SSD480/aar-eval/uv-cache"
    assert env["AAR_TIER1_CONTEXT_TOKENS"] == "65536"
    assert f"{fake_home}/.local/bin" in env["PATH"]

    # macOS TCC xpcproxy safety: launchd stdout/stderr must NOT point to /Volumes/SSD480
    assert not plist["StandardOutPath"].startswith("/Volumes/")
    assert not plist["StandardErrorPath"].startswith("/Volumes/")
    assert plist["StandardOutPath"].startswith(f"{fake_home}/Library/Logs/")
    assert plist["StandardErrorPath"].startswith(f"{fake_home}/Library/Logs/")


def test_config_phase3_env_aliases_and_kapitsa_context_spec() -> None:
    cfg = AARConfig.load(
        env_file=None,
        environ={
            "AAR_DB_PATH": "/Volumes/SSD480/aar-eval/state/aar_context.db",
            "AAR_TIER1_CONTEXT_TOKENS": "65536",
            "AAR_TIER1_IDLE_UNLOAD_MIN": "10",
            "AAR_REQUEST_TIMEOUT_SEC": "180",
        },
    )
    assert cfg.context_db_path == Path("/Volumes/SSD480/aar-eval/state/aar_context.db")
    assert cfg.tier1_context_tokens == 65536
    assert cfg.tier1_idle_unload_min == 10
    assert cfg.request_timeout_sec == 180.0

    spec = build_kapitsa_launch_spec(cfg)
    ctx_idx = spec.args.index("--context")
    assert spec.args[ctx_idx + 1] == "65536"
    idle_idx = spec.args.index("--idle-unload")
    assert spec.args[idle_idx + 1] == "10"

    # Explicit AAR_CONTEXT_DB_PATH wins over AAR_DB_PATH when both are set
    cfg_both = AARConfig.load(
        env_file=None,
        environ={
            "AAR_DB_PATH": "/tmp/fallback.db",
            "AAR_CONTEXT_DB_PATH": "/tmp/preferred.db",
        },
    )
    assert cfg_both.context_db_path == Path("/tmp/preferred.db")


def test_hermes_openai_compat_tool_loop_developer_reasoning_and_400() -> None:
    captured: list[dict[str, Any]] = []
    mode = {"return_400": False}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            captured.append(payload)

            if mode["return_400"]:
                err = json.dumps(
                    {
                        "error": {
                            "message": "maximum context length is 8190 tokens",
                            "code": "context_length_exceeded",
                        }
                    }
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            resp_obj = {
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "model": "qwen3.5-4b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "INC-2026-8841 Tanaka MITIGATED",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 4400,
                    "completion_tokens": 12,
                    "kapitsa": {"prefill_ms": 500.0},
                },
            }
            raw = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(httpd.server_address[1])
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()

    try:
        upstream_url = f"http://127.0.0.1:{port}/v1"
        cfg = AARConfig(
            adapter_base_url=upstream_url,
            tier1_model="qwen3.5-4b",
            tier1_context_tokens=65536,
        )
        adapter = OpenAICompatAdapter(base_url=upstream_url, timeout_sec=10.0, max_retries=0)
        gateway = AARGateway(adapter=adapter, config=cfg)

        with AARGatewayServer(gateway, host="127.0.0.1", port=0) as srv:
            # 1. POST /api/show reports true configured context window
            r_show = httpx.post(
                f"{srv.base_url}/api/show",
                json={"name": "qwen3.5-4b"},
                timeout=5.0,
            )
            assert r_show.status_code == 200
            assert r_show.json()["model_info"]["qwen35.context_length"] == 65536

            # 2. Multi-turn Hermes tool-result payload + developer role + reasoning_effort
            r_chat = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                json={
                    "model": "qwen3.5-4b",
                    "reasoning_effort": "none",
                    "messages": [
                        {"role": "developer", "content": "System policy."},
                        {"role": "user", "content": "Read ops_status.txt"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc123",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "/tmp/ops_status.txt"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_abc123",
                            "name": "read_file",
                            "content": "INCIDENT_ID: INC-2026-8841",
                        },
                    ],
                },
                timeout=5.0,
            )
            assert r_chat.status_code == 200
            sent = captured[-1]
            assert sent["messages"][0]["role"] == "system"
            assert sent["messages"][2]["role"] == "assistant"
            assert sent["messages"][2]["tool_calls"][0]["id"] == "call_abc123"
            assert sent["messages"][3]["role"] == "tool"
            assert sent["messages"][3]["tool_call_id"] == "call_abc123"
            assert sent["messages"][3]["name"] == "read_file"
            assert sent["chat_template_kwargs"] == {"enable_thinking": False}
            assert sent["max_tokens"] == 2048

            # Verify Kapitsa prefill_ms was extracted cleanly
            st = httpx.get(f"{srv.base_url}/aar/status", timeout=5.0).json()
            assert st["latest_telemetry"]["ttft_ms"] == 500.0

            # 3. Upstream 400 context_length_exceeded propagates as 400 (not 502)
            mode["return_400"] = True
            r_err = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "too long"}],
                },
                timeout=5.0,
            )
            assert r_err.status_code == 400
            assert "context_length_exceeded" in r_err.text
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


def test_sse_tool_calls_normalizes_stop_finish_reason() -> None:
    resp = CompletionResponse(
        text="",
        model="qwen3.5-4b",
        prompt_tokens=100,
        completion_tokens=20,
        ttft_ms=50.0,
        prefill_tok_s=2000.0,
        decode_tok_s=40.0,
        wall_time_ms=550.0,
        finish_reason="stop",
        tool_calls=[ToolCall(id="call_1", name="read_file", arguments={"path": "/tmp/a"})],
    )
    chunks = _format_openai_sse_chunks(resp, completion_id="chatcmpl-1", created_ts=1)
    decoded = b"".join(chunks).decode("utf-8")
    assert '"finish_reason": "tool_calls"' in decoded
    assert '"name": "read_file"' in decoded
    assert "data: [DONE]" in decoded

    # Verify Message.to_openai_dict keeps plain messages clean
    plain = Message(role="user", content="hello")
    assert plain.to_openai_dict() == {"role": "user", "content": "hello"}


def test_phase3_soak_parsers_and_verifiers() -> None:
    sample_stdout = "\n".join(
        [
            '{"type": "system", "subtype": "init"}',
            "Session: local-abc123",
            '{"type": "tool_use", "name": "read_file", '
            '"tool_call_id": "c1", "input": {"path": "x"}}',
            '{"type": "tool_result", "name": "read_file", "tool_call_id": "c1", "is_error": false}',
            '{"type": "result", "session_id": "local-abc123", "exit_code": 0, '
            '"text": "INC-2026-8841 Tanaka MITIGATED", "tokens": {"input": 4400, "output": 20}, '
            '"duration_ms": 4100}',
        ]
    )
    parsed = parse_hermes_stream_json(sample_stdout)
    assert parsed["session_id"] == "local-abc123"
    assert len(parsed["tool_uses"]) == 1
    assert len(parsed["tool_results"]) == 1
    ok_tool, reasons_tool = verify_tool_loop(parsed)
    assert ok_tool is True and reasons_tool == []

    ok_qa, _ = verify_japanese_office_qa(
        "- プロジェクト: AAR-2026\n- 担当: 佐藤\n- メモリ上限 6 GiB、期限 12/15"
    )
    assert ok_qa is True

    ok_json, _, obj = verify_japanese_json_extraction(
        '```json\n{"project":"AAR-2026","owner":"佐藤","budget_gib":6,"deadline":"2026-12-15","risks":["SSD未マウント"]}\n```'
    )
    assert ok_json is True and obj is not None

    ok_mt, _ = verify_multiturn_recall(
        "コードはALPHA-77、予算4.2GiB、責任者は鈴木、期限は2026-12-20です。"
    )
    assert ok_mt is True
