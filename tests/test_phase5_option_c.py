"""Offline tests for Phase 5 ADR-001 Option C hybrid Tier-2 remote hardening."""

from __future__ import annotations

import json
import os
import plistlib
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from aar.adapters.base import Message
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.cli import main as cli_main
from aar.config import AARConfig, load_api_key_file
from aar.gateway import AARGateway, AARGatewayServer
from aar.memory_governor import MemoryGovernor
from aar.router import CapabilityRouter
from benchmarks.phase5_option_c_hybrid_eval import parse_openai_completion_response
from benchmarks.phase15_inkling_eval import (
    DEFAULT_PHASE15_HARD_TASKS_PATH,
    load_phase15_tasks,
)
from benchmarks.runner import DEFAULT_PHASE1_TASKS_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent


def _start_mock_openai_peer(
    *,
    model_id: str,
    required_bearer: str | None = None,
    force_status: int | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, str, dict[str, Any]]:
    state: dict[str, Any] = {
        "payloads": [],
        "auth_headers": [],
        "force_status": force_status,
        "required_bearer": required_bearer,
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            auth = self.headers.get("Authorization")
            state["payloads"].append(payload)
            state["auth_headers"].append(auth)

            req_bearer = state["required_bearer"]
            if req_bearer and auth != f"Bearer {req_bearer}":
                body = json.dumps({"error": {"message": "Unauthorized"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            forced = state["force_status"]
            if forced is not None:
                body = json.dumps({"error": {"message": f"Simulated HTTP {forced}"}}).encode(
                    "utf-8"
                )
                self.send_response(forced)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            resp_obj = {
                "id": f"chatcmpl-{model_id}",
                "object": "chat.completion",
                "model": payload.get("model", model_id),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f"reply-from-{model_id}",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8},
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


def test_load_api_key_file_enforces_0600_and_supports_plain_and_json(tmp_path: Path) -> None:
    plain_key = tmp_path / "peer.key"
    plain_key.write_text("tok-plain-12345\n", encoding="utf-8")
    os.chmod(plain_key, 0o600)
    assert load_api_key_file(plain_key) == "tok-plain-12345"

    json_key = tmp_path / "client-auth.json"
    json_key.write_text(json.dumps({"api_key": "tok-omlx-98765"}), encoding="utf-8")
    os.chmod(json_key, 0o400)
    assert load_api_key_file(json_key) == "tok-omlx-98765"

    nested_json = tmp_path / "nested-auth.json"
    nested_json.write_text(json.dumps({"auth": {"token": "tok-nested-555"}}), encoding="utf-8")
    os.chmod(nested_json, 0o600)
    assert load_api_key_file(nested_json) == "tok-nested-555"

    # Overly permissive file MUST be rejected
    bad_perm = tmp_path / "world-readable.key"
    bad_perm.write_text("tok-insecure\n", encoding="utf-8")
    os.chmod(bad_perm, 0o644)
    with pytest.raises(ValueError, match="overly permissive"):
        load_api_key_file(bad_perm)

    with pytest.raises(ValidationError, match="overly permissive"):
        AARConfig(tier2_remote_api_key_file=bad_perm)

    # Missing file MUST be rejected
    with pytest.raises(ValueError, match="does not exist"):
        load_api_key_file(tmp_path / "missing.key")

    # Config loading via env vars
    cfg = AARConfig.load(
        env_file=None,
        environ={
            "AAR_TIER2_REMOTE_BASE_URL": "http://100.64.0.10:11435/v1",
            "AAR_TIER2_REMOTE_MODEL": "Qwen3.8-Flash-Next-oQ4e-mtp",
            "AAR_TIER2_REMOTE_API_KEY_FILE": str(json_key),
            "AAR_TIER2_REMOTE_THINKING_MODE": "none",
            "AAR_TIER2_REMOTE_CONNECT_TIMEOUT_SEC": "3.5",
            "AAR_AUTO_ESCALATE_DEEP_REASONING": "true",
        },
    )
    assert cfg.resolve_tier2_remote_api_key() == "tok-omlx-98765"
    assert cfg.auto_escalate_deep_reasoning is True
    assert cfg.tier2_remote_thinking_mode == "none"
    assert cfg.tier2_remote_connect_timeout_sec == 3.5
    assert "tok-omlx-98765" not in repr(cfg)


def test_capability_router_option_c_separates_office_and_hard_tasks_and_strips_ctk() -> None:
    router = CapabilityRouter(
        primary_model="qwen3.5-4b",
        tier2_local_enabled=False,
        tier2_remote_enabled=True,
        tier2_remote_model="qwen3-coder:30b",
        auto_escalate_deep_reasoning=True,
    )

    # All 5 Phase 1 office tasks MUST stay on tier1_local (no false escalations)
    office_tasks = load_phase15_tasks(DEFAULT_PHASE1_TASKS_PATH)
    for spec in office_tasks:
        decision = router.route_request(
            messages=[Message(role="user", content=spec.prompt)],
            tools=spec.tools,
            category=spec.category,
            requested_model="qwen3.5-4b",
        )
        assert decision.tier == "tier1_local", f"Office task {spec.task_id} unexpectedly escalated"
        assert decision.enable_thinking is False
        assert decision.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    # All 5 Phase 1.5 hard tasks MUST auto-escalate to tier2_remote with NO chat_template_kwargs
    hard_tasks = load_phase15_tasks(DEFAULT_PHASE15_HARD_TASKS_PATH)
    for spec in hard_tasks:
        # Both with category and with prompt-only text
        for cat in (spec.category, None):
            decision = router.route_request(
                messages=[Message(role="user", content=spec.prompt)],
                category=cat,
                requested_model="qwen3.5-4b",
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            )
            assert decision.tier == "tier2_remote", (
                f"Hard task {spec.task_id} (cat={cat}) did not escalate to tier2_remote"
            )
            assert decision.model == "qwen3-coder:30b"
            assert "chat_template_kwargs" not in decision.extra_body

    # Explicit X-AAR-Tier: tier2_remote with Tier-1 default model maps to remote model
    d_explicit = router.route_request(
        messages=[Message(role="user", content="Quick check")],
        requested_tier="tier2_remote",
        requested_model="qwen3.5-4b",
    )
    assert d_explicit.tier == "tier2_remote"
    assert d_explicit.model == "qwen3-coder:30b"
    assert "chat_template_kwargs" not in d_explicit.extra_body

    # Direct selection of the configured remote model routes to tier2_remote
    d_model = router.route_request(
        messages=[Message(role="user", content="Hello")],
        requested_model="qwen3-coder:30b",
    )
    assert d_model.tier == "tier2_remote"
    assert d_model.model == "qwen3-coder:30b"
    assert d_model.reason == "explicit-remote-model"


def test_gateway_hybrid_routing_auth_and_resilient_failover(tmp_path: Path) -> None:
    secret_value = "omlx-secret-token-phase5"
    key_file = tmp_path / "omlx-auth.json"
    key_file.write_text(json.dumps({"api_key": secret_value}), encoding="utf-8")
    os.chmod(key_file, 0o600)

    t1_httpd, t1_thread, t1_url, t1_state = _start_mock_openai_peer(model_id="qwen3.5-4b")
    t2_httpd, t2_thread, t2_url, t2_state = _start_mock_openai_peer(
        model_id="qwen3-coder:30b",
        required_bearer=secret_value,
    )
    try:
        cfg = AARConfig(
            adapter_base_url=t1_url,
            tier1_model="qwen3.5-4b",
            tier2_remote_base_url=t2_url,
            tier2_remote_model="qwen3-coder:30b",
            tier2_remote_api_key_file=key_file,
            tier2_remote_thinking_mode="none",
            auto_escalate_deep_reasoning=True,
            max_retries=0,
        )
        t1_adapter = OpenAICompatAdapter(base_url=t1_url, timeout_sec=10.0, max_retries=0)
        t2_adapter = OpenAICompatAdapter(
            base_url=t2_url,
            api_key=cfg.resolve_tier2_remote_api_key(),
            timeout_sec=10.0,
            connect_timeout_sec=2.0,
            max_retries=0,
            allow_non_loopback=True,
        )
        gov = MemoryGovernor(
            sampler=lambda: (2000.0, 2000.0),
            pressure_sampler=lambda: (50.0, 2048.0),
        )
        gateway = AARGateway(
            adapter=t1_adapter,
            tier2_remote_adapter=t2_adapter,
            config=cfg,
            memory_governor=gov,
        )

        with AARGatewayServer(gateway, host="127.0.0.1", port=0) as srv:
            # 1. Simple deterministic task -> Tier-1 local (with chat_template_kwargs)
            r_local = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "Classify this ticket as P1 or P2."}],
                },
                timeout=5.0,
            )
            assert r_local.status_code == 200
            assert r_local.headers["X-AAR-Tier"] == "tier1_local"
            assert "X-AAR-Fallback-Reason" not in r_local.headers
            assert t1_state["payloads"][-1]["chat_template_kwargs"] == {"enable_thinking": False}

            # 2. Deep reasoning task -> auto-escalates to Tier-2 remote with Bearer auth
            #    and WITHOUT unsupported chat_template_kwargs
            r_remote = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                json={
                    "model": "qwen3.5-4b",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Debug the root cause of this async deadlock.",
                        }
                    ],
                },
                timeout=5.0,
            )
            assert r_remote.status_code == 200
            assert r_remote.headers["X-AAR-Tier"] == "tier2_remote"
            assert r_remote.json()["model"] == "qwen3-coder:30b"
            assert t2_state["auth_headers"][-1] == f"Bearer {secret_value}"
            assert "chat_template_kwargs" not in t2_state["payloads"][-1]

            # 3. Remote HTTP 401 -> resilient fallback to Tier-1 local (HTTP 200, zero 502!)
            t2_state["required_bearer"] = "rotated-different-key"
            r_fb_401 = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                headers={"X-AAR-Tier": "tier2_remote"},
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "Handle auth failure cleanly"}],
                },
                timeout=5.0,
            )
            assert r_fb_401.status_code == 200
            assert r_fb_401.headers["X-AAR-Tier"] == "tier1_local"
            assert r_fb_401.headers["X-AAR-Fallback-From"] == "tier2_remote"
            assert r_fb_401.headers["X-AAR-Fallback-Reason"] == "tier2_remote_http_401"
            assert r_fb_401.json()["model"] == "qwen3.5-4b"

            # 4. Remote HTTP 503 -> resilient fallback to Tier-1 local
            t2_state["required_bearer"] = secret_value
            t2_state["force_status"] = 503
            r_fb_503 = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                headers={"X-AAR-Tier": "tier2_remote"},
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "Handle 503 cleanly"}],
                },
                timeout=5.0,
            )
            assert r_fb_503.status_code == 200
            assert r_fb_503.headers["X-AAR-Tier"] == "tier1_local"
            assert r_fb_503.headers["X-AAR-Fallback-Reason"] == "tier2_remote_http_503"

            # 5. Status telemetry records fallback count & error without leaking secrets
            r_status = httpx.get(f"{srv.base_url}/aar/status", timeout=5.0)
            assert r_status.status_code == 200
            assert secret_value not in r_status.text
            st = r_status.json()
            assert st["routing"]["remote_fallback_count"] == 2
            assert "tier2_remote_http_503" in str(st["routing"]["last_remote_error"])
            assert st["tier2_remote"]["configured"] is True
            assert st["tier2_remote"]["auth_configured"] is True
            assert st["tier2_remote"]["remote_fallback_count"] == 2
            assert st["requests"]["failed"] == 0
    finally:
        t1_httpd.shutdown()
        t1_httpd.server_close()
        t1_thread.join(timeout=2.0)
        t2_httpd.shutdown()
        t2_httpd.server_close()
        t2_thread.join(timeout=2.0)


def test_gateway_unreachable_closed_port_failover_returns_200() -> None:
    t1_httpd, t1_thread, t1_url, _t1_state = _start_mock_openai_peer(model_id="qwen3.5-4b")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = int(sock.getsockname()[1])
    dead_url = f"http://127.0.0.1:{closed_port}/v1"

    try:
        cfg = AARConfig(
            adapter_base_url=t1_url,
            tier1_model="qwen3.5-4b",
            tier2_remote_base_url=dead_url,
            tier2_remote_model="qwen3-coder:30b",
            auto_escalate_deep_reasoning=True,
            max_retries=0,
        )
        t1_adapter = OpenAICompatAdapter(base_url=t1_url, timeout_sec=10.0, max_retries=0)
        dead_adapter = OpenAICompatAdapter(
            base_url=dead_url,
            timeout_sec=3.0,
            connect_timeout_sec=1.0,
            max_retries=0,
            allow_non_loopback=True,
        )
        gateway = AARGateway(
            adapter=t1_adapter,
            tier2_remote_adapter=dead_adapter,
            config=cfg,
        )
        with AARGatewayServer(gateway, host="127.0.0.1", port=0) as srv:
            resp = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                headers={"X-AAR-Tier": "tier2_remote"},
                json={
                    "model": "qwen3.5-4b",
                    "messages": [{"role": "user", "content": "Sleeping MacBook Pro test"}],
                },
                timeout=10.0,
            )
            assert resp.status_code == 200
            assert resp.headers["X-AAR-Tier"] == "tier1_local"
            assert resp.headers["X-AAR-Fallback-From"] == "tier2_remote"
            assert resp.headers["X-AAR-Fallback-Reason"] == "tier2_remote_unreachable"
            body = resp.json()
            assert body["aar"]["fallback_from"] == "tier2_remote"
            assert body["aar"]["fallback_reason"] == "tier2_remote_unreachable"
            comp = parse_openai_completion_response(
                body,
                fallback_model="qwen3.5-4b",
                wall_time_ms=12.0,
            )
            assert comp.text == "reply-from-qwen3.5-4b"
    finally:
        t1_httpd.shutdown()
        t1_httpd.server_close()
        t1_thread.join(timeout=2.0)


def test_cli_serve_rejects_world_readable_remote_api_key_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "bad.key"
    bad_file.write_text("secret\n", encoding="utf-8")
    os.chmod(bad_file, 0o644)

    rc = cli_main(
        [
            "serve",
            "--mock",
            "--host",
            "127.0.0.1",
            "--port",
            "18097",
            "--tier2-remote-url",
            "http://100.64.0.10:11435/v1",
            "--tier2-remote-model",
            "Qwen3.8-Flash-Next-oQ4e-mtp",
            "--tier2-remote-api-key-file",
            str(bad_file),
        ]
    )
    assert rc == 2
    assert "overly permissive" in capsys.readouterr().err


def test_install_launchd_dry_run_render_supports_tier1_only_and_option_c(tmp_path: Path) -> None:
    install_sh = REPO_ROOT / "scripts" / "install-launchd.sh"
    fake_home = str(tmp_path / "home")
    fake_auth_file = f"{fake_home}/.config/omlx/client-auth.json"

    # 1. Existing Tier-1-only render stays completely backward compatible
    tier1_plist = tmp_path / "tier1.plist"
    proc1 = subprocess.run(
        [
            "bash",
            str(install_sh),
            "--repo-dir",
            str(REPO_ROOT),
            "--dry-run-render",
            str(tier1_plist),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": fake_home},
    )
    assert proc1.returncode == 0
    p1 = plistlib.loads(tier1_plist.read_bytes())
    assert "AAR_TIER2_REMOTE_BASE_URL" not in p1["EnvironmentVariables"]
    assert "AAR_AUTO_ESCALATE_DEEP_REASONING" not in p1["EnvironmentVariables"]
    assert f"{fake_home}/.local/bin" in p1["EnvironmentVariables"]["PATH"]

    # 2. Option C hybrid render injects Tier-2 remote env vars with zero inline secrets
    hybrid_plist = tmp_path / "hybrid.plist"
    proc2 = subprocess.run(
        [
            "bash",
            str(install_sh),
            "--repo-dir",
            str(REPO_ROOT),
            "--tier2-remote-url",
            "http://100.64.0.10:11434/v1",
            "--tier2-remote-model",
            "qwen3-coder:30b",
            "--tier2-remote-api-key-file",
            fake_auth_file,
            "--tier2-remote-thinking-mode",
            "none",
            "--auto-escalate-deep-reasoning",
            "--dry-run-render",
            str(hybrid_plist),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": fake_home},
    )
    assert proc2.returncode == 0
    p2 = plistlib.loads(hybrid_plist.read_bytes())
    env2 = p2["EnvironmentVariables"]
    assert env2["AAR_TIER2_REMOTE_BASE_URL"] == "http://100.64.0.10:11434/v1"
    assert env2["AAR_TIER2_REMOTE_MODEL"] == "qwen3-coder:30b"
    assert env2["AAR_TIER2_REMOTE_API_KEY_FILE"] == fake_auth_file
    assert env2["AAR_TIER2_REMOTE_THINKING_MODE"] == "none"
    assert env2["AAR_AUTO_ESCALATE_DEEP_REASONING"] == "true"
    assert "AAR_TIER2_REMOTE_API_KEY" not in env2
