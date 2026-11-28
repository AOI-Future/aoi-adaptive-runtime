"""Sequential multi-runtime orchestrator for AAR Phase 1 baseline benchmarking.

Guarantees strict runtime isolation:
- Binds exclusively to ``127.0.0.1:18080``
- Runs only one inference server at a time
- Verifies port 18080 is free before start and after teardown
- Keeps all weights/caches isolated under ``/Volumes/SSD480/aar-eval``
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from aar.telemetry.macmon import read_process_tree_rss_mib
from benchmarks.phase1_compare import aggregate_summaries, run_phase1_runtime
from benchmarks.runner import DEFAULT_PHASE1_TASKS_PATH

EVAL_ROOT = Path("/Volumes/SSD480/aar-eval")
KAPITSA_BIN = EVAL_ROOT / "kapitsa-bin" / "kapitsa-0.2.40-darwin-arm64" / "kapitsa"
MLX_SERVER_BIN = EVAL_ROOT / "venvs" / "mlx-lm" / "bin" / "mlx_lm.server"
LLAMA_SERVER_BIN = Path("/opt/homebrew/bin/llama-server")
GGUF_MODEL_PATH = EVAL_ROOT / "models" / "Qwen3.5-4B-Q4_K_M.gguf"
MLX_MODEL_ID = "mlx-community/Qwen3.5-4B-MLX-4bit"


def is_port_open(host: str = "127.0.0.1", port: int = 18080) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_port_free(
    host: str = "127.0.0.1",
    port: int = 18080,
    timeout_sec: float = 15.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not is_port_open(host, port):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Port {host}:{port} remained occupied after {timeout_sec}s")


def wait_for_http_ready(
    base_url: str,
    proc: subprocess.Popen[str],
    *,
    timeout_sec: float = 180.0,
) -> list[str]:
    deadline = time.monotonic() + timeout_sec
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
            try:
                resp = client.get(f"{base_url}/models")
                if resp.status_code == 200:
                    data = resp.json()
                    models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
                    return models
            except Exception:
                pass
            time.sleep(1.0)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_sec}s")


def terminate_server(
    proc: subprocess.Popen[str],
    *,
    host: str = "127.0.0.1",
    port: int = 18080,
) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    wait_for_port_free(host, port, timeout_sec=15.0)


@dataclass(frozen=True)
class RuntimeCondition:
    label: str
    cmd: list[str]
    env_overrides: dict[str, str]
    model_id: str
    extra_body: dict[str, Any]
    use_response_format: bool = True
    wait_for_log_marker: str | None = None


def default_conditions() -> dict[str, RuntimeCondition]:
    base_env = {
        "HF_HOME": str(EVAL_ROOT / "hf-cache"),
        "KAPITSA_HOME": str(EVAL_ROOT / "kapitsa-home"),
    }
    kapitsa_base_cmd = [
        str(KAPITSA_BIN),
        "serve",
        "--model",
        "4b",
        "--private",
        "--local",
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
        "--disk-cache",
        "0",
        "--context",
        "8192",
        "--slots",
        "2",
        "--idle-unload",
        "0",
        "--mem-budget",
        "7",
    ]
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    return {
        "kapitsa_ane_on": RuntimeCondition(
            label="kapitsa_ane_on",
            cmd=kapitsa_base_cmd,
            env_overrides=dict(base_env),
            model_id="qwen3.5-4b",
            extra_body=dict(no_think),
            wait_for_log_marker="NI_ANE: Neural Engine program ready",
        ),
        "kapitsa_ane_off": RuntimeCondition(
            label="kapitsa_ane_off",
            cmd=kapitsa_base_cmd,
            env_overrides={**base_env, "NI_ANE": "0"},
            model_id="qwen3.5-4b",
            extra_body=dict(no_think),
        ),
        "mlx_lm": RuntimeCondition(
            label="mlx_lm",
            cmd=[
                str(MLX_SERVER_BIN),
                "--model",
                MLX_MODEL_ID,
                "--host",
                "127.0.0.1",
                "--port",
                "18080",
            ],
            env_overrides=dict(base_env),
            model_id=MLX_MODEL_ID,
            extra_body=dict(no_think),
            use_response_format=True,
        ),
        "llama_cpp": RuntimeCondition(
            label="llama_cpp",
            cmd=[
                str(LLAMA_SERVER_BIN),
                "-m",
                str(GGUF_MODEL_PATH),
                "--host",
                "127.0.0.1",
                "--port",
                "18080",
                "-ngl",
                "99",
                "-c",
                "8192",
                "-np",
                "2",
            ],
            env_overrides=dict(base_env),
            model_id="Qwen3.5-4B-Q4_K_M.gguf",
            extra_body=dict(no_think),
        ),
    }


def run_condition(
    cond: RuntimeCondition,
    *,
    output_dir: Path,
    logs_dir: Path,
    tasks_path: Path,
    c1_trials: int = 2,
    c2_trials: int = 1,
) -> dict[str, Any]:
    wait_for_port_free("127.0.0.1", 18080, timeout_sec=10.0)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{cond.label}.log"

    env = os.environ.copy()
    env.update(cond.env_overrides)

    print(f"\n=== Starting {cond.label} ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cond.cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        try:
            models = wait_for_http_ready("http://127.0.0.1:18080/v1", proc, timeout_sec=240.0)
            print(f"[{cond.label}] ready pid={proc.pid} models={models[:3]}", flush=True)
            if cond.wait_for_log_marker:
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
                    if (
                        cond.wait_for_log_marker in log_text
                        or "NI_ANE: Neural Engine FFN split" in log_text
                    ):
                        print(
                            f"[{cond.label}] observed ANE ready marker",
                            flush=True,
                        )
                        break
                    time.sleep(1.0)
            model_to_use = cond.model_id
            if models and cond.label in {"mlx_lm", "llama_cpp"}:
                model_to_use = models[0]
            rss_loaded = read_process_tree_rss_mib(proc.pid)
            print(
                f"[{cond.label}] loaded footprint={rss_loaded} MiB, model={model_to_use}",
                flush=True,
            )
            summary = run_phase1_runtime(
                runtime_label=cond.label,
                base_url="http://127.0.0.1:18080/v1",
                model=model_to_use,
                tasks_path=tasks_path,
                output_dir=output_dir,
                server_pid=proc.pid,
                c1_trials=c1_trials,
                c2_trials=c2_trials,
                extra_body=cond.extra_body,
                use_response_format=cond.use_response_format,
            )
            return summary
        finally:
            print(f"[{cond.label}] shutting down pid={proc.pid}...", flush=True)
            terminate_server(proc)
            print(f"[{cond.label}] stopped cleanly; port 18080 free.", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential Phase 1 runtime matrix runner")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["kapitsa_ane_on", "kapitsa_ane_off", "mlx_lm", "llama_cpp"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVAL_ROOT / "benchmarks" / "phase1-m1-16gb-20261126",
    )
    parser.add_argument("--logs-dir", type=Path, default=EVAL_ROOT / "logs")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_PHASE1_TASKS_PATH)
    parser.add_argument("--c1-trials", type=int, default=2)
    parser.add_argument("--c2-trials", type=int, default=1)
    args = parser.parse_args(argv)

    cond_map = default_conditions()
    for name in args.conditions:
        if name not in cond_map:
            parser.error(f"Unknown condition {name!r}. Valid: {sorted(cond_map)}")

    for name in args.conditions:
        run_condition(
            cond_map[name],
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
            tasks_path=args.tasks,
            c1_trials=args.c1_trials,
            c2_trials=args.c2_trials,
        )
        time.sleep(3.0)

    agg = aggregate_summaries(args.output_dir)
    print("\n=== AGGREGATED COMPARISON ===")
    print(json.dumps(agg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
