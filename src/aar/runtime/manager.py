"""Exclusive Tier-1 / Tier-2 Local Inference Runtime Lifecycle Manager.

Manages local inference subprocesses safely on memory-constrained hardware
(e.g. Apple M1 16GB):
- Tier-1 (Kapitsa ANE ON): ``--private --local --host 127.0.0.1 --port 18080
  --disk-cache 0 --slots 1 --mem-budget 6 --dflash none --idle-unload 5`` with
  ``KAPITSA_HOME`` and ``HF_HOME`` isolated on SSD480.
- Tier-2 (optional local burst, e.g. ``llama-cpp-inkling`` with ``Inkling-2-Mini``
  Q2/IQ2): ``-ngl 99 -np 1 -c 8192 -ctk q8_0 -ctv q4_0``.
- Strict mutual exclusion: stops/unloads Tier-1 and verifies port release +
  memory settle before launching Tier-2; auto-returns to Tier-1 after idle
  timeout or burst completion.
- Queries ``MemoryGovernor`` before launching Tier-2; refuses burst when memory
  pressure exceeds threshold (default 80%) or free swap is unsafe, returning a
  structured fallback decision (``tier2_remote`` or ``tier1_local``).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from aar.config import AARConfig, is_loopback_host
from aar.memory_governor.governor import HeadroomDecision, MemoryGovernor

ManagedTier = Literal["stopped", "tier1_local", "tier2_local_burst"]


class ProcessHandle(Protocol):
    """Minimal subprocess protocol enabling deterministic mock injection in tests."""

    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class LaunchSpec(BaseModel):
    """Fully resolved, isolated command and environment for a local runtime."""

    tier: Literal["tier1_local", "tier2_local_burst"]
    binary: str
    args: list[str]
    env: dict[str, str]
    host: str
    port: int

    @property
    def argv(self) -> list[str]:
        return [self.binary, *self.args]

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


class SwitchResult(BaseModel):
    """Structured outcome of requesting a runtime tier activation or switch."""

    requested_tier: str
    active_tier: ManagedTier
    admitted: bool
    switched: bool = False
    fallback_tier: Literal["tier1_local", "tier2_local_burst", "tier2_remote", "none"] = "none"
    reason: str = ""
    reasons: list[str] = Field(default_factory=list)
    launch_spec: LaunchSpec | None = None
    headroom: HeadroomDecision | None = None


class RuntimeStatus(BaseModel):
    """Observable status snapshot of ``RuntimeManager``."""

    active_tier: ManagedTier
    pid: int | None = None
    host: str
    port: int
    dry_run: bool
    tier2_local_enabled: bool
    remote_fallback_available: bool
    switch_count: int
    refusal_count: int
    last_reason: str = ""
    last_burst_activity_ts: float | None = None


class _DryRunProcess:
    """In-memory handle returned when ``RuntimeManager(dry_run=True)`` launches a spec."""

    _next_pid = 90000

    def __init__(self) -> None:
        _DryRunProcess._next_pid += 1
        self._pid = _DryRunProcess._next_pid
        self._returncode: int | None = None

    @property
    def pid(self) -> int:
        return self._pid

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        self._returncode = 0

    def kill(self) -> None:
        self._returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


def locate_kapitsa_binary(eval_root: Path, explicit: Path | None = None) -> str:
    """Locate Kapitsa binary from explicit path, SSD480 isolated dir, or PATH."""
    if explicit is not None:
        return str(explicit)
    kapitsa_dir = eval_root / "kapitsa-bin"
    if kapitsa_dir.is_dir():
        candidates = sorted(kapitsa_dir.glob("kapitsa-*/kapitsa"), reverse=True)
        candidates.append(kapitsa_dir / "kapitsa")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    found = shutil.which("kapitsa")
    return found or str(kapitsa_dir / "kapitsa")


def locate_tier2_llama_binary(eval_root: Path, explicit: Path | None = None) -> str:
    """Locate isolated ``llama-server`` binary for Tier-2 burst (preferring SSD480 build)."""
    if explicit is not None:
        return str(explicit)
    isolated_candidates = [
        eval_root / "llama-cpp-inkling" / "build" / "bin" / "llama-server",
        eval_root / "llama-cpp-inkling" / "llama-server",
    ]
    for candidate in isolated_candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("llama-server")
    if found:
        return found
    for fallback in (Path("/opt/homebrew/bin/llama-server"), Path("/usr/local/bin/llama-server")):
        if fallback.is_file():
            return str(fallback)
    return str(eval_root / "llama-cpp-inkling" / "llama-server")


def build_kapitsa_launch_spec(
    config: AARConfig,
    *,
    binary: Path | None = None,
    model: str | None = None,
    host: str | None = None,
    port: int | None = None,
    slots: int = 1,
    context_tokens: int | None = None,
    mem_budget_gib: int | None = None,
    dflash: str | None = None,
    idle_unload_min: int | None = None,
    disk_cache: int = 0,
) -> LaunchSpec:
    """Construct a safe, isolated Tier-1 Kapitsa launch spec grounded in Phase 1 / ADR-001."""
    bind_host = host or config.bind_host
    bind_port = port if port is not None else config.port
    if not config.allow_non_loopback and not is_loopback_host(bind_host):
        raise ValueError(
            f"Refusing to launch Kapitsa on non-loopback host {bind_host!r} without explicit opt-in"
        )
    eff_dflash = dflash or config.tier1_dflash
    if eff_dflash not in {"none", "auto"}:
        raise ValueError(f"Invalid dflash mode {eff_dflash!r}; expected 'none' or 'auto'")
    eff_context = (
        context_tokens if context_tokens is not None else config.tier1_context_tokens
    )
    eff_mem = mem_budget_gib if mem_budget_gib is not None else config.tier1_mem_budget_gib
    eff_idle = idle_unload_min if idle_unload_min is not None else config.tier1_idle_unload_min
    eff_model = model or config.tier1_model

    args = [
        "serve",
        "--model",
        eff_model,
        "--private",
        "--local",
        "--host",
        bind_host,
        "--port",
        str(bind_port),
        "--disk-cache",
        str(disk_cache),
        "--context",
        str(max(512, eff_context)),
        "--slots",
        str(max(1, slots)),
        "--mem-budget",
        str(max(1, eff_mem)),
        "--dflash",
        eff_dflash,
        "--idle-unload",
        str(max(0, eff_idle)),
    ]
    env = {
        "KAPITSA_HOME": str(config.kapitsa_home),
        "HF_HOME": str(config.hf_home),
        "AAR_EVAL_ROOT": str(config.eval_root),
    }
    return LaunchSpec(
        tier="tier1_local",
        binary=locate_kapitsa_binary(config.eval_root, explicit=binary),
        args=args,
        env=env,
        host=bind_host,
        port=bind_port,
    )


def build_tier2_llama_launch_spec(
    config: AARConfig,
    *,
    binary: Path | None = None,
    gguf_path: Path | None = None,
    host: str | None = None,
    port: int | None = None,
    ctx_size: int = 8192,
    n_gpu_layers: int = 99,
    parallel_slots: int = 1,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q4_0",
) -> LaunchSpec:
    """Construct a safe, isolated Tier-2 burst ``llama-server`` launch spec."""
    bind_host = host or config.bind_host
    bind_port = port if port is not None else config.port
    if not config.allow_non_loopback and not is_loopback_host(bind_host):
        raise ValueError(
            f"Refusing to launch llama-server on non-loopback host {bind_host!r} "
            "without explicit opt-in"
        )
    model_path = gguf_path or config.tier2_local_gguf_path
    if model_path is None:
        model_path = config.eval_root / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"

    args = [
        "-m",
        str(model_path),
        "--host",
        bind_host,
        "--port",
        str(bind_port),
        "-ngl",
        str(n_gpu_layers),
        "-np",
        str(max(1, parallel_slots)),
        "-c",
        str(max(512, ctx_size)),
        "-ctk",
        cache_type_k,
        "-ctv",
        cache_type_v,
    ]
    env = {
        "HF_HOME": str(config.hf_home),
        "AAR_EVAL_ROOT": str(config.eval_root),
    }
    return LaunchSpec(
        tier="tier2_local_burst",
        binary=locate_tier2_llama_binary(
            config.eval_root,
            explicit=binary or config.tier2_local_binary,
        ),
        args=args,
        env=env,
        host=bind_host,
        port=bind_port,
    )


def is_port_free(host: str, port: int) -> bool:
    """Return True if nothing is currently listening on ``(host, port)``."""
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return False
    except OSError:
        return True


def default_http_health_check(base_url: str) -> bool:
    """Return True if ``GET <base_url>/models`` responds with HTTP 200."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/models", timeout=1.5)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _default_subprocess_launcher(spec: LaunchSpec) -> ProcessHandle:
    merged_env = os.environ.copy()
    merged_env.update(spec.env)
    log_path_raw = os.environ.get("AAR_KAPITSA_LOG_PATH", "").strip()
    if log_path_raw and spec.tier == "tier1_local":
        log_path = Path(log_path_raw)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_file:
            return subprocess.Popen(
                spec.argv,
                env=merged_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
    return subprocess.Popen(
        spec.argv,
        env=merged_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


ProcessLauncherFn = Callable[[LaunchSpec], ProcessHandle]
PortFreeCheckerFn = Callable[[str, int], bool]
HealthCheckerFn = Callable[[str], bool]
SleepFn = Callable[[float], None]
ClockFn = Callable[[], float]


class RuntimeManager:
    """Manages exclusive Tier-1 (Kapitsa) and Tier-2 (local burst) lifecycles."""

    def __init__(
        self,
        config: AARConfig | None = None,
        *,
        memory_governor: MemoryGovernor | None = None,
        dry_run: bool = False,
        process_launcher: ProcessLauncherFn | None = None,
        port_free_checker: PortFreeCheckerFn | None = None,
        health_checker: HealthCheckerFn | None = None,
        sleep_fn: SleepFn | None = None,
        clock_fn: ClockFn | None = None,
        stop_timeout_sec: float = 10.0,
        port_release_timeout_sec: float = 10.0,
        ready_timeout_sec: float = 45.0,
        memory_settle_sec: float = 1.0,
        kapitsa_binary: Path | None = None,
        tier2_binary: Path | None = None,
        tier2_gguf_path: Path | None = None,
    ) -> None:
        self.config = config or AARConfig()
        self.memory_governor = memory_governor or MemoryGovernor(
            memory_budget_gib=self.config.memory_budget_gib,
            max_swap_delta_mib=self.config.max_swap_delta_mib,
            sustained_growth_samples=self.config.sustained_swap_growth_samples,
        )
        self.dry_run = dry_run
        self._launcher: ProcessLauncherFn = (
            process_launcher
            if process_launcher is not None
            else ((lambda _spec: _DryRunProcess()) if dry_run else _default_subprocess_launcher)
        )
        self._port_free_checker: PortFreeCheckerFn = (
            port_free_checker
            if port_free_checker is not None
            else ((lambda _h, _p: True) if dry_run else is_port_free)
        )
        self._health_checker: HealthCheckerFn = (
            health_checker
            if health_checker is not None
            else ((lambda _url: True) if dry_run else default_http_health_check)
        )
        self._sleep: SleepFn = sleep_fn or ((lambda _s: None) if dry_run else time.sleep)
        self._clock: ClockFn = clock_fn or time.monotonic

        self.stop_timeout_sec = stop_timeout_sec
        self.port_release_timeout_sec = port_release_timeout_sec
        self.ready_timeout_sec = ready_timeout_sec
        self.memory_settle_sec = memory_settle_sec
        self._kapitsa_binary = kapitsa_binary
        self._tier2_binary = tier2_binary
        self._tier2_gguf_path = tier2_gguf_path

        self._lock = threading.RLock()
        self._active_tier: ManagedTier = "stopped"
        self._proc: ProcessHandle | None = None
        self._active_spec: LaunchSpec | None = None
        self._last_burst_activity_ts: float | None = None
        self._switch_count = 0
        self._refusal_count = 0
        self._last_reason = "initialized"
        self.launch_history: list[LaunchSpec] = []

    @property
    def active_tier(self) -> ManagedTier:
        with self._lock:
            self._reconcile_dead_process_locked()
            return self._active_tier

    @property
    def remote_fallback_available(self) -> bool:
        return bool(self.config.tier2_remote_base_url)

    def build_tier1_spec(self) -> LaunchSpec:
        """Build the Tier-1 Kapitsa ANE ON launch spec from current config."""
        return build_kapitsa_launch_spec(
            self.config,
            binary=self._kapitsa_binary,
            slots=self.config.max_concurrency,
        )

    def build_tier2_spec(self) -> LaunchSpec:
        """Build the Tier-2 local burst ``llama-server`` launch spec from current config."""
        return build_tier2_llama_launch_spec(
            self.config,
            binary=self._tier2_binary,
            gguf_path=self._tier2_gguf_path,
        )

    def ensure_tier1(self) -> SwitchResult:
        """Ensure Tier-1 Kapitsa is active, cleanly stopping Tier-2 first if running."""
        with self._lock:
            self._reconcile_dead_process_locked()
            if self._active_tier == "tier1_local" and self._is_running_locked():
                return SwitchResult(
                    requested_tier="tier1_local",
                    active_tier="tier1_local",
                    admitted=True,
                    switched=False,
                    fallback_tier="tier1_local",
                    reason="tier1_already_active",
                    launch_spec=self._active_spec,
                )

            if self._active_tier == "tier2_local_burst":
                self._stop_current_locked(wait_settle=True)

            spec = self.build_tier1_spec()
            return self._start_spec_locked(spec, reason="started_tier1_local")

    def ensure_tier2_burst(self) -> SwitchResult:
        """Activate exclusive Tier-2 local burst if enabled and admitted by MemoryGovernor."""
        with self._lock:
            self._reconcile_dead_process_locked()

            if not self.config.tier2_local_enabled:
                self._refusal_count += 1
                fallback: Literal["tier2_remote", "tier1_local"] = (
                    "tier2_remote" if self.remote_fallback_available else "tier1_local"
                )
                self._last_reason = "tier2_local_disabled"
                return SwitchResult(
                    requested_tier="tier2_local_burst",
                    active_tier=self._active_tier,
                    admitted=False,
                    switched=False,
                    fallback_tier=fallback,
                    reason="tier2_local_disabled",
                    reasons=["Tier-2 local burst is disabled in configuration"],
                )

            headroom = self.memory_governor.check_tier2_headroom(
                max_pressure_pct=self.config.tier2_local_max_pressure_pct,
                min_free_swap_mib=self.config.tier2_local_min_free_swap_mib,
                remote_available=self.remote_fallback_available,
            )
            if not headroom.allowed:
                self._refusal_count += 1
                self._last_reason = "memory_governor_refused_tier2_local"
                return SwitchResult(
                    requested_tier="tier2_local_burst",
                    active_tier=self._active_tier,
                    admitted=False,
                    switched=False,
                    fallback_tier=headroom.recommended_fallback,
                    reason="memory_governor_refused_tier2_local",
                    reasons=headroom.reasons,
                    headroom=headroom,
                )

            if self._active_tier == "tier2_local_burst" and self._is_running_locked():
                self._last_burst_activity_ts = self._clock()
                return SwitchResult(
                    requested_tier="tier2_local_burst",
                    active_tier="tier2_local_burst",
                    admitted=True,
                    switched=False,
                    fallback_tier="tier2_local_burst",
                    reason="tier2_already_active",
                    launch_spec=self._active_spec,
                    headroom=headroom,
                )

            # Strict mutual exclusion: gracefully stop/unload Tier-1 + port release + settle
            if self._active_tier == "tier1_local":
                self._stop_current_locked(wait_settle=True)

            spec = self.build_tier2_spec()
            res = self._start_spec_locked(spec, reason="started_tier2_local_burst")
            res.headroom = headroom
            if res.admitted:
                self._last_burst_activity_ts = self._clock()
            return res

    def ensure_tier(self, tier: str) -> SwitchResult:
        """Dispatch to ``ensure_tier1`` or ``ensure_tier2_burst`` (remote needs no local swap)."""
        if tier == "tier1_local":
            return self.ensure_tier1()
        if tier == "tier2_local_burst":
            return self.ensure_tier2_burst()
        with self._lock:
            self._reconcile_dead_process_locked()
            return SwitchResult(
                requested_tier=tier,
                active_tier=self._active_tier,
                admitted=True,
                switched=False,
                fallback_tier="tier2_remote" if tier == "tier2_remote" else "none",
                reason="remote_tier_no_local_switch",
            )

    def finish_tier2_burst(self, *, restore_tier1: bool = True) -> SwitchResult:
        """Unload Tier-2 after burst completion and optionally restore Tier-1."""
        with self._lock:
            self._reconcile_dead_process_locked()
            if self._active_tier == "tier2_local_burst":
                self._stop_current_locked(wait_settle=True)
                self._last_burst_activity_ts = None
            if restore_tier1:
                return self.ensure_tier1()
            return SwitchResult(
                requested_tier="stopped",
                active_tier=self._active_tier,
                admitted=True,
                switched=True,
                fallback_tier="none",
                reason="tier2_burst_released",
            )

    def check_idle_return(self, *, now: float | None = None) -> SwitchResult | None:
        """Auto-return to Tier-1 if Tier-2 burst has been idle longer than configured timeout."""
        with self._lock:
            self._reconcile_dead_process_locked()
            if self._active_tier != "tier2_local_burst":
                return None
            if self._last_burst_activity_ts is None:
                return None
            current = self._clock() if now is None else now
            idle_sec = current - self._last_burst_activity_ts
            if idle_sec >= self.config.tier2_local_idle_timeout_sec:
                return self.finish_tier2_burst(restore_tier1=True)
            return None

    def stop_all(self) -> None:
        """Gracefully terminate whichever managed inference subprocess is running."""
        with self._lock:
            self._stop_current_locked(wait_settle=False)
            self._last_burst_activity_ts = None
            self._last_reason = "stopped_all"

    def status(self) -> RuntimeStatus:
        """Return a structured status snapshot."""
        with self._lock:
            self._reconcile_dead_process_locked()
            pid = (
                self._proc.pid
                if (self._proc is not None and self._proc.poll() is None)
                else None
            )
            return RuntimeStatus(
                active_tier=self._active_tier,
                pid=pid,
                host=self.config.bind_host,
                port=self.config.port,
                dry_run=self.dry_run,
                tier2_local_enabled=self.config.tier2_local_enabled,
                remote_fallback_available=self.remote_fallback_available,
                switch_count=self._switch_count,
                refusal_count=self._refusal_count,
                last_reason=self._last_reason,
                last_burst_activity_ts=self._last_burst_activity_ts,
            )

    def _is_running_locked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reconcile_dead_process_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
            self._active_spec = None
            self._active_tier = "stopped"

    def _stop_current_locked(self, *, wait_settle: bool) -> None:
        proc = self._proc
        spec = self._active_spec
        self._proc = None
        self._active_spec = None
        self._active_tier = "stopped"

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=self.stop_timeout_sec)
            except Exception:
                proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=3.0)

        if spec is not None:
            self._wait_for_port_release_locked(spec.host, spec.port)
        if wait_settle and self.memory_settle_sec > 0:
            self._sleep(self.memory_settle_sec)

    def _wait_for_port_release_locked(self, host: str, port: int) -> bool:
        deadline = self._clock() + self.port_release_timeout_sec
        attempts = 0
        while True:
            if self._port_free_checker(host, port):
                return True
            attempts += 1
            if self._clock() >= deadline or attempts >= 100:
                return False
            self._sleep(0.1)

    def _start_spec_locked(self, spec: LaunchSpec, *, reason: str) -> SwitchResult:
        if not self._wait_for_port_release_locked(spec.host, spec.port):
            self._last_reason = f"port_{spec.port}_busy"
            return SwitchResult(
                requested_tier=spec.tier,
                active_tier="stopped",
                admitted=False,
                switched=False,
                fallback_tier="tier2_remote" if self.remote_fallback_available else "none",
                reason=self._last_reason,
                reasons=[f"Port {spec.host}:{spec.port} did not release before launch"],
                launch_spec=spec,
            )

        proc = self._launcher(spec)
        self.launch_history.append(spec)

        deadline = self._clock() + self.ready_timeout_sec
        ready = False
        attempts = 0
        while True:
            if proc.poll() is not None:
                break
            if self._health_checker(spec.base_url):
                ready = True
                break
            attempts += 1
            if self._clock() >= deadline or attempts >= 200:
                break
            self._sleep(0.25)

        if not ready:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
            self._last_reason = f"launch_unhealthy_{spec.tier}"
            return SwitchResult(
                requested_tier=spec.tier,
                active_tier="stopped",
                admitted=False,
                switched=False,
                fallback_tier="tier2_remote" if self.remote_fallback_available else "none",
                reason=self._last_reason,
                reasons=[f"{spec.tier} failed readiness check at {spec.base_url}"],
                launch_spec=spec,
            )

        self._proc = proc
        self._active_spec = spec
        self._active_tier = spec.tier
        self._switch_count += 1
        self._last_reason = reason
        return SwitchResult(
            requested_tier=spec.tier,
            active_tier=spec.tier,
            admitted=True,
            switched=True,
            fallback_tier=spec.tier,
            reason=reason,
            launch_spec=spec,
        )


__all__ = [
    "LaunchSpec",
    "ManagedTier",
    "ProcessHandle",
    "RuntimeManager",
    "RuntimeStatus",
    "SwitchResult",
    "build_kapitsa_launch_spec",
    "build_tier2_llama_launch_spec",
    "is_port_free",
    "locate_kapitsa_binary",
    "locate_tier2_llama_binary",
]
