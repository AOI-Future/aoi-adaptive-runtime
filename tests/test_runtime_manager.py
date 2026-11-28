"""Tests for exclusive Tier-1 / Tier-2 RuntimeManager and MemoryGovernor refusal."""

from __future__ import annotations

from pathlib import Path

import pytest

from aar.config import AARConfig
from aar.memory_governor import MemoryGovernor
from aar.runtime import (
    LaunchSpec,
    RuntimeManager,
    build_kapitsa_launch_spec,
    build_tier2_llama_launch_spec,
)


class _FakeProcess:
    def __init__(self, pid: int, events: list[str], label: str) -> None:
        self._pid = pid
        self._events = events
        self._label = label
        self._rc: int | None = None

    @property
    def pid(self) -> int:
        return self._pid

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self._events.append(f"terminate:{self._label}")
        self._rc = 0

    def kill(self) -> None:
        self._events.append(f"kill:{self._label}")
        self._rc = -9

    def wait(self, timeout: float | None = None) -> int:
        self._events.append(f"wait:{self._label}")
        if self._rc is None:
            self._rc = 0
        return self._rc


def test_launch_specs_are_isolated_and_match_phase1_guardrails() -> None:
    cfg = AARConfig()
    spec1 = build_kapitsa_launch_spec(cfg)
    assert spec1.host == "127.0.0.1"
    assert spec1.port == 18080
    for required_flag in (
        "serve",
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
        "1",
        "--mem-budget",
        "6",
        "--dflash",
        "none",
        "--idle-unload",
        "5",
    ):
        assert required_flag in spec1.args
    assert spec1.env["KAPITSA_HOME"] == "/Volumes/SSD480/aar-eval/kapitsa-home"
    assert spec1.env["HF_HOME"] == "/Volumes/SSD480/aar-eval/hf-cache"

    # Non-loopback rejected by default
    with pytest.raises(ValueError, match="non-loopback"):
        build_kapitsa_launch_spec(cfg, host="0.0.0.0")

    spec2 = build_tier2_llama_launch_spec(
        cfg,
        gguf_path=Path("/Volumes/SSD480/aar-eval/models/Inkling-2-Mini-UD-IQ2_XXS.gguf"),
    )
    assert "-ngl" in spec2.args and "99" in spec2.args
    assert "-np" in spec2.args and "1" in spec2.args
    assert "-c" in spec2.args and "8192" in spec2.args
    assert "-ctk" in spec2.args and "q8_0" in spec2.args
    assert "-ctv" in spec2.args and "q4_0" in spec2.args


def test_mutual_exclusion_order_and_idle_return_to_tier1() -> None:
    events: list[str] = []
    now = [100.0]
    next_pid = [1000]
    port_free_calls = [0]

    def launcher(spec: LaunchSpec) -> _FakeProcess:
        next_pid[0] += 1
        events.append(f"launch:{spec.tier}")
        return _FakeProcess(next_pid[0], events, spec.tier)

    def port_checker(_host: str, _port: int) -> bool:
        port_free_calls[0] += 1
        events.append("check_port_free")
        return True

    def sleep_fn(sec: float) -> None:
        events.append(f"settle:{sec}")
        now[0] += sec

    healthy_gov = MemoryGovernor(
        sampler=lambda: (2500.0, 2000.0),
        pressure_sampler=lambda: (60.0, 2048.0),
    )
    cfg = AARConfig(
        tier2_local_enabled=True,
        tier2_local_idle_timeout_sec=30.0,
    )
    mgr = RuntimeManager(
        config=cfg,
        memory_governor=healthy_gov,
        process_launcher=launcher,
        port_free_checker=port_checker,
        health_checker=lambda _url: True,
        sleep_fn=sleep_fn,
        clock_fn=lambda: now[0],
        memory_settle_sec=1.5,
    )

    # 1. Start Tier-1
    r1 = mgr.ensure_tier1()
    assert r1.admitted is True
    assert r1.active_tier == "tier1_local"
    assert mgr.active_tier == "tier1_local"

    # 2. Switch to Tier-2 -> MUST stop Tier-1, wait, check port release, settle, THEN launch Tier-2
    events.clear()
    r2 = mgr.ensure_tier2_burst()
    assert r2.admitted is True
    assert r2.switched is True
    assert r2.active_tier == "tier2_local_burst"
    assert events.index("terminate:tier1_local") < events.index("launch:tier2_local_burst")
    assert events.index("wait:tier1_local") < events.index("launch:tier2_local_burst")
    assert events.index("check_port_free") < events.index("launch:tier2_local_burst")
    assert events.index("settle:1.5") < events.index("launch:tier2_local_burst")

    # 3. Before idle timeout -> stays on Tier-2
    assert mgr.check_idle_return(now=now[0] + 10.0) is None
    assert mgr.active_tier == "tier2_local_burst"

    # 4. After idle timeout -> stops Tier-2 and auto-restores Tier-1
    events.clear()
    r_idle = mgr.check_idle_return(now=now[0] + 45.0)
    assert r_idle is not None
    assert r_idle.active_tier == "tier1_local"
    assert events.index("terminate:tier2_local_burst") < events.index("launch:tier1_local")

    mgr.stop_all()
    assert mgr.active_tier == "stopped"


def test_runtime_manager_refuses_tier2_under_high_pressure_without_stopping_tier1() -> None:
    pressured_gov = MemoryGovernor(
        sampler=lambda: (4500.0, 7900.0),
        pressure_sampler=lambda: (86.5, 256.0),
    )
    cfg = AARConfig(
        tier2_local_enabled=True,
        tier2_local_max_pressure_pct=80.0,
        tier2_local_min_free_swap_mib=512.0,
        tier2_remote_base_url="http://127.0.0.1:18085/v1",
        tier2_remote_model="inkling-2-mini:nvfp4",
    )
    mgr = RuntimeManager(config=cfg, memory_governor=pressured_gov, dry_run=True)

    r1 = mgr.ensure_tier1()
    assert r1.active_tier == "tier1_local"
    t1_pid = mgr.status().pid

    # Tier-2 request MUST be refused cleanly; Tier-1 remains running untouched
    r2 = mgr.ensure_tier2_burst()
    assert r2.admitted is False
    assert r2.switched is False
    assert r2.active_tier == "tier1_local"
    assert r2.fallback_tier == "tier2_remote"
    assert any("86.5%" in reason for reason in r2.reasons)
    assert any("256.0 MiB" in reason for reason in r2.reasons)
    assert mgr.status().pid == t1_pid
    assert mgr.status().refusal_count == 1
