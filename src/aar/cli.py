"""Command-line interface for AOI Adaptive Runtime (AAR).

Subcommands:
- ``aar preflight``: Read-only local environment, memory/swap, disk, FTS5, and runtime check.
- ``aar doctor``: Diagnostics for SSD480 isolation, runtimes, swap/pressure, and M1 16GB profile.
- ``aar serve``: Local OpenAI-compatible AAR gateway (default ``127.0.0.1:18090``).
- ``aar ask``: Daily CLI client with optional FTS5 ``--session`` context compilation.
- ``aar smoke``: Fast end-to-end smoke benchmark using ``MockAdapter``.
- ``aar bench``: Full benchmark runner supporting ``mock`` or ``openai`` local adapters.
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sqlite3
import sys
from pathlib import Path
from typing import Any

import httpx

from aar import __version__
from aar.adapters.base import CompletionRequest, Message, RuntimeAdapter
from aar.adapters.mock import MockAdapter
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.cache_coordinator import CacheCoordinator
from aar.config import AARConfig, validate_endpoint_url
from aar.context_compiler import ContextCompiler, ContextStore
from aar.gateway import AARGateway, AARGatewayServer, validate_gateway_bind
from aar.memory_governor import MemoryGovernor
from aar.router import CapabilityRouter
from aar.runtime import RuntimeManager, build_kapitsa_launch_spec
from aar.scheduler import AdaptiveComputeScheduler
from aar.telemetry.metrics import collect_system_snapshot
from benchmarks.runner import (
    DEFAULT_SMOKE_TASKS_PATH,
    build_adapter,
    run_benchmark,
)

OPTIONAL_BINARIES = ("kapitsa", "mlx_lm.server", "llama-server", "macmon", "powermetrics")


def _normalize_v1_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def _locate_optional_tool(name: str, eval_root: Path) -> str | None:
    """Locate a runtime/telemetry tool in PATH or isolated ``eval_root`` locations."""
    found = shutil.which(name)
    if found:
        return found
    candidates: list[Path] = []
    if name == "kapitsa":
        kapitsa_dir = eval_root / "kapitsa-bin"
        if kapitsa_dir.is_dir():
            candidates.extend(sorted(kapitsa_dir.glob("kapitsa-*/kapitsa"), reverse=True))
            candidates.append(kapitsa_dir / "kapitsa")
    elif name in {"mlx_lm.server", "mlx_lm"}:
        candidates.append(eval_root / "venvs" / "mlx-lm" / "bin" / "mlx_lm.server")
    elif name == "llama-server":
        candidates.extend(
            [
                eval_root / "llama-cpp-inkling" / "build" / "bin" / "llama-server",
                eval_root / "llama-cpp-inkling" / "llama-server",
                Path("/opt/homebrew/bin/llama-server"),
                Path("/usr/local/bin/llama-server"),
            ]
        )
    elif name == "macmon":
        candidates.extend([Path("/opt/homebrew/bin/macmon"), Path("/usr/local/bin/macmon")])
    elif name == "powermetrics":
        candidates.append(Path("/usr/bin/powermetrics"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _check_sqlite_fts5() -> tuple[bool, str]:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
            return True, sqlite3.sqlite_version
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return False, f"{sqlite3.sqlite_version} ({exc})"


def run_preflight(config: AARConfig) -> dict[str, Any]:
    """Run read-only preflight diagnostics and return a structured report."""
    fts5_ok, sqlite_info = _check_sqlite_fts5()
    py_ok = sys.version_info >= (3, 12)
    snapshot = collect_system_snapshot(disk_paths=(Path("/"), config.eval_root))
    optional_tools = {
        name: _locate_optional_tool(name, config.eval_root) for name in OPTIONAL_BINARIES
    }

    warnings: list[str] = []
    for disk in snapshot.disks:
        if disk.path == "/" and disk.free_gib is not None and disk.free_gib < 20.0:
            warnings.append(
                f"Internal disk '/' has only {disk.free_gib:.1f} GiB free; "
                f"keep caches/weights on {config.eval_root}."
            )
        if disk.path == str(config.eval_root) and not disk.exists:
            parent_root = Path("/Volumes/SSD480")
            if not parent_root.exists():
                warnings.append(
                    f"External SSD root {parent_root} is not mounted; "
                    f"AAR_EVAL_ROOT={config.eval_root} unavailable."
                )

    if snapshot.swap and snapshot.swap.used_mib >= 4096.0:
        warnings.append(
            f"Host swap is already elevated ({snapshot.swap.used_mib:.1f} / "
            f"{snapshot.swap.total_mib:.1f} MiB); MemoryGovernor will monitor deltas."
        )

    return {
        "aar_version": __version__,
        "ok": py_ok and fts5_ok,
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "ok": py_ok,
        },
        "sqlite": {
            "version": sqlite_info,
            "fts5": fts5_ok,
        },
        "config": {
            "bind_host": config.bind_host,
            "port": config.port,
            "gateway_host": config.gateway_host,
            "gateway_port": config.gateway_port,
            "adapter_base_url": config.adapter_base_url,
            "eval_root": str(config.eval_root),
            "memory_budget_gib": config.memory_budget_gib,
            "max_swap_delta_mib": config.max_swap_delta_mib,
        },
        "host": snapshot.model_dump(),
        "optional_runtimes": optional_tools,
        "warnings": warnings,
    }


def run_doctor(config: AARConfig) -> dict[str, Any]:
    """Run Phase 2 daily readiness diagnostics and recommend optimal M1 16GB profile."""
    preflight = run_preflight(config)
    gov = MemoryGovernor(
        memory_budget_gib=config.memory_budget_gib,
        max_swap_delta_mib=config.max_swap_delta_mib,
        sustained_growth_samples=config.sustained_swap_growth_samples,
    )
    headroom = gov.check_tier2_headroom(
        max_pressure_pct=config.tier2_local_max_pressure_pct,
        min_free_swap_mib=config.tier2_local_min_free_swap_mib,
        remote_available=bool(config.tier2_remote_base_url),
    )

    ssd_mount = Path("/Volumes/SSD480")
    ssd_mounted = ssd_mount.is_dir()
    eval_isolated = str(config.eval_root).startswith("/Volumes/")
    hf_isolated = str(config.hf_home).startswith("/Volumes/")
    kapitsa_isolated = str(config.kapitsa_home).startswith("/Volumes/")

    inkling_bin = next(
        (
            str(p)
            for p in (
                config.eval_root / "llama-cpp-inkling" / "build" / "bin" / "llama-server",
                config.eval_root / "llama-cpp-inkling" / "llama-server",
            )
            if p.is_file()
        ),
        None,
    )

    host = preflight["host"]
    total_ram_gib = float(host.get("total_ram_gib", 16.0))
    cpu_brand = str(host.get("cpu_brand", "unknown"))
    if "Apple" in cpu_brand and total_ram_gib <= 20.0:
        rec_profile = "m1_16gb"
        rec_concurrency = 1
        rec_dflash = "none"
        rec_mem_budget = 6
    elif "Apple" in cpu_brand and total_ram_gib >= 32.0:
        rec_profile = "apple_high_ram"
        rec_concurrency = 2
        rec_dflash = "auto"
        rec_mem_budget = min(24, int(total_ram_gib * 0.5))
    else:
        rec_profile = "x86_cpu"
        rec_concurrency = 1
        rec_dflash = "none"
        rec_mem_budget = 6

    kapitsa_spec = build_kapitsa_launch_spec(
        config,
        slots=rec_concurrency,
        mem_budget_gib=rec_mem_budget,
        dflash=rec_dflash,
    )

    tier2_remote_configured = bool(config.tier2_remote_base_url)
    if rec_profile == "m1_16gb":
        tier2_rec = "tier2_remote" if tier2_remote_configured else "tier1_local"
        tier2_check_ok = True
        tier2_detail = (
            f"pressure={headroom.memory_pressure_pct}%, "
            f"free_swap={headroom.free_swap_mib} MiB, "
            f"adr001=Option C (tier2_local rejected on M1 16GB; recommended={tier2_rec})"
        )
        tier2_strategy = "option_c_remote_peer"
    else:
        tier2_check_ok = headroom.allowed
        tier2_detail = (
            f"pressure={headroom.memory_pressure_pct}%, "
            f"free_swap={headroom.free_swap_mib} MiB, "
            f"recommended={headroom.recommended_fallback}"
        )
        tier2_strategy = headroom.recommended_fallback

    checks = [
        {
            "name": "python_and_fts5",
            "ok": preflight["ok"],
            "detail": (
                f"Python {preflight['python']['version']}, "
                f"SQLite {preflight['sqlite']['version']} (FTS5={preflight['sqlite']['fts5']})"
            ),
        },
        {
            "name": "ssd480_isolation",
            "ok": ssd_mounted and eval_isolated and hf_isolated and kapitsa_isolated,
            "detail": (
                f"mounted={ssd_mounted}, eval_root={config.eval_root}, "
                f"hf_home={config.hf_home}, kapitsa_home={config.kapitsa_home}"
            ),
        },
        {
            "name": "tier1_kapitsa",
            "ok": preflight["optional_runtimes"].get("kapitsa") is not None,
            "detail": str(preflight["optional_runtimes"].get("kapitsa") or "missing"),
        },
        {
            "name": "tier2_headroom",
            "ok": tier2_check_ok,
            "detail": tier2_detail,
        },
    ]

    return {
        "aar_version": __version__,
        "ok": preflight["ok"],
        "checks": checks,
        "ssd_isolation": {
            "ssd480_mounted": ssd_mounted,
            "eval_root": str(config.eval_root),
            "hf_home": str(config.hf_home),
            "kapitsa_home": str(config.kapitsa_home),
            "all_isolated_on_external": eval_isolated and hf_isolated and kapitsa_isolated,
        },
        "runtimes": {
            **preflight["optional_runtimes"],
            "llama_cpp_inkling": inkling_bin,
        },
        "memory": {
            "total_ram_gib": total_ram_gib,
            "swap": host.get("swap"),
            "pressure_pct": headroom.memory_pressure_pct,
            "free_swap_mib": headroom.free_swap_mib,
            "tier2_local_admitted": False if rec_profile == "m1_16gb" else headroom.allowed,
            "tier2_reasons": (
                ["ADR-001 rejected Option A (--tier2-local) on M1 16GB; use --tier2-remote-url"]
                if rec_profile == "m1_16gb"
                else headroom.reasons
            ),
        },
        "recommended_profile": {
            "hardware_profile": rec_profile,
            "tier1_runtime": "kapitsa (ANE ON)",
            "tier1_model": config.tier1_model,
            "tier2_strategy": tier2_strategy,
            "tier2_remote_configured": tier2_remote_configured,
            "tier2_remote_base_url": config.tier2_remote_base_url,
            "tier2_remote_model": config.tier2_remote_model,
            "auto_escalate_deep_reasoning": config.auto_escalate_deep_reasoning,
            "max_concurrency": rec_concurrency,
            "dflash": rec_dflash,
            "mem_budget_gib": rec_mem_budget,
            "gateway_url": f"http://{config.gateway_host}:{config.gateway_port}/v1",
            "kapitsa_command": " ".join(kapitsa_spec.argv),
            "serve_command": (
                f"uv run aar serve --managed-kapitsa --dflash {rec_dflash} "
                f"--host {config.gateway_host} --port {config.gateway_port}"
            ),
        },
        "warnings": preflight["warnings"],
    }


def _cmd_preflight(args: argparse.Namespace) -> int:
    cfg = AARConfig.load()
    report = run_preflight(cfg)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        host = report["host"]
        py_status = "ok" if report["python"]["ok"] else "FAIL"
        fts_status = "ok" if report["sqlite"]["fts5"] else "FAIL"
        print(f"AAR Preflight v{report['aar_version']} — {'OK' if report['ok'] else 'FAILED'}")
        print(
            f"  Host       : {host['cpu_brand']} ({host['machine']}), "
            f"RAM {host['total_ram_gib']:.1f} GiB"
        )
        print(f"  Python     : {report['python']['version']} ({py_status})")
        print(f"  SQLite FTS5: {report['sqlite']['version']} ({fts_status})")
        print(
            f"  Bind Policy: {cfg.bind_host}:{cfg.port} "
            f"(loopback-only={not cfg.allow_non_loopback})"
        )
        print(
            f"  RSS        : {host['process_rss_mib']:.1f} MiB "
            f"(budget <= {cfg.memory_budget_gib:.1f} GiB)"
        )
        swap = host.get("swap")
        if swap:
            print(
                f"  Swap       : used {swap['used_mib']:.1f} MiB / "
                f"total {swap['total_mib']:.1f} MiB (free {swap['free_mib']:.1f} MiB)"
            )
        for disk in host["disks"]:
            if disk["free_gib"] is not None:
                status = "mounted" if disk["exists"] else "dir-not-created-yet (parent mounted)"
                print(
                    f"  Disk       : {disk['path']} -> {disk['free_gib']:.1f} GiB free / "
                    f"{disk['total_gib']:.1f} GiB total [{status}]"
                )
            else:
                print(f"  Disk       : {disk['path']} -> not mounted")
        present = [k for k, v in report["optional_runtimes"].items() if v]
        missing = [k for k, v in report["optional_runtimes"].items() if not v]
        print(f"  Runtimes   : present={present or ['none']} missing={missing or ['none']}")
        for warn in report["warnings"]:
            print(f"  [WARN] {warn}")
    return 0 if report["ok"] else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = AARConfig.load()
    report = run_doctor(cfg)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status_label = "READY" if report["ok"] else "NEEDS ATTENTION"
        print(f"AAR Doctor v{report['aar_version']} — {status_label}")
        for chk in report["checks"]:
            mark = "PASS" if chk["ok"] else "WARN"
            print(f"  [{mark}] {chk['name']:<18} {chk['detail']}")
        print("")
        print("Detected Runtimes:")
        for name, path in report["runtimes"].items():
            print(f"  - {name:<18}: {path or 'missing'}")
        rec = report["recommended_profile"]
        print("")
        print(f"Recommended Daily Profile ({rec['hardware_profile']}):")
        print(f"  Tier-1 Runtime : {rec['tier1_runtime']} ({rec['tier1_model']})")
        print(
            f"  Guardrails     : max_concurrency={rec['max_concurrency']}, "
            f"--dflash {rec['dflash']}, --mem-budget {rec['mem_budget_gib']} GiB"
        )
        print(f"  Gateway URL    : {rec['gateway_url']}")
        print(f"  Start Gateway  : {rec['serve_command']}")
        for warn in report["warnings"]:
            print(f"  [WARN] {warn}")
    return 0 if report["ok"] else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    base_cfg = AARConfig.load()
    api_key = args.api_key if args.api_key is not None else base_cfg.gateway_api_key
    allow_non_loopback = bool(args.allow_non_loopback or base_cfg.allow_non_loopback)
    resolved_tier1_model = args.model or (
        "mock-local-small" if args.mock else base_cfg.tier1_model
    )

    cfg = base_cfg.model_copy(
        update={
            "gateway_host": args.host,
            "gateway_port": args.port,
            "gateway_api_key": api_key,
            "allow_non_loopback": allow_non_loopback,
            "max_concurrency": args.max_concurrency,
            "tier1_dflash": args.dflash,
            "tier1_context_tokens": (
                args.context if args.context is not None else base_cfg.tier1_context_tokens
            ),
            "tier1_idle_unload_min": (
                args.idle_unload
                if args.idle_unload is not None
                else base_cfg.tier1_idle_unload_min
            ),
            "request_timeout_sec": (
                args.request_timeout
                if args.request_timeout is not None
                else base_cfg.request_timeout_sec
            ),
            "tier1_model": resolved_tier1_model,
            "default_model": resolved_tier1_model,
            "tier2_local_enabled": bool(args.tier2_local or base_cfg.tier2_local_enabled),
            "tier2_remote_base_url": (
                _normalize_v1_url(args.tier2_remote_url)
                if args.tier2_remote_url
                else base_cfg.tier2_remote_base_url
            ),
            "tier2_remote_model": args.tier2_remote_model or base_cfg.tier2_remote_model,
            "tier2_remote_api_key": args.tier2_remote_api_key or base_cfg.tier2_remote_api_key,
            "tier2_remote_api_key_file": (
                args.tier2_remote_api_key_file or base_cfg.tier2_remote_api_key_file
            ),
            "tier2_remote_thinking_mode": (
                args.tier2_remote_thinking_mode or base_cfg.tier2_remote_thinking_mode
            ),
            "auto_escalate_deep_reasoning": bool(
                args.auto_escalate_deep_reasoning or base_cfg.auto_escalate_deep_reasoning
            ),
        }
    )

    try:
        resolved_remote_api_key = cfg.resolve_tier2_remote_api_key()
    except (ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    gov = MemoryGovernor(
        memory_budget_gib=cfg.memory_budget_gib,
        max_swap_delta_mib=cfg.max_swap_delta_mib,
        sustained_growth_samples=cfg.sustained_swap_growth_samples,
    )

    adapter: RuntimeAdapter
    if args.mock:
        adapter = MockAdapter(model_name=cfg.tier1_model)
    else:
        upstream_url = _normalize_v1_url(args.upstream or cfg.adapter_base_url)
        adapter = OpenAICompatAdapter(
            base_url=upstream_url,
            timeout_sec=cfg.request_timeout_sec,
            max_retries=cfg.max_retries,
            allow_non_loopback=cfg.allow_non_loopback,
            coerce_tool_args=True,
        )

    tier2_remote_adapter: RuntimeAdapter | None = None
    if cfg.tier2_remote_base_url:
        tier2_remote_adapter = OpenAICompatAdapter(
            base_url=cfg.tier2_remote_base_url,
            api_key=resolved_remote_api_key,
            timeout_sec=cfg.request_timeout_sec,
            connect_timeout_sec=cfg.tier2_remote_connect_timeout_sec,
            max_retries=min(cfg.max_retries, 1),
            allow_non_loopback=True,
            coerce_tool_args=True,
        )

    runtime_manager: RuntimeManager | None = None
    if args.managed_kapitsa:
        runtime_manager = RuntimeManager(
            config=cfg,
            memory_governor=gov,
            dry_run=bool(args.mock),
        )

    db_path: str | Path = (
        ":memory:" if args.ephemeral_context else (args.context_db or cfg.context_db_path)
    )
    cache_coord = CacheCoordinator()
    compiler = ContextCompiler(
        store=ContextStore(db_path),
        cache_coordinator=cache_coord,
    )
    scheduler = AdaptiveComputeScheduler(
        hardware_profile=cfg.hardware_profile,
        max_concurrency=cfg.max_concurrency,
        max_queue_depth=cfg.max_queue_depth,
        default_timeout_sec=cfg.request_timeout_sec,
    )
    router = CapabilityRouter(
        primary_model=cfg.tier1_model,
        tier2_local_enabled=cfg.tier2_local_enabled,
        tier2_local_model=cfg.tier2_local_model,
        tier2_remote_enabled=bool(tier2_remote_adapter),
        tier2_remote_model=cfg.tier2_remote_model,
        thinking_param_modes={"tier2_remote": cfg.tier2_remote_thinking_mode},
        memory_governor=gov,
        tier2_max_pressure_pct=cfg.tier2_local_max_pressure_pct,
        tier2_min_free_swap_mib=cfg.tier2_local_min_free_swap_mib,
        auto_escalate_deep_reasoning=cfg.auto_escalate_deep_reasoning,
    )

    gateway = AARGateway(
        adapter=adapter,
        config=cfg,
        scheduler=scheduler,
        router=router,
        context_compiler=compiler,
        cache_coordinator=cache_coord,
        memory_governor=gov,
        runtime_manager=runtime_manager,
        tier2_remote_adapter=tier2_remote_adapter,
        api_key=api_key,
    )

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        validate_gateway_bind(
            cfg.gateway_host,
            allow_non_loopback=cfg.allow_non_loopback,
            api_key=gateway.api_key,
        )
    except ValueError as exc:
        gateway.close()
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if runtime_manager is not None and not args.mock:
        print(
            f"Starting managed Tier-1 Kapitsa ({cfg.tier1_model}, --dflash {cfg.tier1_dflash}) "
            f"on {cfg.bind_host}:{cfg.port}...",
            flush=True,
        )
        try:
            switch = runtime_manager.ensure_tier1()
        except KeyboardInterrupt:
            print("\nInterrupted during managed Kapitsa startup; cleaning up...", flush=True)
            gateway.close()
            return 0
        if not switch.admitted:
            detail = "; ".join(switch.reasons) if switch.reasons else switch.reason
            print(f"[ERROR] Failed to start managed Kapitsa: {detail}", file=sys.stderr)
            gateway.close()
            return 1
        print(
            f"Managed Tier-1 Kapitsa ready (pid={runtime_manager.status().pid}) "
            f"at http://{cfg.bind_host}:{cfg.port}/v1",
            flush=True,
        )

    try:
        server = AARGatewayServer(
            gateway,
            host=cfg.gateway_host,
            port=cfg.gateway_port,
            allow_non_loopback=cfg.allow_non_loopback,
        )
    except (ValueError, OSError) as exc:
        gateway.close()
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    mode_label = "mock" if args.mock else (args.upstream or cfg.adapter_base_url)
    print(f"AAR Gateway v{__version__} listening on {server.base_url}/v1")
    print(
        f"  Upstream       : {mode_label} "
        f"(managed_kapitsa={bool(args.managed_kapitsa)}, dflash={cfg.tier1_dflash})"
    )
    print(
        f"  Guardrails     : max_concurrency={cfg.max_concurrency}, "
        f"auth={'enabled' if bool(api_key) else 'loopback-open'}"
    )
    if cfg.tier2_remote_base_url:
        auth_src = (
            "file"
            if cfg.tier2_remote_api_key_file
            else ("env/flag" if cfg.tier2_remote_api_key else "none")
        )
        print(
            f"  Tier-2 Remote  : {cfg.tier2_remote_base_url} "
            f"(model={cfg.tier2_remote_model}, thinking={cfg.tier2_remote_thinking_mode}, "
            f"auto_escalate={cfg.auto_escalate_deep_reasoning}, auth={auth_src})"
        )
    print(f"  Status         : {server.base_url}/aar/status", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AAR Gateway...", flush=True)
    finally:
        server.shutdown()
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = AARConfig.load()
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("[ERROR] Prompt must be non-empty.", file=sys.stderr)
        return 2

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    if args.mock:
        db_path: str | Path = (
            ":memory:" if not args.session else (args.context_db or cfg.context_db_path)
        )
        store = ContextStore(db_path)
        compiler = ContextCompiler(store=store, cache_coordinator=CacheCoordinator())
        adapter = MockAdapter(model_name=args.model or "mock-local-small")
        router = CapabilityRouter(primary_model=args.model or "mock-local-small")
        try:
            msg_objs = [Message(role=m["role"], content=m["content"]) for m in messages]
            tokens_saved = 0
            if args.session:
                compiled = compiler.compile_messages(msg_objs, session_id=args.session)
                msg_objs = compiled.messages
                tokens_saved = compiled.tokens_saved

            explicit_thinking = (
                True if args.thinking == "on" else (False if args.thinking == "off" else None)
            )
            route = router.route_request(
                messages=msg_objs,
                requested_tier=None if args.tier == "auto" else args.tier,
                explicit_enable_thinking=explicit_thinking,
            )
            resp = adapter.generate(
                CompletionRequest(
                    messages=msg_objs,
                    model=route.model,
                    max_tokens=args.max_tokens,
                    extra_body=route.extra_body,
                )
            )
            if args.session:
                compiler.record_turn(args.session, user_text=prompt, assistant_text=resp.text)

            if args.json:
                print(
                    json.dumps(
                        {
                            "text": resp.text,
                            "model": resp.model,
                            "aar": {
                                "tier": route.tier,
                                "task_kind": route.task_kind,
                                "enable_thinking": route.enable_thinking,
                                "tokens_saved": tokens_saved,
                            },
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(resp.text)
            return 0
        finally:
            adapter.close()
            store.close()

    gateway_url = _normalize_v1_url(
        args.gateway_url or f"http://{cfg.gateway_host}:{cfg.gateway_port}/v1"
    )
    validate_endpoint_url(gateway_url, allow_non_loopback=cfg.allow_non_loopback)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    api_key = args.api_key if args.api_key is not None else cfg.gateway_api_key
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if args.session:
        headers["X-AAR-Session-Id"] = args.session
    if args.tier != "auto":
        headers["X-AAR-Tier"] = args.tier
    if args.thinking == "on":
        headers["X-AAR-Thinking"] = "true"
    elif args.thinking == "off":
        headers["X-AAR-Thinking"] = "false"

    payload: dict[str, Any] = {
        "model": args.model or cfg.tier1_model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }

    try:
        resp = httpx.post(
            f"{gateway_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(cfg.request_timeout_sec),
        )
    except httpx.HTTPError as exc:
        print(
            f"[ERROR] Failed to reach AAR gateway at {gateway_url}: {exc}\n"
            "Hint: start the gateway with `uv run aar serve --mock` or `uv run aar serve`.",
            file=sys.stderr,
        )
        return 1

    if resp.status_code >= 400:
        print(
            f"[ERROR] Gateway returned HTTP {resp.status_code}: {resp.text[:300]}",
            file=sys.stderr,
        )
        return 1

    data = resp.json()
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        content = msg.get("content")
        if content:
            print(content)
        elif msg.get("tool_calls"):
            print(json.dumps(msg["tool_calls"], indent=2, ensure_ascii=False))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    cfg = AARConfig.load()
    adapter = build_adapter("mock", config=cfg, model=args.model)
    out_dir = args.output_dir if args.output_dir is not None else (cfg.artifacts_dir / "smoke")
    try:
        result = run_benchmark(
            adapter=adapter,
            tasks_path=DEFAULT_SMOKE_TASKS_PATH,
            output_dir=out_dir,
            config=cfg,
            model=args.model,
        )
    finally:
        adapter.close()

    s = result.summary
    print(
        f"AAR Smoke [{result.run_id}]: {s.succeeded_tasks}/{s.total_tasks} passed "
        f"(quality={s.mean_quality_score:.3f}, median_ttft={s.median_ttft_ms:.1f}ms, "
        f"peak_rss={s.peak_rss_mib:.1f}MiB, swap_delta={s.max_swap_delta_mib:+.1f}MiB, "
        f"prefix_cache_hit={s.prefix_cache_hit_rate * 100:.0f}%)"
    )
    print(f"  JSONL   : {result.jsonl_path}")
    print(f"  Markdown: {result.markdown_path}")
    return 0 if s.succeeded_tasks == s.total_tasks else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = AARConfig.load()
    adapter = build_adapter(
        args.adapter,
        config=cfg,
        base_url=args.base_url,
        model=args.model,
    )
    try:
        result = run_benchmark(
            adapter=adapter,
            tasks_path=args.tasks,
            output_dir=args.output_dir,
            config=cfg,
            model=args.model,
        )
    finally:
        adapter.close()

    s = result.summary
    print(
        f"AAR Bench [{result.run_id}]: adapter={s.adapter} model={s.model} "
        f"passed={s.succeeded_tasks}/{s.total_tasks} quality={s.mean_quality_score:.3f} "
        f"tasks/hr={s.successful_tasks_per_hour:.1f} peak_rss={s.peak_rss_mib:.1f}MiB"
    )
    print(f"  JSONL   : {result.jsonl_path}")
    print(f"  Markdown: {result.markdown_path}")
    return 0 if s.succeeded_tasks == s.total_tasks else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aar",
        description="AOI Adaptive Runtime (AAR) CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_preflight = subparsers.add_parser(
        "preflight",
        help="Run read-only Mac mini health, memory/swap, disk, and FTS5 checks",
    )
    p_preflight.add_argument("--json", action="store_true", help="Output JSON report")
    p_preflight.set_defaults(func=_cmd_preflight)

    p_doctor = subparsers.add_parser(
        "doctor",
        help="Diagnose SSD480 isolation, runtimes, memory pressure, and M1 16GB profile",
    )
    p_doctor.add_argument("--json", action="store_true", help="Output JSON report")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_serve = subparsers.add_parser(
        "serve",
        help="Start local OpenAI-compatible AAR gateway (default 127.0.0.1:18090)",
    )
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=18090)
    p_serve.add_argument("--api-key", type=str, default=None)
    p_serve.add_argument("--allow-non-loopback", action="store_true")
    p_serve.add_argument("--upstream", type=str, default=None)
    p_serve.add_argument("--managed-kapitsa", action="store_true")
    p_serve.add_argument("--mock", action="store_true")
    p_serve.add_argument("--dflash", choices=["none", "auto"], default="none")
    p_serve.add_argument("--context", type=int, default=None)
    p_serve.add_argument("--idle-unload", type=int, default=None)
    p_serve.add_argument("--request-timeout", type=float, default=None)
    p_serve.add_argument("--model", type=str, default=None)
    p_serve.add_argument("--max-concurrency", type=int, default=1)
    p_serve.add_argument("--context-db", type=Path, default=None)
    p_serve.add_argument("--ephemeral-context", action="store_true")
    p_serve.add_argument("--tier2-local", action="store_true")
    p_serve.add_argument("--tier2-remote-url", type=str, default=None)
    p_serve.add_argument("--tier2-remote-model", type=str, default=None)
    p_serve.add_argument("--tier2-remote-api-key", type=str, default=None)
    p_serve.add_argument("--tier2-remote-api-key-file", type=Path, default=None)
    p_serve.add_argument(
        "--tier2-remote-thinking-mode",
        choices=["none", "chat_template_kwargs"],
        default=None,
    )
    p_serve.add_argument("--auto-escalate-deep-reasoning", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_ask = subparsers.add_parser(
        "ask",
        help="Send a prompt to the AAR gateway (or --mock) with optional FTS5 session memory",
    )
    p_ask.add_argument("prompt", nargs="+", help="Prompt text")
    p_ask.add_argument(
        "--session",
        type=str,
        default=None,
        help="Session ID for FTS5 context compiler",
    )
    p_ask.add_argument("--system", type=str, default=None, help="Optional system prompt")
    p_ask.add_argument(
        "--gateway-url",
        "--url",
        dest="gateway_url",
        type=str,
        default=None,
        help="AAR gateway URL (default: http://127.0.0.1:18090/v1)",
    )
    p_ask.add_argument("--model", type=str, default=None)
    p_ask.add_argument("--thinking", choices=["auto", "on", "off"], default="auto")
    p_ask.add_argument(
        "--tier",
        choices=["auto", "tier1_local", "tier2_local_burst", "tier2_remote"],
        default="auto",
    )
    p_ask.add_argument("--max-tokens", type=int, default=512)
    p_ask.add_argument("--temperature", type=float, default=0.0)
    p_ask.add_argument("--api-key", type=str, default=None)
    p_ask.add_argument("--context-db", type=Path, default=None)
    p_ask.add_argument("--mock", action="store_true")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=_cmd_ask)

    p_smoke = subparsers.add_parser(
        "smoke",
        help="Run fast local smoke benchmark with MockAdapter",
    )
    p_smoke.add_argument("--output-dir", type=Path, default=None)
    p_smoke.add_argument("--model", type=str, default=None)
    p_smoke.set_defaults(func=_cmd_smoke)

    p_bench = subparsers.add_parser(
        "bench",
        help="Run reproducible benchmark suite against mock or local OpenAI-compatible runtime",
    )
    p_bench.add_argument("--adapter", choices=["mock", "openai"], default="mock")
    p_bench.add_argument("--tasks", type=Path, default=DEFAULT_SMOKE_TASKS_PATH)
    p_bench.add_argument("--output-dir", type=Path, default=None)
    p_bench.add_argument("--base-url", type=str, default=None)
    p_bench.add_argument("--model", type=str, default=None)
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
