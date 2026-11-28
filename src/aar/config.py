"""Configuration management for AOI Adaptive Runtime (AAR).

Loads optional ``.env`` files and environment variables with strict validation:
- Loopback-only network binding and adapter endpoints by default (never ``0.0.0.0``)
- Bounded memory, swap, timeout, retry, and execution loop limits
- External SSD paths for caches and evaluation data
"""

from __future__ import annotations

import ipaddress
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator

LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_API_KEY_JSON_FIELDS = ("api_key", "apiKey", "token", "key", "bearer_token", "auth_token")


def load_api_key_file(path: Path | str, *, require_private_mode: bool = True) -> str:
    """Load an API key from a private file (plain text or JSON client-auth file).

    Enforces strict POSIX permissions (``0600`` / ``0400`` — no group/other access)
    by default so secrets never sit in world-readable paths.
    """
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise ValueError(f"Tier-2 remote API key file does not exist: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Tier-2 remote API key path is not a regular file: {resolved}")

    if require_private_mode and os.name == "posix":
        mode = stat.S_IMODE(resolved.stat().st_mode)
        if mode & 0o077:
            raise ValueError(
                f"Tier-2 remote API key file {resolved} has overly permissive mode "
                f"{oct(mode)}; expected 0600 or 0400 (run `chmod 600 {resolved}`)."
            )

    raw = resolved.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Tier-2 remote API key file is empty: {resolved}")

    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Tier-2 remote API key file {resolved} looks like JSON but failed to parse: {exc}"
            ) from exc
        if isinstance(parsed, dict):
            candidates: list[dict[str, object]] = [parsed]
            nested_auth = parsed.get("auth")
            if isinstance(nested_auth, dict):
                candidates.append(nested_auth)
            for container in candidates:
                for field in _API_KEY_JSON_FIELDS:
                    val = container.get(field)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        raise ValueError(
            f"Tier-2 remote API key JSON file {resolved} does not contain a non-empty "
            f"key field ({', '.join(_API_KEY_JSON_FIELDS)})."
        )

    first_line = raw.splitlines()[0].strip()
    if not first_line:
        raise ValueError(f"Tier-2 remote API key file is empty: {resolved}")
    return first_line


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` resolves syntactically to a loopback address."""
    cleaned = host.strip().lower().strip("[]")
    if not cleaned:
        return False
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_endpoint_url(url: str, *, allow_non_loopback: bool = False) -> str:
    """Validate an HTTP(S) runtime endpoint URL against local-only policy."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Endpoint URL must use http or https scheme, got: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"Endpoint URL must include a hostname, got: {url!r}")
    if not allow_non_loopback and not is_loopback_host(parsed.hostname):
        raise ValueError(
            f"Non-loopback endpoint host {parsed.hostname!r} is rejected by default. "
            "Use 127.0.0.1/localhost/::1 or explicitly opt in with allow_non_loopback=True."
        )
    return url.rstrip("/")


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE ``.env`` file without mutating ``os.environ``."""
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        parsed[key] = value
    return parsed


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


class AARConfig(BaseModel):
    """Validated runtime configuration for AOI Adaptive Runtime."""

    eval_root: Path = Field(default=Path("/Volumes/SSD480/aar-eval"))
    hf_home: Path = Field(default=Path("/Volumes/SSD480/aar-eval/hf-cache"))
    kapitsa_home: Path = Field(default=Path("/Volumes/SSD480/aar-eval/kapitsa-home"))
    artifacts_dir: Path = Field(default=Path("artifacts"))

    bind_host: str = Field(default="127.0.0.1")
    port: int = Field(default=18080, ge=1024, le=65535)
    allow_non_loopback: bool = Field(default=False)

    gateway_host: str = Field(default="127.0.0.1")
    gateway_port: int = Field(default=18090, ge=1024, le=65535)
    gateway_api_key: str | None = Field(default=None, repr=False)

    adapter_base_url: str = Field(default="http://127.0.0.1:18080/v1")
    default_model: str = Field(default="mock-local-small")

    hardware_profile: str = Field(default="m1_16gb")
    max_concurrency: int = Field(default=1, ge=1, le=16)
    max_queue_depth: int = Field(default=16, ge=1, le=256)

    tier1_model: str = Field(default="qwen3.5-4b")
    tier1_dflash: str = Field(default="none")
    tier1_context_tokens: int = Field(default=8192, ge=512, le=131072)
    tier1_mem_budget_gib: int = Field(default=6, ge=1, le=64)
    tier1_idle_unload_min: int = Field(default=5, ge=0, le=120)

    tier2_local_enabled: bool = Field(default=False)
    tier2_local_model: str = Field(default="inkling-2-mini-iq2")
    tier2_local_gguf_path: Path | None = Field(default=None)
    tier2_local_binary: Path | None = Field(default=None)
    tier2_local_max_pressure_pct: float = Field(default=80.0, ge=10.0, le=99.0)
    tier2_local_min_free_swap_mib: float = Field(default=512.0, ge=0.0, le=32768.0)
    tier2_local_idle_timeout_sec: float = Field(default=60.0, ge=1.0, le=3600.0)

    tier2_remote_base_url: str | None = Field(default=None)
    tier2_remote_api_key: str | None = Field(default=None, repr=False)
    tier2_remote_api_key_file: Path | None = Field(default=None)
    tier2_remote_model: str | None = Field(default=None)
    tier2_remote_thinking_mode: Literal["none", "chat_template_kwargs"] = Field(default="none")
    tier2_remote_connect_timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    auto_escalate_deep_reasoning: bool = Field(default=False)

    context_db_path: Path = Field(default=Path("artifacts/context.sqlite3"))

    memory_budget_gib: float = Field(default=6.0, gt=0.0, le=64.0)
    max_swap_delta_mib: float = Field(default=256.0, ge=0.0, le=8192.0)
    sustained_swap_growth_samples: int = Field(default=3, ge=2, le=20)

    request_timeout_sec: float = Field(default=30.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_loop_steps: int = Field(default=4, ge=1, le=20)
    step_timeout_sec: float = Field(default=60.0, gt=0.0, le=600.0)

    @model_validator(mode="after")
    def _validate_network_isolation(self) -> AARConfig:
        if not self.allow_non_loopback and not is_loopback_host(self.bind_host):
            raise ValueError(
                f"Non-loopback bind_host {self.bind_host!r} is prohibited by default "
                "(never bind to 0.0.0.0). Use 127.0.0.1, ::1, or localhost."
            )
        if not is_loopback_host(self.gateway_host):
            if not self.allow_non_loopback:
                raise ValueError(
                    f"Non-loopback gateway_host {self.gateway_host!r} is prohibited by default "
                    "(never bind to 0.0.0.0). Use 127.0.0.1, ::1, or localhost."
                )
            if not self.gateway_api_key or not self.gateway_api_key.strip():
                raise ValueError(
                    "Non-loopback gateway_host requires a non-empty gateway_api_key."
                )
        self.adapter_base_url = validate_endpoint_url(
            self.adapter_base_url,
            allow_non_loopback=self.allow_non_loopback,
        )
        if self.tier2_remote_base_url:
            self.tier2_remote_base_url = validate_endpoint_url(
                self.tier2_remote_base_url,
                allow_non_loopback=True,
            )
        if self.tier2_remote_api_key_file is not None and not self.tier2_remote_api_key:
            load_api_key_file(self.tier2_remote_api_key_file)
        if self.tier1_dflash not in {"none", "auto"}:
            raise ValueError(
                f"tier1_dflash must be 'none' or 'auto', got: {self.tier1_dflash!r}"
            )
        return self

    def resolve_tier2_remote_api_key(self) -> str | None:
        """Resolve the Tier-2 remote Bearer API key from direct config or private key file."""
        if self.tier2_remote_api_key and self.tier2_remote_api_key.strip():
            return self.tier2_remote_api_key.strip()
        if self.tier2_remote_api_key_file is not None:
            return load_api_key_file(self.tier2_remote_api_key_file)
        return None

    @property
    def memory_budget_mib(self) -> float:
        """Memory budget converted to MiB."""
        return self.memory_budget_gib * 1024.0

    @classmethod
    def load(
        cls,
        *,
        env_file: Path | None = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> AARConfig:
        """Load configuration from ``.env`` (lowest priority) and environment variables."""
        merged: dict[str, str] = {}
        if env_file is not None:
            merged.update(parse_dotenv_file(env_file))
        source_env = os.environ if environ is None else environ
        merged.update(source_env)

        kwargs: dict[str, object] = {}
        str_map = {
            "AAR_EVAL_ROOT": "eval_root",
            "HF_HOME": "hf_home",
            "KAPITSA_HOME": "kapitsa_home",
            "AAR_ARTIFACTS_DIR": "artifacts_dir",
            "AAR_BIND_HOST": "bind_host",
            "AAR_GATEWAY_HOST": "gateway_host",
            "AAR_GATEWAY_API_KEY": "gateway_api_key",
            "AAR_ADAPTER_BASE_URL": "adapter_base_url",
            "AAR_DEFAULT_MODEL": "default_model",
            "AAR_HARDWARE_PROFILE": "hardware_profile",
            "AAR_TIER1_MODEL": "tier1_model",
            "AAR_TIER1_DFLASH": "tier1_dflash",
            "AAR_TIER2_LOCAL_MODEL": "tier2_local_model",
            "AAR_TIER2_LOCAL_GGUF_PATH": "tier2_local_gguf_path",
            "AAR_TIER2_LOCAL_BINARY": "tier2_local_binary",
            "AAR_TIER2_REMOTE_BASE_URL": "tier2_remote_base_url",
            "AAR_TIER2_REMOTE_API_KEY": "tier2_remote_api_key",
            "AAR_TIER2_REMOTE_API_KEY_FILE": "tier2_remote_api_key_file",
            "AAR_TIER2_REMOTE_MODEL": "tier2_remote_model",
            "AAR_TIER2_REMOTE_THINKING_MODE": "tier2_remote_thinking_mode",
            "AAR_DB_PATH": "context_db_path",
            "AAR_CONTEXT_DB_PATH": "context_db_path",
        }
        for env_key, field_name in str_map.items():
            if env_key in merged and merged[env_key] != "":
                kwargs[field_name] = merged[env_key]

        int_map = {
            "AAR_PORT": "port",
            "AAR_GATEWAY_PORT": "gateway_port",
            "AAR_MAX_CONCURRENCY": "max_concurrency",
            "AAR_MAX_QUEUE_DEPTH": "max_queue_depth",
            "AAR_TIER1_CONTEXT_TOKENS": "tier1_context_tokens",
            "AAR_TIER1_MEM_BUDGET_GIB": "tier1_mem_budget_gib",
            "AAR_TIER1_IDLE_UNLOAD_MIN": "tier1_idle_unload_min",
            "AAR_SUSTAINED_SWAP_GROWTH_SAMPLES": "sustained_swap_growth_samples",
            "AAR_MAX_RETRIES": "max_retries",
            "AAR_MAX_LOOP_STEPS": "max_loop_steps",
        }
        for env_key, field_name in int_map.items():
            if env_key in merged and merged[env_key] != "":
                kwargs[field_name] = int(merged[env_key])

        float_map = {
            "AAR_MEMORY_BUDGET_GIB": "memory_budget_gib",
            "AAR_MAX_SWAP_DELTA_MIB": "max_swap_delta_mib",
            "AAR_REQUEST_TIMEOUT_SEC": "request_timeout_sec",
            "AAR_STEP_TIMEOUT_SEC": "step_timeout_sec",
            "AAR_TIER2_LOCAL_MAX_PRESSURE_PCT": "tier2_local_max_pressure_pct",
            "AAR_TIER2_LOCAL_MIN_FREE_SWAP_MIB": "tier2_local_min_free_swap_mib",
            "AAR_TIER2_LOCAL_IDLE_TIMEOUT_SEC": "tier2_local_idle_timeout_sec",
            "AAR_TIER2_REMOTE_CONNECT_TIMEOUT_SEC": "tier2_remote_connect_timeout_sec",
        }
        for env_key, field_name in float_map.items():
            if env_key in merged and merged[env_key] != "":
                kwargs[field_name] = float(merged[env_key])

        bool_map = {
            "AAR_ALLOW_NON_LOOPBACK": "allow_non_loopback",
            "AAR_TIER2_LOCAL_ENABLED": "tier2_local_enabled",
            "AAR_AUTO_ESCALATE_DEEP_REASONING": "auto_escalate_deep_reasoning",
        }
        for env_key, field_name in bool_map.items():
            if env_key in merged and merged[env_key] != "":
                kwargs[field_name] = _parse_bool(merged[env_key], default=False)

        return cls(**kwargs)
