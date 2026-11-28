"""Unit tests for AARConfig loading and local-only security validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aar.config import AARConfig, is_loopback_host, validate_endpoint_url


def test_default_config_is_loopback_and_ssd_isolated() -> None:
    cfg = AARConfig()
    assert cfg.bind_host == "127.0.0.1"
    assert cfg.port == 18080
    assert cfg.allow_non_loopback is False
    assert cfg.eval_root == Path("/Volumes/SSD480/aar-eval")
    assert cfg.hf_home == Path("/Volumes/SSD480/aar-eval/hf-cache")
    assert cfg.kapitsa_home == Path("/Volumes/SSD480/aar-eval/kapitsa-home")
    assert cfg.memory_budget_gib == 6.0


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", "192.168.1.10", "example.com"])
def test_config_rejects_non_loopback_bind_host_by_default(bad_host: str) -> None:
    with pytest.raises(ValidationError, match="Non-loopback bind_host"):
        AARConfig(bind_host=bad_host)


@pytest.mark.parametrize("good_host", ["127.0.0.1", "127.0.0.42", "localhost", "::1"])
def test_config_accepts_loopback_bind_hosts(good_host: str) -> None:
    assert is_loopback_host(good_host)
    cfg = AARConfig(bind_host=good_host)
    assert cfg.bind_host == good_host


def test_config_rejects_non_loopback_adapter_url_by_default() -> None:
    with pytest.raises(ValidationError, match="Non-loopback endpoint host"):
        AARConfig(adapter_base_url="http://192.168.1.50:18080/v1")


def test_config_allows_non_loopback_only_with_explicit_opt_in() -> None:
    cfg = AARConfig(
        bind_host="0.0.0.0",
        adapter_base_url="http://192.168.1.50:18080/v1",
        allow_non_loopback=True,
    )
    assert cfg.allow_non_loopback is True
    assert cfg.adapter_base_url == "http://192.168.1.50:18080/v1"


def test_validate_endpoint_url_rejects_non_http_scheme() -> None:
    with pytest.raises(ValueError, match="http or https"):
        validate_endpoint_url("file:///etc/passwd")


def test_config_loads_dotenv_with_env_precedence(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "# comment line",
                "AAR_PORT=18081",
                "AAR_MEMORY_BUDGET_GIB=5.5",
                "AAR_DEFAULT_MODEL='local-qwen-4b'",
                "AAR_MAX_LOOP_STEPS=3",
            ]
        ),
        encoding="utf-8",
    )

    cfg = AARConfig.load(
        env_file=dotenv,
        environ={"AAR_PORT": "18082", "AAR_MAX_RETRIES": "1"},
    )
    assert cfg.port == 18082  # environ overrides .env
    assert cfg.memory_budget_gib == 5.5
    assert cfg.default_model == "local-qwen-4b"
    assert cfg.max_loop_steps == 3
    assert cfg.max_retries == 1


def test_config_enforces_numeric_bounds() -> None:
    with pytest.raises(ValidationError):
        AARConfig(port=80)
    with pytest.raises(ValidationError):
        AARConfig(memory_budget_gib=0.0)
    with pytest.raises(ValidationError):
        AARConfig(max_retries=99)
    with pytest.raises(ValidationError):
        AARConfig(max_loop_steps=0)
