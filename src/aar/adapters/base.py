"""Base types and abstract interface for local inference runtime adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class AdapterError(RuntimeError):
    """Raised when a runtime adapter fails to produce a completion."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class Message(BaseModel):
    """Single chat message passed to a runtime adapter."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize to OpenAI chat message dict preserving tool-calling fields."""
        payload: dict[str, Any] = {"role": self.role}
        if self.role == "assistant" and self.tool_calls:
            payload["content"] = self.content if self.content else None
            payload["tool_calls"] = self.tool_calls
        else:
            payload["content"] = self.content
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload


class ToolCall(BaseModel):
    """Structured tool invocation emitted by a model."""

    id: str = "call_1"
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class CompletionRequest(BaseModel):
    """Normalized inference request across local runtimes."""

    messages: list[Message]
    model: str = "mock-local-small"
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    timeout_sec: float = Field(default=30.0, gt=0.0, le=600.0)
    target_context_tokens: int = Field(default=4096, ge=64, le=131072)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompletionResponse(BaseModel):
    """Normalized inference response with latency and throughput metrics."""

    text: str
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    ttft_ms: float = Field(ge=0.0)
    prefill_tok_s: float = Field(ge=0.0)
    decode_tok_s: float = Field(ge=0.0)
    wall_time_ms: float = Field(ge=0.0)
    finish_reason: str = "stop"
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeAdapter(ABC):
    """Abstract runtime adapter interface (Kapitsa, MLX-LM, llama.cpp, Mock)."""

    name: str = "base"

    @abstractmethod
    def generate(self, request: CompletionRequest) -> CompletionResponse:
        """Run inference for ``request`` and return normalized response + telemetry."""

    @abstractmethod
    def healthcheck(self) -> bool:
        """Return True if the runtime backend is reachable and healthy."""

    def close(self) -> None:
        """Release any held connections or resources."""
        return None
