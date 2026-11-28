"""Runtime adapter layer for AOI Adaptive Runtime (AAR)."""

from aar.adapters.base import (
    AdapterError,
    CompletionRequest,
    CompletionResponse,
    Message,
    RuntimeAdapter,
    ToolCall,
)
from aar.adapters.mock import MockAdapter
from aar.adapters.openai_compat import OpenAICompatAdapter
from aar.adapters.tool_coercer import (
    CoercedField,
    CoercionResult,
    coerce_tool_arguments,
    coerce_tool_calls,
)

__all__ = [
    "AdapterError",
    "CoercedField",
    "CoercionResult",
    "CompletionRequest",
    "CompletionResponse",
    "Message",
    "MockAdapter",
    "OpenAICompatAdapter",
    "RuntimeAdapter",
    "ToolCall",
    "coerce_tool_arguments",
    "coerce_tool_calls",
]
