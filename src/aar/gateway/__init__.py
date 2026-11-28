"""Local OpenAI-compatible HTTP gateway for AOI Adaptive Runtime (AAR)."""

from aar.gateway.server import (
    MAX_REQUEST_BODY_BYTES,
    AARGateway,
    AARGatewayServer,
    validate_gateway_bind,
)

__all__ = [
    "AARGateway",
    "AARGatewayServer",
    "MAX_REQUEST_BODY_BYTES",
    "validate_gateway_bind",
]
