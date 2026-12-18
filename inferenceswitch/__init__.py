"""inferenceswitch — lightweight, import-only multi-provider LLM dispatch.

    from inferenceswitch import Client

    client = Client()
    data = client.generate_structured_json(
        model="claude-opus-4-8",          # or "gemini-3.8-flash", "groq/llama-3.3-70b", ...
        schema=MyModel.model_json_schema(),
        prompt="...",
        system="...",
    )

No proxy, no server, no dynamic provider loading — just a static registry and a
thick client that handles per-provider structured-output mechanics for you.
"""
from __future__ import annotations

from .adapters.anthropic import (
    CLAUDE_MAX_OUTPUT_TOKENS,
    UNKNOWN_MODEL_MAX_OUTPUT_TOKENS,
    claude_max_output_tokens,
)
from .adapters.gemini import (
    GEMINI_MAX_OUTPUT_TOKENS,
    UNKNOWN_GEMINI_MODEL_MAX_OUTPUT_TOKENS,
    gemini_max_output_tokens,
)
from .capabilities import Capabilities, Capability, SchemaDialect, StructuredMode
from .cards import (
    Benchmark,
    Cost,
    ModelCard,
    ModelCards,
    OpenWeight,
    Reliability,
    Route,
    Rung,
    default_cards,
)
from .client import Client, ModelChoice, Resolution, env_key_provider
from .messages import (
    CacheHandle,
    Effort,
    IMAGE_MEDIA_TYPES,
    Image,
    Response,
    Message,
    StopReason,
    StreamCallback,
    StreamDelta,
    StructuredResult,
    Text,
    Tool,
    ToolCall,
    ToolChoice,
    ToolResult,
    ToolRun,
    ToolUse,
    Usage,
    partial_usage,
    assistant,
    system,
    tool_result,
    user,
)
from .errors import (
    GatewayKeyError,
    InferenceSwitchError,
    MissingAPIKeyError,
    MissingDependencyError,
    ModelCardError,
    UsageLimitError,
    NoModelAvailableError,
    ProviderResolutionError,
    StructuredOutputError,
    ToolChoiceError,
    UnsupportedCapabilityError,
    UnsupportedSchemaError,
)
from .gateway import Gateway
from .registry import CLAUDE_CODE, SDK, ProviderSpec, Registry, default_registry, with_claude_code
from .selection import (
    Candidate,
    Preference,
    ProviderAvailability,
    Selection,
    SelectionRequest,
    probe_local_server,
    static_availability,
)

__version__ = "0.18.0"

__all__ = [
    "Client",
    "ModelChoice",
    "Resolution",
    "env_key_provider",
    "Gateway",
    "Registry",
    "ProviderSpec",
    "SDK",
    "default_registry",
    "with_claude_code",
    "CLAUDE_CODE",
    "Capabilities",
    "Capability",
    "StructuredMode",
    "SchemaDialect",
    # model cards and rung-based selection
    "Rung",
    "Reliability",
    "Preference",
    "Benchmark",
    "ModelCard",
    "ModelCards",
    "Route",
    "Cost",
    "OpenWeight",
    "default_cards",
    "Selection",
    "SelectionRequest",
    "Candidate",
    "ProviderAvailability",
    "static_availability",
    "probe_local_server",
    "InferenceSwitchError",
    "ProviderResolutionError",
    "MissingAPIKeyError",
    "GatewayKeyError",
    "MissingDependencyError",
    "ModelCardError",
    "UsageLimitError",
    "NoModelAvailableError",
    "StructuredOutputError",
    "ToolChoiceError",
    "UnsupportedCapabilityError",
    "UnsupportedSchemaError",
    # chat / tool-calling surface
    "Message",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolUse",
    "ToolResult",
    "ToolRun",
    "Text",
    "Image",
    "IMAGE_MEDIA_TYPES",
    "CacheHandle",
    "Effort",
    "Response",
    "StopReason",
    "StreamCallback",
    "StreamDelta",
    "StructuredResult",
    "Usage",
    "partial_usage",
    # Per-provider output caps (default = the model's own maximum). Editing a
    # table imposes a house ceiling process-wide; a per-call max_tokens still wins.
    "CLAUDE_MAX_OUTPUT_TOKENS",
    "UNKNOWN_MODEL_MAX_OUTPUT_TOKENS",
    "claude_max_output_tokens",
    "GEMINI_MAX_OUTPUT_TOKENS",
    "UNKNOWN_GEMINI_MODEL_MAX_OUTPUT_TOKENS",
    "gemini_max_output_tokens",
    "user",
    "assistant",
    "system",
    "tool_result",
    "__version__",
]
