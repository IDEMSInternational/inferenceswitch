"""Adapter registry: maps a provider ``kind`` to its adapter class."""
from __future__ import annotations

from ..registry import KIND_ANTHROPIC, KIND_CLAUDE_CODE, KIND_GEMINI, KIND_OPENAI, ProviderSpec
from .anthropic import AnthropicAdapter
from .base import Adapter
from .claude_code import ClaudeCodeAdapter
from .gemini import GeminiAdapter
from .openai_compat import OpenAICompatibleAdapter

_ADAPTERS_BY_KIND: dict[str, type[Adapter]] = {
    KIND_OPENAI: OpenAICompatibleAdapter,
    KIND_ANTHROPIC: AnthropicAdapter,
    KIND_GEMINI: GeminiAdapter,
    KIND_CLAUDE_CODE: ClaudeCodeAdapter,
}


def build_adapter(
    spec: ProviderSpec,
    api_key: str,
    *,
    raw_client=None,
    stream_silence: float | None = None,
    base_url: str | None = None,
) -> Adapter:
    try:
        cls = _ADAPTERS_BY_KIND[spec.kind]
    except KeyError:
        raise ValueError(
            f"No adapter registered for provider kind {spec.kind!r} "
            f"(provider {spec.name!r})."
        ) from None
    return cls(
        spec, api_key, raw_client=raw_client, stream_silence=stream_silence, base_url=base_url
    )


__all__ = [
    "Adapter",
    "AnthropicAdapter",
    "ClaudeCodeAdapter",
    "GeminiAdapter",
    "OpenAICompatibleAdapter",
    "build_adapter",
]
