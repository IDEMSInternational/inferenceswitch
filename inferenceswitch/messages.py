"""Provider-neutral message / tool / response model.

This is the normalized vocabulary the ``chat`` surface speaks, so a workflow
writes one shape and the adapters translate it into each provider's native form
(OpenAI ``tool_calls`` arrays, Anthropic ``tool_use``/``tool_result`` blocks,
Gemini ``functionCall``/``functionResponse`` parts). It is modeled on Anthropic's
content-block layout because that is the superset — the other two shapes derive
from it cleanly.

Ergonomic constructors (:func:`user`, :func:`assistant`, :func:`tool_result`)
cover the common path; the dataclasses are there when you need to build content
by hand.
"""
from __future__ import annotations

import base64
import binascii
import mimetypes
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Union

#: The lifetimes an inline cache breakpoint can ask for (:attr:`Text.ttl`).
CACHE_TTLS = ("5m", "1h")

# ── content parts ─────────────────────────────────────────────────────────────


@dataclass
class Text:
    text: str
    #: Mark this block as an explicit prompt-cache breakpoint. Honored only by
    #: providers with EXPLICIT_PROMPT_CACHING (Anthropic ``cache_control``); the
    #: client raises :class:`UnsupportedCapabilityError` if the routed provider
    #: lacks it, so the marker never degrades to a silent no-op.
    cache: bool = False
    #: How long a ``cache`` breakpoint stays warm: ``"5m"`` (the provider's
    #: default, Anthropic's) or ``"1h"``. Needs ``cache``; None leaves it to the
    #: provider. Only a ``"1h"`` is put on the wire: the default is what the API
    #: gives a breakpoint that says nothing.
    ttl: str | None = None

    def __post_init__(self) -> None:
        if self.ttl is not None:
            if self.ttl not in CACHE_TTLS:
                raise ValueError(f"Text.ttl is one of {CACHE_TTLS}, not {self.ttl!r}.")
            if not self.cache:
                raise ValueError("Text.ttl is how long a cache breakpoint stays warm: set cache=True.")


@dataclass
class ToolUse:
    """An assistant's request to call a tool (appears in an assistant message)."""

    id: str
    name: str
    input: dict


@dataclass
class ToolResult:
    """The result of a tool call (appears in a user message).

    ``name`` is carried alongside ``tool_call_id`` because providers disagree on
    the join key — OpenAI/Anthropic match results to calls by id, Gemini matches
    by function *name*. Keeping both lets one normalized result serve all three.
    """

    tool_call_id: str
    content: str
    is_error: bool = False
    name: str | None = None


#: The image types :class:`Image` accepts. PNG and JPEG are read by every
#: provider with VISION; xAI takes no others, and Gemini no GIF, so a WebP or
#: GIF sent there surfaces the provider's 400.
IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


@dataclass(frozen=True)
class Image:
    """An image for the model to read (appears in a user message).

    ``data`` is the raw bytes, or a base64 string of them; ``media_type`` is
    one of :data:`IMAGE_MEDIA_TYPES`. Sending one needs the
    :class:`~inferenceswitch.Capability` VISION: the client raises
    :class:`~inferenceswitch.UnsupportedCapabilityError` for a model without
    it, before any request. Size limits are the provider's own (5 MB per image
    on Anthropic), so a too-large image surfaces the provider's 400.
    """

    data: bytes | str
    media_type: str

    def __post_init__(self) -> None:
        if self.media_type not in IMAGE_MEDIA_TYPES:
            raise ValueError(
                f"Unsupported image media type {self.media_type!r}; "
                f"use one of {', '.join(sorted(IMAGE_MEDIA_TYPES))}."
            )
        if isinstance(self.data, str):
            try:
                base64.b64decode(self.data, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"Image data is a string but not valid base64: {exc}") from exc
        elif not isinstance(self.data, (bytes, bytearray)):
            raise TypeError("Image data must be bytes or a base64 string.")

    @classmethod
    def from_file(cls, path: str | Path, media_type: str | None = None) -> Image:
        """The image at ``path``, its type guessed from the extension unless
        given."""
        path = Path(path)
        media_type = media_type or mimetypes.guess_type(path.name)[0]
        if media_type is None:
            raise ValueError(f"Cannot tell the image type of {path.name!r}; pass media_type=.")
        return cls(path.read_bytes(), media_type)

    def to_bytes(self) -> bytes:
        """The raw image bytes, as Gemini takes them."""
        if isinstance(self.data, str):
            return base64.b64decode(self.data)
        return bytes(self.data)

    def to_base64(self) -> str:
        """The image as a base64 string, as Anthropic takes it."""
        if isinstance(self.data, str):
            return self.data
        return base64.b64encode(self.data).decode("ascii")

    def data_url(self) -> str:
        """The image as a ``data:`` URL, as OpenAI-compatible servers take it."""
        return f"data:{self.media_type};base64,{self.to_base64()}"


ContentPart = Union[Text, Image, ToolUse, ToolResult]


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: Union[str, list[ContentPart]]

    def parts(self) -> list[ContentPart]:
        """Content as a part list (wrapping a bare string in a single Text)."""
        if isinstance(self.content, str):
            return [Text(self.content)]
        return self.content


# ── tools ─────────────────────────────────────────────────────────────────────


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    #: Place an explicit cache breakpoint on this tool (Anthropic caches the tool
    #: set up to and including it). Same capability gate as :attr:`Text.cache`.
    cache: bool = False


@dataclass
class ToolCall:
    """A tool call the model wants made (parsed out of a response)."""

    id: str
    name: str
    input: dict


class ToolChoice(str, Enum):
    """How eagerly the model may call tools. To force one specific tool, pass its
    name as a string to ``chat(force_tool=...)`` instead."""

    AUTO = "auto"          # model decides
    REQUIRED = "required"  # must call at least one tool
    NONE = "none"          # tools visible but must not be called


class Effort(str, Enum):
    """Normalized reasoning effort, mapped to each provider's own knob:
    Anthropic ``output_config.effort`` + adaptive thinking, OpenAI
    ``reasoning_effort``, Gemini thinking budget. ``NONE`` disables reasoning
    where the provider allows it."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAX = "max"


# ── response ──────────────────────────────────────────────────────────────────


class StopReason(str, Enum):
    """Normalized reason a turn ended, unified across providers' own vocabularies."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    STOP_SEQUENCE = "stop_sequence"
    OTHER = "other"


@dataclass
class Usage:
    """A call's token counts, and a local model server's own timings. The
    prompt is ``input_tokens`` (not cached) plus ``cache_read_tokens`` plus
    ``cache_write_tokens``: on every provider ``input_tokens`` leaves the cached
    tokens out, so each count is billed at one price
    (:meth:`Cost.usd <inferenceswitch.cards.Cost.usd>`)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    #: The counts a provider had reported when a stream was stopped, not the
    #: call's totals: a lower bound, and a count still ``None`` was not reported
    #: yet (an OpenAI-compatible server reports usage only in the last chunk, so
    #: a stopped call there has none). See :func:`partial_usage`.
    partial: bool = False
    #: Seconds the model server says it spent reading the prompt: llama.cpp's
    #: ``timings.prompt_ms`` (the prompt tokens not already in its cache), or
    #: LM Studio's ``stats.time_to_first_token``. ``None`` where the server
    #: reports no timing: never a guess, and never wall-clock time, which would
    #: count queueing, the network and loading the model.
    prompt_seconds: float | None = None
    #: Seconds the model server says it spent generating the reply: llama.cpp's
    #: ``timings.predicted_ms``, or LM Studio's ``stats.generation_time``.
    #: ``None`` where the server reports no timing, as for ``prompt_seconds``.
    generation_seconds: float | None = None

    def __add__(self, other: Usage) -> Usage:
        """Field-wise sum. A field stays ``None`` only if neither side reported
        it, so a total over several calls never claims a count no call gave."""
        if not isinstance(other, Usage):
            return NotImplemented

        def add(a, b):
            return None if a is None and b is None else (a or 0) + (b or 0)

        return Usage(
            input_tokens=add(self.input_tokens, other.input_tokens),
            output_tokens=add(self.output_tokens, other.output_tokens),
            cache_read_tokens=add(self.cache_read_tokens, other.cache_read_tokens),
            cache_write_tokens=add(self.cache_write_tokens, other.cache_write_tokens),
            reasoning_tokens=add(self.reasoning_tokens, other.reasoning_tokens),
            partial=self.partial or other.partial,
            prompt_seconds=add(self.prompt_seconds, other.prompt_seconds),
            generation_seconds=add(self.generation_seconds, other.generation_seconds),
        )


def partial_usage(error: BaseException) -> Usage | None:
    """What a streamed call had been billed when ``error`` ended it, or ``None``
    when ``error`` did not come out of a streaming call.

    A host that stops a call raises from its ``on_stream`` callback; the exception
    propagates, and with it the usage the provider had reported by then, marked
    ``partial`` (price it with :meth:`Cost.usd <inferenceswitch.cards.Cost.usd>`
    as any other: it is a lower bound). Anthropic reports the prompt's counts
    when the reply starts and the output as it grows, and Gemini the running
    totals with each chunk. An OpenAI-compatible server reports usage only in
    the last chunk, so for it the result is a ``Usage`` with every count ``None``:
    the call was billed, and by how much is not known. The same goes for any
    exception raised while streaming, a dropped connection included."""
    found = getattr(error, "partial_usage", None)
    return found if isinstance(found, Usage) else None


def _keep_partial_usage(error: BaseException, usage: Usage) -> None:
    """Hand ``usage`` (what a stream had reported) to whoever catches ``error``
    (see :func:`partial_usage`). Kept off an exception that cannot take an
    attribute."""
    usage.partial = True
    try:
        error.partial_usage = usage  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - an exception with no __dict__
        pass


@dataclass(frozen=True)
class CacheHandle:
    """A reusable prompt cache created once via :meth:`Client.create_cache`
    and passed to :meth:`~Client.chat` as ``cache=`` to avoid resending — and
    re-billing — a large static prefix. One handle type, two backings:

    * **Server-backed** (Gemini ``CachedContent``): ``name`` references a
      provider-side resource; the prefix is not resent over the wire.
    * **Replay-backed** (Anthropic): there is no server resource — the handle
      *holds* the prefix (:attr:`system`, :attr:`messages`, :attr:`tools`), which
      the adapter resends with a ``cache_control`` breakpoint each call, letting
      Anthropic's stateless prefix cache do the work.

    Either way the caller holds the handle, so reuse (and its cost) is explicit.
    A handle is not portable across providers. Requires the
    :class:`~inferenceswitch.Capability` REUSABLE_PROMPT_CACHE.
    """

    provider: str          # the provider that created it — a handle is not portable
    model: str             # the model the cache is pinned to
    #: Server-backed id (e.g. ``"cachedContents/abc123"``); ``None`` when replay-backed.
    name: str | None = None
    #: Replay-backed prefix (Anthropic). Empty for server-backed handles.
    system: str | None = None
    messages: tuple = ()   # tuple[Message, ...]
    tools: tuple = ()      # tuple[Tool, ...]
    ttl: int | None = None  # requested TTL in seconds
    #: The untouched provider SDK cache object, if any (server-backed only).
    raw: Any = None


@dataclass
class Response:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: StopReason = StopReason.END_TURN
    usage: Usage = field(default_factory=Usage)
    #: The untouched provider SDK response, for anything not normalized here.
    raw: Any = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class StreamDelta:
    """One piece of a reply as the provider streams it, passed to ``on_stream``.

    ``kind`` is ``"thinking"`` for reasoning the provider shows (Anthropic
    thinking, Gemini thought summaries, ``reasoning_content`` / ``reasoning``
    on OpenAI-compatible servers) or ``"text"`` for the answer's text, which on
    a structured call is the JSON as it is written. ``text`` is only the new
    piece: join a call's deltas of one kind to get everything so far. Tool-call
    arguments are not streamed."""

    kind: str  # "thinking" | "text"
    text: str


#: The ``on_stream`` callback: called with each :class:`StreamDelta` mid-call.
StreamCallback = Callable[[StreamDelta], None]


@dataclass
class StructuredResult:
    """What :meth:`Client.generate_structured` returns: the schema-constrained
    value plus the call's metadata, which ``generate_structured_json`` drops."""

    #: The parsed, validated JSON — what ``generate_structured_json`` returns.
    value: Any
    #: Token counts from the provider response; fields it doesn't report are ``None``.
    usage: Usage = field(default_factory=Usage)
    stop_reason: StopReason | None = None
    #: The untouched provider SDK response, for anything not normalized here.
    raw: Any = None


@dataclass
class ToolRun:
    """What :meth:`Client.run_tools` returns with ``return_run=True``: the final
    response plus what a host needs to continue the conversation and cost it."""

    #: The last model response: the one without tool calls, or, when a stop
    #: condition ended the loop, the one carrying the call that ended it.
    response: Response
    #: The input ``messages`` followed by every turn the loop added: each
    #: assistant turn and the user turn of tool results answering it, and the
    #: final assistant text when the model finished with some. Append a user
    #: turn and pass it back as ``messages`` to continue the conversation. A
    #: cache's prefix is not included; it stays with the handle.
    messages: list[Message]
    #: Token counts summed over every model call in the loop.
    usage: Usage
    #: How many model calls the loop made.
    turns: int
    #: The tool call that met ``terminal_tools`` or ``stop_when``, or ``None``
    #: when the model stopped calling tools itself.
    stopped_by: ToolCall | None = None


# ── ergonomic constructors ────────────────────────────────────────────────────


def user(text: str, *, images: Sequence[Image] = ()) -> Message:
    """A user message: ``text`` alone, or ``images`` followed by ``text``
    (images first, as Anthropic recommends)."""
    if not images:
        return Message(role="user", content=text)
    return Message(role="user", content=[*images, Text(text)])


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def system(text: str) -> Message:
    return Message(role="system", content=text)


def tool_result(call: ToolCall, content: str, *, is_error: bool = False) -> Message:
    """A user message carrying one tool result, keyed back to ``call`` (so the
    provider-specific id/name join is handled for you)."""
    return Message(
        role="user",
        content=[
            ToolResult(
                tool_call_id=call.id,
                content=content,
                is_error=is_error,
                name=call.name,
            )
        ],
    )
