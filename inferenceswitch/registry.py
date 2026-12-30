"""The static, in-code provider registry.

This is deliberately not a plugin system. Providers are declared here as data —
no dynamic module loading, no caller-injected ``base_url`` from untrusted input.
That static surface is most of what keeps this library's security profile small.

A :class:`ProviderSpec` says: which adapter kind drives it, where its key comes
from, which ``base_url`` to hit (every adapter passes it to its SDK, so an SDK's
own base-URL environment variable never chooses where a key goes), what it can do
(:class:`Capabilities`), and how bare model names route to it. Its :attr:`~ProviderSpec.sdk`
says which provider SDK that adapter kind imports, and which extra installs it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .capabilities import Capabilities, Capability, SchemaDialect, StructuredMode

#: Adapter kinds. Maps to a concrete adapter class in :mod:`inferenceswitch.adapters`.
KIND_OPENAI = "openai"        # OpenAI + every OpenAI-compatible server
KIND_ANTHROPIC = "anthropic"  # native
KIND_GEMINI = "gemini"        # native
KIND_CLAUDE_CODE = "claude_code"  # the installed Claude Code CLI, on a subscription

#: Each adapter kind's official address, for a spec that names none: the address
#: the kind's SDK would use by default, passed to it explicitly.
OFFICIAL_BASE_URL_BY_KIND: dict[str, str] = {
    KIND_OPENAI: "https://api.openai.com/v1",
    KIND_ANTHROPIC: "https://api.anthropic.com",
    KIND_GEMINI: "https://generativelanguage.googleapis.com",
    KIND_CLAUDE_CODE: "",  # no address: the program on this machine makes the call
}

#: Placeholder key for local servers that require *some* key string but don't
#: authenticate (Ollama, LM Studio). Never a real secret.
LOCAL_PLACEHOLDER_KEY = "inferenceswitch-local"


@dataclass(frozen=True)
class SDK:
    """The provider SDK an adapter kind imports, lazily, when first used.

    Installing ``inferenceswitch[<extra>]`` installs it. A build that freezes an
    application (PyInstaller and the like) cannot follow those lazy imports, so it
    collects ``modules`` itself: the packages the adapter imports, with their
    submodules.
    """

    #: The ``inferenceswitch`` extra that installs the SDK.
    extra: str
    #: The importable packages the adapter needs.
    modules: tuple[str, ...]


#: Which SDK each adapter kind imports. The adapters' ``require_sdk`` calls match it.
SDK_BY_KIND: dict[str, SDK] = {
    KIND_OPENAI: SDK(extra="openai", modules=("openai",)),
    KIND_ANTHROPIC: SDK(extra="anthropic", modules=("anthropic",)),
    KIND_GEMINI: SDK(extra="gemini", modules=("google.genai",)),
}

#: A kind that imports no SDK.
NO_SDK = SDK(extra="", modules=())


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str
    capabilities: Capabilities
    #: Env var holding this provider's API key. ``None`` for keyless local servers.
    api_key_env: str | None = None
    #: The provider's address. ``None`` means the kind's official address
    #: (:data:`OFFICIAL_BASE_URL_BY_KIND`). Every adapter passes it to its SDK
    #: explicitly; a :class:`~inferenceswitch.Gateway` replaces it with the
    #: gateway's (:attr:`address` is the provider's own either way).
    base_url: str | None = None
    #: Model-name prefixes that route to this provider when no explicit provider
    #: is given (e.g. ``"claude"`` -> anthropic). Empty means the provider must be
    #: selected explicitly — used where model names are ambiguous across hosts
    #: (Groq/Ollama/LM Studio all serve ``llama-*``).
    model_prefixes: tuple[str, ...] = ()
    #: Optional curated model IDs, both for bare-name routing and as a catalog.
    known_models: tuple[str, ...] = ()
    #: True for local servers with no authentication.
    is_local: bool = False
    #: The provider as a person reads it ("Anthropic (Claude)"); empty means ``name``.
    label: str = ""
    #: What this provider's keys look like ("sk-ant-…"), for a hint beside the field;
    #: empty when they have no recognisable shape. Never a real key.
    key_hint: str = ""

    @property
    def title(self) -> str:
        """The provider's name as a person reads it."""
        return self.label or self.name

    @property
    def takes_key(self) -> bool:
        """Whether a call to this provider needs an API key (a local server does not)."""
        return self.api_key_env is not None

    @property
    def address(self) -> str:
        """Where this provider's calls go when no gateway routes them: its
        ``base_url``, else its kind's official address."""
        return self.base_url or OFFICIAL_BASE_URL_BY_KIND[self.kind]

    @property
    def sdk(self) -> SDK:
        """The SDK this provider's adapter imports, and the extra that installs it.
        ``claude-code`` imports none (``extra`` empty): it runs a program."""
        return SDK_BY_KIND.get(self.kind, NO_SDK)


class Registry:
    """An ordered, name-keyed collection of :class:`ProviderSpec`."""

    def __init__(self, specs: list[ProviderSpec] | None = None) -> None:
        self._by_name: dict[str, ProviderSpec] = {}
        for spec in specs or []:
            self.add(spec)

    def add(self, spec: ProviderSpec) -> None:
        if spec.name in self._by_name:
            raise ValueError(f"Duplicate provider name in registry: {spec.name!r}")
        self._by_name[spec.name] = spec

    def get(self, name: str) -> ProviderSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(
                f"Unknown provider {name!r}. Registered: {', '.join(self._by_name)}"
            ) from None

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __getitem__(self, name: str) -> ProviderSpec:
        return self.get(name)

    def __iter__(self):
        return iter(self._by_name.values())

    def key_providers(self) -> list[ProviderSpec]:
        """The providers that take an API key, in registry order (the most common first)."""
        return [spec for spec in self if spec.takes_key]

    @property
    def names(self) -> list[str]:
        return list(self._by_name)


# ── capability presets ───────────────────────────────────────────────────────
#
# Feature sets describe what each PROVIDER can do (from real advanced usage), not
# only what inferenceswitch currently wraps — so workflows can discover a capability
# and, where the library has no first-class method yet, drop to raw_client().
# Populated conservatively (fail-closed): a token is present only where support
# is reliable across the provider, so `require()` never green-lights a 400.

_C = Capability

# Shared spine for every OpenAI-compatible *hosted* provider.
_OPENAI_COMPAT_BASE = frozenset(
    {
        _C.MULTI_TURN,
        _C.SYSTEM_PROMPT,
        _C.SAMPLING_PARAMS,
        _C.STREAMING,
        _C.STRICT_SCHEMA_OUTPUT,
        _C.TOOL_CALLING,
        _C.PARALLEL_TOOL_USE,
    }
)

_OPENAI_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    schema_dialect=SchemaDialect.OPENAI,
    # SAMPLING_PARAMS is per model here, as on Anthropic: the reasoning models
    # (o-series, GPT-5 and later) reject a non-default temperature with a 400.
    # Off by default so a new model gets no temperature rather than a 400; the
    # non-reasoning lines known to accept it are listed below.
    features=(_OPENAI_COMPAT_BASE - {_C.SAMPLING_PARAMS})
    | {_C.VISION, _C.REASONING_EFFORT, _C.BATCH, _C.IMPLICIT_PROMPT_CACHING},
    model_sampling_params={
        "gpt-4": True,     # gpt-4, gpt-4o, gpt-4.1 and their minis
        "gpt-3.5": True,
    },
    # reasoning_param names the request field the OpenAI-compat adapter sets for
    # effort; only OpenAI itself exposes one on chat.completions.
    # max_tokens_param: the reasoning models reject max_tokens and take
    # max_completion_tokens, which every OpenAI chat model accepts.
    # reasoning_none: what Effort.NONE sends, per model (substring, longest
    # wins). "low" is the default because every OpenAI reasoning model takes
    # it; "none" arrived with GPT-5.1 and is missing on GPT-6 Astra and 6.1 Sol;
    # the original GPT-5 models take "minimal" instead.
    # openai_strict: every OpenAI chat model takes strict json_schema; the
    # schema is translated to the strict subset (to_openai_strict_schema), and
    # one strict mode cannot express is sent non-strict instead.
    config={
        "openai_strict": True,
        "reasoning_param": "reasoning_effort",
        "max_tokens_param": "max_completion_tokens",
        "reasoning_none": {
            "*": "low",
            "gpt-5": "minimal",
            "gpt-5.": "none",
            "gpt-6": "none",
            "gpt-6-astra": "low",
            "gpt-6.1": "low",
        },
        # reasoning_max: what Effort.MAX sends. "high" is the default because
        # every OpenAI reasoning model takes it; GPT-5.4 tops out at "xhigh";
        # GPT-5.6 and GPT-6 (including 6.1) go to "max".
        "reasoning_max": {
            "*": "high",
            "gpt-5.4": "xhigh",
            "gpt-5.6": "max",
            "gpt-6": "max",
        },
    },
)
_MISTRAL_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    schema_dialect=SchemaDialect.OPENAI,
    features=_OPENAI_COMPAT_BASE | {_C.VISION, _C.BATCH},
    config={"openai_strict": False},
)
_DEEPSEEK_CAPS = Capabilities(
    # DeepSeek's JSON output is response_format={"type": "json_object"} only;
    # it documents no json_schema, so the schema goes in the prompt and the
    # result is validated client-side. No STRICT_SCHEMA_OUTPUT, accordingly.
    structured_output=StructuredMode.JSON_OBJECT_BEST_EFFORT,
    schema_dialect=SchemaDialect.OPENAI,
    # NOTE: no REASONING_EFFORT (which means "effort control" through the
    # adapter): DeepSeek's thinking toggle and effort are not sent by it.
    # It DOES do automatic context caching (reported back as cached tokens).
    # deepseek-reasoner streams its thinking as delta.reasoning_content.
    features=(_OPENAI_COMPAT_BASE - {_C.STRICT_SCHEMA_OUTPUT})
    | {_C.IMPLICIT_PROMPT_CACHING, _C.STREAMED_THINKING},
    config={"openai_strict": False},
)
_XAI_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    schema_dialect=SchemaDialect.OPENAI,
    # SAMPLING_PARAMS left out, fail-closed as on OpenAI: Grok's reasoning
    # models do not take every sampling parameter, so none is sent. xAI caches
    # prompt prefixes automatically and streams reasoning as
    # delta.reasoning_content. Grok 4.6 reads PNG and JPEG images.
    features=(_OPENAI_COMPAT_BASE - {_C.SAMPLING_PARAMS})
    | {
        _C.VISION,
        _C.REASONING_EFFORT,
        _C.STREAMED_THINKING,
        _C.IMPLICIT_PROMPT_CACHING,
    },
    # reasoning_effort takes low, medium, high and xhigh on Grok 4.6, so
    # Effort.NONE sends "low" and Effort.MAX "xhigh". A non-reasoning model
    # (grok-4.20-0309-non-reasoning) takes none: call it without effort.
    config={
        "openai_strict": False,
        "reasoning_param": "reasoning_effort",
        "reasoning_none": {"*": "low"},
        "reasoning_max": {"*": "xhigh"},
    },
)
_GROQ_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    schema_dialect=SchemaDialect.OPENAI,
    features=_OPENAI_COMPAT_BASE,  # fast inference; no batch / explicit caching
    config={"openai_strict": False},
)
# OpenRouter: one key, many hosted models, OpenAI wire format. Whether a model
# honours json_schema, tools or images depends on the model and on which host
# OpenRouter routes the call to, so structured output stays best effort (the
# card for each model says what it takes) and the feature set is the common one.
_OPENROUTER_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    schema_dialect=SchemaDialect.OPENAI,
    features=_OPENAI_COMPAT_BASE,
    config={"openai_strict": False},
)
# The selected backend can change between calls. Keep model-dependent
# features (tools, sampling parameters, schema enforcement) out of discovery.
_ROUTED_CHAT_CAPS = Capabilities(
    structured_output=StructuredMode.JSON_OBJECT_BEST_EFFORT,
    schema_dialect=SchemaDialect.OPENAI,
    features=frozenset({_C.MULTI_TURN, _C.SYSTEM_PROMPT, _C.STREAMING}),
)
# Local servers accept the OpenAI wire format but json_schema enforcement and
# tool/vision support are model-dependent, so default to best-effort JSON and a
# minimal feature set. Override per entry if your local model does more.
_LOCAL_CAPS = Capabilities(
    structured_output=StructuredMode.JSON_OBJECT_BEST_EFFORT,
    schema_dialect=SchemaDialect.OPENAI,
    features=frozenset(
        {
            _C.MULTI_TURN,
            _C.SYSTEM_PROMPT,
            _C.SAMPLING_PARAMS,
            _C.STREAMING,
            _C.TOOL_CALLING,
        }
    ),
)
# LM Studio takes the OpenAI field ``reasoning_effort`` (it checks the value and
# answers 400 to one outside none/minimal/low/medium/high/xhigh), so the adapter
# may send it. That is only the wire parameter: the capability itself stays off
# the provider and is declared per model card, for the models seen to honour it
# (#26). A model with no card still fails closed on ``effort=``. ``reasoning_none``
# is what Effort.NONE sends: "none" switches Gemma's thinking off; the "minimal"
# the adapter would otherwise send does not, and other models are unprobed, so
# they get "low", which every reasoning model takes.
_LMSTUDIO_CAPS = replace(
    _LOCAL_CAPS,
    config={
        "reasoning_param": "reasoning_effort",
        "reasoning_none": {"*": "low", "gemma": "none"},
    },
)
# llama.cpp's ``llama-server`` builds a grammar from a ``json_schema``, so the reply
# is held to the schema's shape (#58). Not OpenAI's strict mode: the schema goes as
# written, and what the grammar cannot express (some string patterns) goes
# unenforced. A grammar carries no descriptions and the server does not show the
# schema to the model, so it stays in the prompt too (``schema_in_prompt``).
_LLAMACPP_CAPS = replace(
    _LOCAL_CAPS,
    structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
    config={"schema_in_prompt": True},
)
_ANTHROPIC_CAPS = Capabilities(
    # Structured outputs (constrained decoding) on every current Claude model,
    # including models released after this table was written. Forced tool use is
    # not an option there: Opus 5.5, Sonnet 5.5, Fable 5.1 and Mythos 5.1 reject
    # forced tool_choice with a 400.
    structured_output=StructuredMode.OUTPUT_CONFIG_JSON_SCHEMA,
    schema_dialect=SchemaDialect.ANTHROPIC,
    # Models that predate structured outputs (and strict tools, which arrived
    # with them) fall back to a non-strict tool, validated client-side. Matched
    # by substring, so dated snapshots (claude-opus-4-20250514) resolve too.
    model_structured_output={
        "claude-3": StructuredMode.TOOL_USE,
        "claude-sonnet-4-0": StructuredMode.TOOL_USE,
        "claude-sonnet-4-2025": StructuredMode.TOOL_USE,
        "claude-opus-4-0": StructuredMode.TOOL_USE,
        "claude-opus-4-2025": StructuredMode.TOOL_USE,
        "claude-opus-4-1": StructuredMode.TOOL_USE,
    },
    # Forced tool_choice ("tool" / "any") returns a 400 on Opus 5.5, Sonnet 5.5,
    # Fable 5.1 and Mythos 5.1. Off by default, so a model released after this
    # table was written gets the auto-plus-instruction path rather than a 400;
    # the models known to accept it keep it. Matched by substring, longest key
    # winning, so each 5.x row needs its point-release row beside it:
    # "claude-opus-5" alone would also match "claude-opus-5-5".
    forced_tool_choice=False,
    model_forced_tool_choice={
        "claude-3": True,
        "claude-haiku-4": True,
        "claude-sonnet-4": True,
        "claude-opus-4": True,
        "claude-sonnet-5": True,
        "claude-sonnet-5-5": False,
        "claude-opus-5": True,
        "claude-opus-5-5": False,
        "claude-fable-5": True,
        "claude-fable-5-1": False,
        "claude-mythos-5": True,
        "claude-mythos-5-1": False,
    },
    # NOTE: SAMPLING_PARAMS deliberately absent — support is per-MODEL (Opus
    # 4.7/4.8 & Fable reject temperature with a 400; Sonnet 4.6 / Haiku 4.5
    # accept it). Fail-closed at the provider level; a per-model policy can add
    # it back where valid.
    features=frozenset(
        {
            _C.MULTI_TURN,
            _C.SYSTEM_PROMPT,
            _C.STREAMING,
            _C.STRICT_SCHEMA_OUTPUT,
            _C.TOOL_CALLING,
            _C.PARALLEL_TOOL_USE,
            _C.VISION,
            _C.PDF_INPUT,
            _C.REASONING_EFFORT,
            _C.STREAMED_THINKING,  # thinking_delta events, when thinking is on
            _C.EXPLICIT_PROMPT_CACHING,  # low-level: inline cache_control breakpoints
            # Unified create-once/reference-many surface, backed here by replaying
            # the prefix with a cache_control breakpoint (no server resource).
            _C.REUSABLE_PROMPT_CACHE,
            _C.TOKEN_COUNTING,
            _C.BATCH,
        }
    ),
)
_GEMINI_CAPS = Capabilities(
    structured_output=StructuredMode.RESPONSE_SCHEMA,
    schema_dialect=SchemaDialect.GEMINI,
    features=frozenset(
        {
            _C.MULTI_TURN,
            _C.SYSTEM_PROMPT,
            _C.SAMPLING_PARAMS,
            _C.STREAMING,
            _C.STRICT_SCHEMA_OUTPUT,
            _C.TOOL_CALLING,
            _C.PARALLEL_TOOL_USE,
            _C.VISION,
            _C.PDF_INPUT,
            _C.AUDIO_INPUT,
            _C.REASONING_EFFORT,
            _C.STREAMED_THINKING,  # thought summaries (include_thoughts)
            # Gemini's caller-controlled caching is out-of-band CachedContent (a
            # separate create-call + handle + TTL), NOT inline breakpoints, so it
            # does NOT carry EXPLICIT_PROMPT_CACHING (which means inline). Its
            # 2.5 models DO cache prefixes automatically -> IMPLICIT, and its
            # out-of-band CachedContent handle is wrapped as REUSABLE_PROMPT_CACHE
            # (create_cache -> CacheHandle -> chat(cache=...)).
            _C.IMPLICIT_PROMPT_CACHING,
            _C.REUSABLE_PROMPT_CACHE,
            _C.TOKEN_COUNTING,
            _C.BATCH,
        }
    ),
)


def default_registry() -> Registry:
    """The built-in provider set.

    Native adapters: Anthropic, Gemini. OpenAI-compatible base adapter: OpenAI,
    Mistral, DeepSeek, xAI, Groq, plus local Ollama and LM Studio servers.
    """
    return Registry(
        [
            # ── native ──────────────────────────────────────────────────────
            ProviderSpec(
                name="anthropic",
                kind=KIND_ANTHROPIC,
                capabilities=_ANTHROPIC_CAPS,
                api_key_env="ANTHROPIC_API_KEY",
                base_url="https://api.anthropic.com",
                label="Anthropic (Claude)",
                key_hint="sk-ant-…",
                model_prefixes=("claude",),
                known_models=(
                    "claude-haiku-4-5",
                    "claude-sonnet-4-6",
                    "claude-opus-4-8",
                    "claude-haiku-5-5",
                    "claude-sonnet-5",
                    "claude-sonnet-5-5",
                    "claude-opus-5",
                    "claude-opus-5-5",
                    "claude-fable-5",
                    "claude-fable-5-1",
                ),
            ),
            ProviderSpec(
                name="gemini",
                kind=KIND_GEMINI,
                capabilities=_GEMINI_CAPS,
                api_key_env="GEMINI_API_KEY",
                base_url="https://generativelanguage.googleapis.com",
                label="Google (Gemini)",
                key_hint="AIza…",
                model_prefixes=("gemini",),
                # Google's own ids. gemini-3.5-flash is now served by 3.6 Flash,
                # and Gemini 3 Flash only exists as gemini-3-flash-preview. The
                # 2.5 line is closed to new users, so it is not listed.
                known_models=(
                    "gemini-3-flash-preview",
                    "gemini-3.6-flash",
                    "gemini-3.8-flash",
                ),
            ),
            # ── OpenAI-compatible (hosted) ──────────────────────────────────
            ProviderSpec(
                name="openai",
                kind=KIND_OPENAI,
                capabilities=_OPENAI_CAPS,
                api_key_env="OPENAI_API_KEY",
                label="OpenAI",
                key_hint="sk-…",
                base_url="https://api.openai.com/v1",
                model_prefixes=("gpt-", "o1", "o3", "o4"),
                known_models=(
                    "gpt-6-astra",
                    "gpt-6.1-sol",
                    "gpt-6-sol",
                    "gpt-6-luna",
                    "gpt-5.6-sol",
                    "gpt-5.6-terra",
                    "gpt-5.6-luna",
                    "gpt-5.4",
                    "gpt-5.4-mini",
                    "gpt-5.4-nano",
                    "gpt-4.1",
                    "gpt-4.1-mini",
                    "gpt-4o-mini",
                ),
            ),
            ProviderSpec(
                name="mistral",
                kind=KIND_OPENAI,
                capabilities=_MISTRAL_CAPS,
                api_key_env="MISTRAL_API_KEY",
                label="Mistral",
                base_url="https://api.mistral.ai/v1",
                model_prefixes=("mistral", "codestral", "ministral", "magistral"),
                known_models=(
                    "mistral-large-4",
                    "mistral-large-2512",
                    "mistral-medium-3-5",
                    "mistral-small-2603",
                    "ministral-14b-2512",
                    "ministral-8b-2512",
                    "ministral-3b-2512",
                ),
            ),
            ProviderSpec(
                name="deepseek",
                kind=KIND_OPENAI,
                capabilities=_DEEPSEEK_CAPS,
                api_key_env="DEEPSEEK_API_KEY",
                label="DeepSeek",
                key_hint="sk-…",
                base_url="https://api.deepseek.com/v1",
                model_prefixes=("deepseek",),
                known_models=("deepseek-flash", "deepseek-v4-pro"),
            ),
            ProviderSpec(
                name="xai",
                kind=KIND_OPENAI,
                capabilities=_XAI_CAPS,
                api_key_env="XAI_API_KEY",
                base_url="https://api.x.ai/v1",
                model_prefixes=("grok",),
                known_models=("grok-4.6", "grok-4.20-0309-non-reasoning"),
            ),
            ProviderSpec(
                name="groq",
                kind=KIND_OPENAI,
                capabilities=_GROQ_CAPS,
                api_key_env="GROQ_API_KEY",
                label="Groq",
                key_hint="gsk_…",
                base_url="https://api.groq.com/openai/v1",
                # No prefixes: Groq serves llama/qwen/etc. that also run locally.
                # Select it explicitly (provider="groq" or "groq/<model>").
            ),
            ProviderSpec(
                name="openrouter",
                kind=KIND_OPENAI,
                capabilities=_OPENROUTER_CAPS,
                api_key_env="OPENROUTER_API_KEY",
                label="OpenRouter",
                key_hint="sk-or-…",
                base_url="https://openrouter.ai/api/v1",
                # No prefixes: OpenRouter ids are vendor/model, and a bare model
                # name is ambiguous with the vendor's own API. Select it
                # explicitly (provider="openrouter" or "openrouter/<vendor>/<model>").
            ),
            # Explicit selection only. A bare model ID may already route to its maker.
            ProviderSpec(
                name="cheaperinference",
                kind=KIND_OPENAI,
                capabilities=_ROUTED_CHAT_CAPS,
                api_key_env="CHEAPER_INFERENCE_API_KEY",
                label="Cheaper Inference",
                base_url="https://api.cheaperinference.com/v1",
            ),
            ProviderSpec(
                name="freeai",
                kind=KIND_OPENAI,
                capabilities=_ROUTED_CHAT_CAPS,
                api_key_env="FREEAI_API_KEY",
                label="FreeAI",
                base_url="https://www.freeai.com/api/v1",
            ),
            # ── OpenAI-compatible (local, keyless) ──────────────────────────
            ProviderSpec(
                name="ollama",
                kind=KIND_OPENAI,
                capabilities=_LOCAL_CAPS,
                api_key_env=None,
                base_url="http://localhost:11434/v1",
                is_local=True,
            ),
            ProviderSpec(
                name="lmstudio",
                kind=KIND_OPENAI,
                capabilities=_LMSTUDIO_CAPS,
                api_key_env=None,
                base_url="http://localhost:1234/v1",
                is_local=True,
            ),
            # llama.cpp's own ``llama-server``: the one local server whose
            # ``/v1/chat/completions`` reports its own prompt and generation time
            # (``timings``). Thinking is turned off on the server (``--reasoning off``,
            # or ``reasoning = off`` in a presets file), not per call. In router mode
            # its model names are the presets file's section names, so no card routes.
            ProviderSpec(
                name="llamacpp",
                kind=KIND_OPENAI,
                capabilities=_LLAMACPP_CAPS,
                api_key_env=None,
                base_url="http://localhost:8080/v1",
                is_local=True,
            ),
        ]
    )


# ── your own Claude subscription (#61) ──────────────────────────────────────────

_CLAUDE_CODE_CAPS = Capabilities(
    structured_output=StructuredMode.CLAUDE_CODE_JSON_SCHEMA,
    schema_dialect=SchemaDialect.STANDARD,
    # No TOOL_CALLING (Claude Code runs every tool itself, so chat(tools=) can't
    # hand a call back) and OWN_TOOL_LOOP instead: run_tools works. No
    # SAMPLING_PARAMS, VISION or caching controls: the CLI takes none of them.
    features=frozenset(
        {
            _C.MULTI_TURN,
            _C.SYSTEM_PROMPT,
            _C.STREAMING,
            _C.STREAMED_THINKING,
            _C.REASONING_EFFORT,
            _C.OWN_TOOL_LOOP,
            _C.IMPLICIT_PROMPT_CACHING,
        }
    ),
)

#: Calls run by the installed Claude Code CLI on the signed-in person's own
#: Claude subscription. Not in :func:`default_registry`: add it on purpose, with
#: :func:`with_claude_code`. Models are Claude Code's names: ``haiku``,
#: ``sonnet``, ``opus`` or a full ID such as ``claude-sonnet-5-5``.
CLAUDE_CODE = ProviderSpec(
    name="claude-code",
    kind=KIND_CLAUDE_CODE,
    capabilities=_CLAUDE_CODE_CAPS,
    is_local=True,  # runs here: never routed through a gateway
    label="Your Claude subscription (Claude Code)",
    known_models=("haiku", "sonnet", "opus"),
)


def with_claude_code(registry: Registry | None = None) -> Registry:
    """``registry`` (default: :func:`default_registry`) with :data:`CLAUDE_CODE`
    added, for a program whose user has chosen to use their own subscription.

    Only for that: Anthropic allows a person's own use, and an application
    offering it as the user's own choice with the unmodified Claude Code; not a
    default, and never a hosted service. See the README."""
    registry = registry or default_registry()
    registry.add(CLAUDE_CODE)
    return registry
