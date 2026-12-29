# Changelog

All notable changes to this project are documented here. This project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `generate_structured` sends `json_schema` to LM Studio, which rejected
  `json_object` with HTTP 400. The local Gemma 4 E2B, E4B and 12B QAT cards
  now grade structured output as `best_effort`
  ([#25](https://github.com/IDEMSInternational/inferenceswitch/issues/25)).

## [0.18.0] — 2026-12-17

Calls on a person's own Claude subscription, through Claude Code.

### Added

- **Provider `claude-code`**, not registered by default (`with_claude_code()` adds it): runs the
  installed Claude Code CLI on its signed-in subscription. `generate_structured`, `generate_text`
  and `chat` without tools; `run_tools` with Claude Code running the loop and calling the
  caller's handlers through an MCP server on 127.0.0.1. `chat` with tools is unsupported. The
  README says what Anthropic's terms allow
  ([#61](https://github.com/IDEMSInternational/inferenceswitch/issues/61)).
- `Capability.OWN_TOOL_LOOP`, `StructuredMode.CLAUDE_CODE_JSON_SCHEMA`, `UsageLimitError`.
- `Client.run_tools` hands the loop to a provider with `OWN_TOOL_LOOP`.

## [0.17.1] — 2026-12-02

llama.cpp's `llama-server` now enforces the schema of a structured call.

### Changed

- **`llamacpp` enforces the schema:** `generate_structured` sends
  `response_format={"type": "json_schema", ...}`, which `llama-server` turns into a grammar, in
  place of `json_object`. The schema is still written into the prompt, since a grammar carries no
  field descriptions, so the prompt is the same as before. Not OpenAI's strict mode: the schema
  is sent as written, the reply is not checked client-side, and `llama-server` leaves unenforced
  what its grammar cannot express, such as some string patterns
  ([#58](https://github.com/IDEMSInternational/inferenceswitch/issues/58)).

## [0.17.0] — 2026-11-29

A local server's own time on `Usage`, and llama.cpp's `llama-server` as a provider.

### Added

- **Local provider `llamacpp`:** llama.cpp's own `llama-server`, OpenAI-compatible and keyless
  at `http://localhost:8080/v1` (its default port), next to `ollama` and `lmstudio`. Of the
  three it is the one whose `/v1/chat/completions` reports its own prompt and generation time,
  so `Usage.prompt_seconds` / `generation_seconds` are filled on every call, streamed or not.
  Thinking is turned off on the server (`--reasoning off`, or `reasoning = off` in a router
  presets file), not per call. No model-card routes: in router mode its model names are the
  presets file's own section names. The llama.cpp replies under `tests/replies` are now
  recordings from a running `llama-server` rather than written to its source's shape
  ([#56](https://github.com/IDEMSInternational/inferenceswitch/issues/56)).

- **A local model server's own time on `Usage`:** `Usage.prompt_seconds` and
  `Usage.generation_seconds`, the seconds the server itself says it spent reading the prompt
  and generating the reply. Read from llama.cpp's `timings` (`prompt_ms`, `predicted_ms`),
  streamed and not, and from LM Studio's `stats` (`time_to_first_token`, `generation_time`),
  which only its `/api/v0` endpoint fills, and only when not streaming. `None` where the server
  reports no timing (LM Studio's `/v1`, Ollama's `/v1`, every hosted provider): never a guess,
  never wall-clock time. Summed by `Usage.__add__` like the token counts
  ([#52](https://github.com/IDEMSInternational/inferenceswitch/issues/52)).

### Fixed

- **A streamed OpenAI-compatible reply cut short no longer raises.** A streamed call that hit
  `max_tokens` (`finish_reason: "length"`) or a content filter raised the OpenAI SDK's
  `LengthFinishReasonError` / `ContentFilterFinishReasonError`. It now returns what the same
  call not streamed returns: the cut reply with `StopReason.MAX_TOKENS` or `StopReason.REFUSAL`,
  and its usage. A cut structured reply fails with `StructuredOutputError`, as it does
  unstreamed ([#54](https://github.com/IDEMSInternational/inferenceswitch/issues/54)).

## [0.16.0] — 2026-11-26

A gateway route, and every adapter names its address.

### Added

- **Gateway route:** `Client(gateway=Gateway(url, token))` sends every hosted provider's calls
  (or those `providers=` names) to `<url>/<provider>` plus the path of the provider's own
  address, with the token where the key goes. It works the same way for Anthropic, Gemini and
  every OpenAI-compatible provider. A routed provider's key is never looked up. A per-call
  `api_key=` (a person's own key) goes through only with `own_keys=True`, and otherwise raises
  the new `GatewayKeyError` before anything is sent. Local servers are never routed, and a
  routed provider counts as available. For a deployment whose code must not hold provider keys
  ([#50](https://github.com/IDEMSInternational/inferenceswitch/issues/50)).
- `ProviderSpec.address`: the provider's `base_url`, or its kind's official address
  (`OFFICIAL_BASE_URL_BY_KIND`).

### Changed

- **Every adapter names its address.** The Anthropic and Gemini adapters now honour
  `ProviderSpec.base_url`. The registry gives `anthropic`, `gemini` and `openai` their official
  addresses, and every adapter passes the address to its SDK. **Breaking:** the SDKs'
  own base-URL environment variables (`ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`,
  `GOOGLE_GEMINI_BASE_URL`) no longer redirect calls; use a `Gateway`, or a registry entry with
  your own `base_url`. The Gemini adapter also always uses the Gemini API, even when
  `GOOGLE_GENAI_USE_VERTEXAI` is set.

## [0.15.0] — 2026-11-26

Pick the newest model at a rung, and Python 3.11 as the floor.

### Added

- **Pick the newest model at a rung:** `prefer="newest"` (`Preference.NEWEST`) ranks the closest
  rung first, then the latest release date, then the card's position; cards with no date come
  last. `select_model(rung, providers=[p], allow_higher=False, prefer="newest")` is provider
  `p`'s newest model at that rung, and `ModelCards.newest(rung, provider)` answers the same
  from the cards alone. Cards gain an optional `released` field (ISO date), filled in for the
  Anthropic, OpenAI, Google, Mistral and DeepSeek cards, gpt-oss, Gemma 4 and Qwen3 from their
  makers' changelogs and announcements; a card without it still loads. `Candidate` records
  `released`. The sweep keeps the field (and any card field it has no layout for) when it
  rewrites the file ([#46](https://github.com/IDEMSInternational/inferenceswitch/issues/46)).

### Changed

- **An exact price tie goes to the newer model** under `cheapest` (the default) and `fastest`:
  after price and rung, hosted candidates are ranked by `released` (latest first, undated last)
  before card position, and the reason says so. Free local models are not a price tie; card order
  still decides among them. With the shipped cards this changes one pick: `large` with no provider
  restriction is now `openai/gpt-6.1-sol` (released 2026-09-29) rather than
  `anthropic/claude-sonnet-5-5` (2026-09-28), both $4.00/M blended. Option 1 of the options in
  [#47](https://github.com/IDEMSInternational/inferenceswitch/pull/47), chosen by Gabriel on
  2026-11-26; `cheapest` stays the default
  ([#46](https://github.com/IDEMSInternational/inferenceswitch/issues/46)).

### Removed

- **Python 3.10 support is dropped:** `requires-python` is now `>=3.11`, the 3.10 classifier is gone
  and CI tests 3.11 and 3.12. Python 3.10 reached end of life on 2026-10-01, and the `pytest (py3.10)`
  job had been red since 2026-11-17 because `tests/test_sdk.py` uses `tomllib`, stdlib from 3.11. A
  3.10 install resolves to 0.14.0, the last release that supports it
  ([#44](https://github.com/IDEMSInternational/inferenceswitch/issues/44)).

## [0.14.0] — 2026-11-24

What a host needs to run STACK's agents on it: how long a prompt cache stays warm, and what a
stopped call was billed.

### Added

- **A stopped streamed call hands back the usage it had reported:** `partial_usage(error)`
  returns a `Usage` marked `partial=True` (a lower bound; a count still `None` was not
  reported), priced as any usage through `Cost.usd`. A host ends a call at its Stop by
  raising from `on_stream`; the usage travels on the exception. Anthropic: the prompt's
  input, cache-read and cache-write counts from `message_start`, the output so far from
  `message_delta`. Gemini: the last `usage_metadata` seen (running totals). OpenAI-compatible:
  usage comes only in the last chunk, so a call stopped before it has every count `None`:
  billed, by an unknown amount, nothing invented. `Usage.partial` is new (False by default;
  a sum with a partial usage is partial)
  ([#41](https://github.com/IDEMSInternational/inferenceswitch/issues/41)).
- **`Text.ttl`: how long a cache breakpoint stays warm** (`"5m"` or `"1h"`, with
  `cache=True`). On Anthropic a `"1h"` is sent as `cache_control: {"type": "ephemeral",
  "ttl": "1h"}`; `"5m"` and None send what they always did, the API's own five
  minutes. A host that lets the person choose the lifetime (anastom's run setting)
  can now pass it on ([#37](https://github.com/IDEMSInternational/inferenceswitch/issues/37)).

### Fixed

- **A stopped OpenAI-compatible stream is closed.** When `on_stream` raised (how a
  host ends a call at its Stop), the response stayed open and the provider kept
  generating, and billing, until it was collected. The stream is now closed when the
  loop ends or raises, as the Anthropic adapter's already was
  ([#37](https://github.com/IDEMSInternational/inferenceswitch/issues/37)).

## [0.13.1] — 2026-11-18

### Fixed

- **`stream_silence` works with the current SDKs.** It built an `httpx.Timeout`, which
  anthropic 2 and openai 3 (they run on `httpx2`) reject with a `TypeError` the first
  time a call is made. It now builds the SDK's own `Timeout`. Found installing 0.13.0
  fresh for anastom; the tests had run against older SDKs.

## [0.13.0] — 2026-11-17

Cards for the open models used as small steps
([#29](https://github.com/IDEMSInternational/inferenceswitch/issues/29)), the
benchmark scores that back their placement, and a weekly sweep that keeps both
and the prices current.

### Changed

- **Rungs are capability levels, placed by measured scores, not vendor tiers.**
  A tool built for `mid` should get roughly the same results from any provider's
  `mid` model. The thresholds are fixed (Epoch ECI `small` 130, `mid` 152, `large`
  163, `frontier` 168; frozen, never moved when a new generation arrives; see
  `docs/model-cards.md`). 17 cards move, so `select_model` returns different
  models:
  - `frontier` to `large`: `claude-opus-5`, `claude-fable-5`, `claude-fable-5-1`;
    `frontier` to `mid`: `claude-opus-4-8`
  - `large` to `mid`: `claude-sonnet-4-6`, `claude-sonnet-5`, `gpt-5.4`,
    `grok-4.6`, `mistral-large-4`; `large` to `small`: `deepseek-v4-pro`
  - `mid` to `small`: `claude-haiku-4-5`, `gpt-5.4-mini`, `gpt-4.1`,
    `gpt-oss-120b`, `llama3.3-70b`, `mistral-medium-3-5`, `qwen3-32b`
  - `qwen3.8-27b` goes from `mid` to `small` too (before it was moved, 20.1 on
    the Artificial Analysis index and 152.6 on the ECI).
  - `mistral-large-3` goes from `large` to `small`: it has no Epoch score, but its
    other benchmarks estimate an ECI of about 135 [127, 142].
  - the `small` edge at 130 puts `llama3.3-70b`, `gpt-4o-mini` and `llama3.1-8b`
    on `nano`: a rung is capability, so a 70B model that scores like GPT-4o mini
    is `nano`.
  Each moved card's `notes` says so. Cards with no score keep their placement.

### Added

- **An `openrouter` provider** (`OPENROUTER_API_KEY`, `https://openrouter.ai/api/v1`,
  OpenAI-compatible, structured output best effort). Selected explicitly:
  `openrouter/z-ai/glm-5.3-flash`. Answers the question #29 left open: a
  gateway with one key and a fixed `base_url` is a provider of its own.
- **`ModelCard.benchmarks`** (`Benchmark`, `ModelCard.benchmark(name)`): published
  scores for a model, each with its source, date, version and (where the source
  gives one) 95% interval, as evidence for its rung. A card is placed on two
  independent views, Epoch AI's Capabilities Index and Artificial Analysis's
  index, and on the lower of them; no single benchmark places it (see
  "Benchmarks as evidence" in `docs/model-cards.md`). Optional; selection does not read them. Format stays `1`: a card file
  without the field loads as before, and an older inferenceswitch rejects one
  with it, since unknown fields are rejected.
- **24 model cards**: `qwen3-30b-a3b` (Ollama, LM Studio, OpenRouter; thinking on
  or off only, no `reasoning_effort`), `glm-5.3`, `glm-5.3-flash`,
  `minimax-m3.1-flash`, `mimo-v2.6-flash`, `mimo-v2.6-pro`, `kimi-k3.1-pro`,
  `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017`, `qwen3.8-flash`,
  `qwen3.8-2.4t-a95b`, `qwen3.6-35b-a3b`, `qwen3.6-27b`, `qwen3.5-9b`,
  `nemotron-3.5-lightning`, `nemotron-3.5-super-vl`, `gemma-4-31b`,
  `gemma-4-26b-a4b`, `step-3.7-flash`, `hy3`, `hy4`, `inkling-2-small`,
  `granite-4.2-8b` and `muse-glimmer-30b`, each placed on those two views.
  `kimi-k3.1-pro` is `mid`, a candidate for `large`: its two views split. The
  existing cards the two sources cover gain their scores too (50 with an ECI, 41
  with an Artificial Analysis page).
- **Gemma 4 E4B and 12B (QAT) cards** on `lmstudio`, `gemma-4-e4b` `nano` (an effective-4B on-device model, though its scores match a
  small one, so `select_model("small")` skips it) and `gemma-4-12b-qat` `small` (no
  Epoch row; placed by its scores against `qwen3.5-9b`), with tool calling,
  streaming thinking, image input and `reasoning_effort none` seen against a live
  LM Studio (2026-11-16). Structured output is `none` for the reason on the E2B
  card (#25). `gemma-4-12b-qat` is its own card: Google's 4-bit
  quantization-aware build.
- **A provider-by-rung table in the README**, generated from the cards: each
  provider's models on the rung they are placed on, best first, so a column reads
  as the equivalent choices across providers. Redrawn by each sweep; a test fails
  if it is stale.
- **An ECI estimated from a card's other benchmarks**, for the models Epoch has not
  scored (HLE, GPQA, IFBench, tool use and so on mapped onto the ECI scale from the
  cards that have both, ignoring any benchmark at its floor or ceiling; leave-one-out
  error about 4 ECI points, so the band is wide and a card inside it is not moved).
  The README explains how a rung is decided.
- **`docs/model-cards-chart.svg`**, the chart in the README: every card, grouped
  by rung, against the evidence its rung is read from: the Epoch Capabilities Index
  (a dot with its 95% interval, or for a card Epoch has not scored a diamond with a
  dashed bar at its estimated ECI) and the Artificial Analysis index (a dot), each in
  the rung's band on that scale. Redrawn by `python tools/sweep.py chart` and by each
  weekly sweep. A test fails if it is stale.
- **`tools/sweep.py` and `.github/workflows/sweep.yml`**: a weekly job that
  refreshes `openrouter` route prices and benchmark scores (Epoch ECI, Artificial
  Analysis) in a pull request, and
  keeps one issue of what needs a person (new open models, prices OpenRouter lists
  differently from a card, cards whose scores suggest another rung). Standard library only; no
  keys and no model calls.

- **`Client(stream_silence={provider: seconds})`**: how long a *streamed* call to that provider
  may go without a byte before it fails with the SDK's own timeout error
  (`anthropic.APITimeoutError`, `openai.APITimeoutError`, `httpx.ReadTimeout` for Gemini).
  A provider left out, or `None`, keeps its SDK's default (ten minutes for Anthropic and
  OpenAI), so nothing changes for a caller that does not set it. A call that does not stream is
  never cut short. A dropped connection mid-reply (wifi off) otherwise leaves the call pending for
  that long; local servers can take minutes to a first token, so leave them out. The Anthropic and
  OpenAI SDKs retry a timeout twice, so a call fails after about three limits (Gemini's, after
  one)
  ([waypoint-anastom#144](https://git.idems.international/IDEMSInternational/waypoint-anastom/issues/144)).

## [0.12.0] — 2026-11-11

### Added

- **`ProviderSpec.label`, `key_hint`, `title` and `takes_key`, and
  `Registry.key_providers()`**: which providers take an API key, what a person
  calls them and what their keys look like, so an application lists keys from
  the registry instead of its own table (anastom#1324).

## [0.11.0] — 2026-11-09

Adds a local Gemma model and lets a model card turn on `reasoning_effort` for
LM Studio, so an application can run its agents on a small local model
([#24](https://github.com/IDEMSInternational/inferenceswitch/issues/24),
decision [#26](https://github.com/IDEMSInternational/inferenceswitch/issues/26)).

### Added

- **A model card for `google/gemma-4-e2b`** on `lmstudio`: rung `nano` (an
  effective-2B model), 131072-token context, native tool calling, streaming
  with streamed thinking, image input and `reasoning_effort`, each seen against
  a live LM Studio. Structured output is graded `none` until
  [#25](https://github.com/IDEMSInternational/inferenceswitch/issues/25) is
  fixed (LM Studio answers 400 to the `json_object` format inferenceswitch
  sends it).
- **`effort=` on LM Studio, for carded models.** The `lmstudio` provider now
  sends `reasoning_effort`, and `Effort.NONE` sends `"none"` for Gemma (LM
  Studio's `"minimal"` leaves its thinking on). The capability is declared by
  the card, not the provider, so an LM Studio model with no card still raises
  `UnsupportedCapabilityError` for `effort=`, as before. `ollama` is unchanged.

## [0.10.0] — 2026-10-31

Sends images to the models that read them
([#22](https://github.com/IDEMSInternational/inferenceswitch/issues/22)), and
adds xAI as a provider.

### Added

- **`Image`**, a content part of a user message: bytes or a base64 string,
  and a media type (PNG, JPEG, GIF or WebP). `user(text, images=[...])` puts
  images before the text. `Image.from_file(path)` guesses the type from the
  extension.
- **`images=`** on `generate_structured`, `generate_structured_json` and
  `generate_text`: sent in the user turn after `cache_prefix` and before
  `prompt`. `chat` and `run_tools` take images in their messages.
- Each adapter sends its provider's native part: Anthropic an `image` block
  with a `base64` source, OpenAI-compatible servers an `image_url` part with a
  `data:` URL, Gemini `inline_data`.
- An image sent to a model without `Capability.VISION` raises
  `UnsupportedCapabilityError` before any request, as an image outside a user
  message raises `InferenceSwitchError`.
- **The `xai` provider** (OpenAI-compatible, `https://api.x.ai/v1`,
  `XAI_API_KEY`, `grok-*` routes there), with cards for `grok-4.6` (vision,
  `reasoning_effort` low to xhigh) and `grok-4.20-0309-non-reasoning`
  (vision off until checked, no effort). No sampling parameters are sent.

## [0.9.0] — 2026-10-29

Says which provider SDK each provider needs, so an application that freezes
inferenceswitch can install and bundle exactly those
([anastom#628](https://github.com/IDEMSInternational/anastom/issues/628)).

### Added

- **`ProviderSpec.sdk`**, an `SDK(extra, modules)`: the `inferenceswitch`
  extra that installs the provider's SDK, and the packages its adapter imports
  when first used. Every OpenAI-compatible provider (OpenAI, Mistral, DeepSeek,
  Groq, Ollama, LM Studio) needs the `openai` extra; Anthropic `anthropic`;
  Gemini `gemini` (`google.genai`). A PyInstaller build cannot follow those
  lazy imports, so it collects `modules` itself. The table is
  `inferenceswitch.registry.SDK_BY_KIND`, and a test keeps the adapters'
  imports and the extras in `pyproject.toml` in step with it.

## [0.8.0] — 2026-10-29

Prices cached prompt tokens, so a call's cost no longer reads low when the
prompt was cached
([anastom#629](https://github.com/IDEMSInternational/anastom/issues/629)).

### Added

- **`Cost.cache_read` and `Cost.cache_write`**, optional per-million prices in
  the model cards, set on every Anthropic card (writes at 1.25x input, the
  5-minute cache; reads from Anthropic's price list: 0.1x input, but $0.20 on
  Opus 5.5 and Sonnet 5.5 and $0.25 on Fable 5.1). Other providers' cards
  leave them out until their cache prices are checked.
- **`Cost.usd(usage)`**: a call's cost at list price, and which cache counts
  (`"cache_read"`, `"cache_write"`) the card had no price for and so left out.

### Changed

- **`Usage.input_tokens` is now the uncached part of the prompt on every
  provider**, as it already was on Anthropic. OpenAI-compatible providers and
  Gemini count cached tokens inside their prompt total; inferenceswitch now
  subtracts `cache_read_tokens` from it, so the prompt is always
  `input_tokens + cache_read_tokens + cache_write_tokens`. Code that read
  `input_tokens` as the whole prompt on those providers should add
  `cache_read_tokens` back.

## [0.7.0] — 2026-10-28

Hands over thinking and text while a call runs
([#18](https://github.com/IDEMSInternational/inferenceswitch/issues/18)).
Callers pinned to `<0.7` need to raise the pin to use it; nothing existing is
removed, and requests without the new argument are unchanged.

### Added

- **`on_stream` on `chat`, `run_tools`, `generate_text`, `generate_structured`
  and `generate_structured_json`.** Called with a `StreamDelta(kind, text)`
  for each piece of thinking (`"thinking"`) or answer text (`"text"`) while
  the reply streams, so a host can show what a model is thinking before the
  call finishes. What each call returns is unchanged. Anthropic reads the
  thinking and text deltas off the stream it already used, and asks for
  `display: "summarized"` when thinking is on and a callback is given. Gemini
  streams with `include_thoughts`. OpenAI-compatible providers stream and
  read `reasoning_content` or `reasoning` deltas; the chunks are accumulated
  by the OpenAI SDK's own `ChatCompletionStreamState`. Requests without
  `on_stream` are unchanged.
- `Capability.STREAMED_THINKING`, on Anthropic, Gemini and DeepSeek.
- `StreamDelta` and `StreamCallback` exports.

## [0.6.0] — 2026-10-13

Lets structured calls cache a static prefix
([#15](https://github.com/IDEMSInternational/inferenceswitch/issues/15)).
Callers pinned to `<0.6` need to raise the pin to use it; nothing existing is
removed, and requests without the new argument are unchanged.

### Added

- **`cache_prefix` on `generate_structured` and `generate_structured_json`.**
  Static text sent before `prompt`, in the same user turn. On Anthropic it is
  its own content block with a `cache_control` breakpoint, which also caches
  the system prompt and the schema (or `generate_json` tool) above it. This
  works with all three Anthropic mechanisms: `output_config`, strict tool and
  tool. On Gemini and OpenAI-compatible providers it is sent first so their
  implicit prefix caching can match it. It is a hint and never raises.
  `usage.cache_write_tokens` and `usage.cache_read_tokens` show the cache
  write and later hits.
- `examples/prompt_caching.py structured <model>`.

## [0.5.0] — 2026-10-12

Lets a host steer and observe `run_tools`
([#13](https://github.com/IDEMSInternational/inferenceswitch/issues/13)).
Callers pinned to `<0.5` need to raise the pin to use it; nothing existing is
removed, and `run_tools` behaves as before when the new arguments are omitted.

### Added

- **Stop conditions for `run_tools`.** `terminal_tools={"decide"}` ends the
  loop once a call to one of those tools succeeds; `stop_when(call, output)`
  does the same for any condition on the handler's return value. The rest of
  that round's calls still run, so the history stays valid to continue from,
  and a call that errors never stops the loop, so the model can retry it.
- **Hooks for `run_tools`.** `on_response(response, seconds)` after each model
  call and `on_tool_call(call, result, seconds)` after each tool call, so a
  host can trace the loop as it runs.
- **History and usage out of `run_tools`.** `return_run=True` returns a
  `ToolRun`: the final response, the full message history (ready to continue
  from), usage summed over every model call, the number of calls, and the
  call that stopped the loop. `Usage` now supports `+`.
- **`run_tools(cache=...)`** forwards a `CacheHandle` to every round, with the
  same rules as `chat(cache=)`. `tools` may be omitted when the cache's prefix
  holds them.

## [0.4.1] — 2026-10-12

### Fixed

- **`select_model` no longer offers Gemini 2.5 models.** Google now answers
  `gemini-2.5-pro` and `gemini-2.5-flash-lite` with 404 "no longer available
  to new users", and limits the whole 2.5 line to accounts that used it before.
  With both a Gemini and an Anthropic key, `select_model("large",
  structured_output="reliable")` picked `gemini/gemini-2.5-pro` (the cheapest
  `large` card), so the first call failed. The `gemini-2.5-pro`,
  `gemini-2.5-flash` and `gemini-2.5-flash-lite` cards are removed, and
  `gemini-2.5-flash` leaves the Gemini `known_models`. Passing these ids to
  `chat()` still works for accounts that have access, and those accounts can
  merge the cards back in with `default_cards().merged(...)`. The remaining
  Gemini cards were checked against the live API on 2026-10-12.
  `gemini-3.1-pro-preview` is still the Gemini `large` card. Google offers it
  only on paid tiers, so a free-tier key gets a 429 on it
  ([#12](https://github.com/IDEMSInternational/inferenceswitch/issues/12)).
- A test now fails if any card routes to a model listed as retired
  (`RETIRED_MODELS` in `tests/test_model_cards.py`). `docs/model-cards.md`
  says when to add to that list.

## [0.4.0] — 2026-10-12

Adds a provider allow-list to model selection
([#9](https://github.com/IDEMSInternational/inferenceswitch/issues/9)).
Callers pinned to `<0.4` need to raise the pin to use it; nothing existing is
removed.

### Added

- **Provider allow-list for `select_model`**
  ([#9](https://github.com/IDEMSInternational/inferenceswitch/issues/9)).
  `providers=["anthropic", ...]` restricts selection to those registry
  providers, for reasons the ranking can't see (credits, contracts, data
  agreements). The filter applies before ranking, so the explanation still
  covers the choice. Routes on other providers are listed as excluded by the
  restriction and their availability is not checked. The reason says the
  candidates were restricted, `to_dict()` records the list under
  `request.providers` (`None` when unrestricted), and `NoModelAvailableError`
  leads with the restriction. Unregistered names, or an empty list, raise
  `ValueError`. Callers that don't pass `providers` see no change, except the
  new `providers` key in the request record.

## [0.3.0] — 2026-10-11

Adds model cards and selection by rung
([#7](https://github.com/IDEMSInternational/inferenceswitch/issues/7)). Callers
pinned to `<0.3` need to raise the pin to use them; nothing existing is removed.

### Fixed

- **OpenAI reasoning models no longer 400 on every call.** The OpenAI-compatible
  adapter always sent `temperature` (default `0.1`) and the output cap as
  `max_tokens`. GPT-5 and later, and the o-series, reject both. For the
  `openai` provider the cap is now sent as `max_completion_tokens`, which every
  OpenAI chat model accepts. `temperature` is sent only to models that accept
  sampling parameters: per model, from a new
  `Capabilities.model_sampling_params` table (on OpenAI, the `gpt-4*` and
  `gpt-3.5` lines) and any model card. Other OpenAI-compatible servers
  (Mistral, DeepSeek, Groq, Ollama, LM Studio) are unchanged.
- **`Effort.NONE` on OpenAI sends a level each model accepts.** It was always
  `"minimal"`, which GPT-5.1 and later reject. It is now `"none"` on GPT-5.1
  and later (including GPT-5.4, 5.6 and GPT-6 Sol / Luna), `"minimal"` on the
  original GPT-5 models, and `"low"` on models with neither (GPT-6 Astra,
  6.1 Sol, the o-series, and unknown models). The table is
  `config["reasoning_none"]` on the `openai` registry entry.
- **`Effort.MAX` on OpenAI asks for the most each model accepts.** It was
  always clamped to `"high"`. It is now `"max"` on GPT-5.6 and GPT-6
  (including 6.1), `"xhigh"` on GPT-5.4, and still `"high"` elsewhere (the
  original GPT-5 line, 5.1, the o-series, unknown models). The table is
  `config["reasoning_max"]`.
- **Claude Haiku 5.5's default output cap is 128K**, not the 64K fallback for
  unknown models: `claude-haiku-5` joins `CLAUDE_MAX_OUTPUT_TOKENS`.
- **The Gemini catalog uses Google's current ids.** `known_models` was
  `gemini-3-flash` (not an id Google documents; the model is
  `gemini-3-flash-preview`) and `gemini-3.5-flash` (now served by 3.6 Flash).
  It is now `gemini-2.5-flash`, `gemini-3-flash-preview`, `gemini-3.6-flash`
  and `gemini-3.8-flash`. Bare `gemini-*` names still route by prefix, so code
  passing the old names is unaffected; only `known_models()` and `models_for`
  list different entries. `gemini-3.8-flash` joins the output-cap table.
- **OpenAI structured output is enforced** (`strict: true`). The schema was
  sent as non-strict guidance. It is now translated to the strict subset by the
  new `inferenceswitch.schema.to_openai_strict_schema`: every object is closed
  and lists every property as required, optional properties become nullable,
  maps become key/value arrays, `oneOf` becomes `anyOf`, and keywords strict
  mode lacks (`minLength`, `maxLength`, ...) move into the description. On the
  way back, `restore_openai_strict` drops the nulls for optional fields and
  folds maps back, and the result is checked against your original schema
  (`StructuredOutputError` on a mismatch). A schema strict mode cannot express
  (a free-form object, a multi-entry `allOf`, a non-object root) is sent
  non-strict, as before. OpenAI model cards are graded `reliable` accordingly.
  Other OpenAI-compatible providers are unchanged.
- **DeepSeek structured output** now asks for `json_object` with the schema in
  the prompt, validated client-side. DeepSeek documents no `json_schema`
  response format, which is what was sent before. `STRICT_SCHEMA_OUTPUT` is no
  longer advertised for `deepseek`.

### Added

- **Model cards**: a versioned data file shipped in the package
  (`inferenceswitch/model_cards.json`, read with `json`) with one card per
  model: a vendor-neutral rung (`nano` / `small` / `mid` / `large` /
  `frontier`, provisional), a structured-output grade (`reliable` /
  `best_effort` / `none`), context window, list price per provider route,
  per-model capability overrides, and family, parameter count and quantization
  for open-weight models. 50 seed cards: Anthropic (Claude 4.x and 5.x),
  Gemini (2.5 through 3.8), OpenAI (GPT-6, 5.6, 5.4 and the 4.x non-reasoning
  models), Mistral (Large 4/3, Medium 3.5, Small 4, Ministral 3), DeepSeek
  (Flash, V4 Pro), Groq (gpt-oss, Qwen3.8 27B), and Qwen3, Llama and gpt-oss
  on Ollama and LM Studio. Prices are list prices checked on 2026-10-11. `ModelCard`, `ModelCards`, `default_cards()`; consumers
  add or override cards with `default_cards().merged(...)` and
  `Client(cards=...)`. Placement rubric in `docs/model-cards.md`.
- **`Client.select_model(rung, needs=..., structured_output=..., min_context=...,
  local_only=..., prefer="local" | "cheapest" | "fastest")`** picks an
  available model: providers with a key, and local servers that answer
  `GET /models` (only the models they list count). The rung is a floor (this
  rung or above; `allow_higher=False` for exactly this rung). Returns a
  `Selection` with the routable `model`, the `reason` it won, every candidate
  with why it was excluded, and `to_dict()` for run records. Raises
  `NoModelAvailableError` naming the unavailable providers and the
  requirements that excluded the rest.
- `Client.availability()`, `Client.card(model)`, `ProviderAvailability`,
  `static_availability()` and `Client(availability=...)` to declare
  availability instead of checking it (tests, environments that must not probe).

### Changed

- `known_models` for OpenAI (GPT-6, 5.6, 5.4 and 4.x), Mistral (Large 4/3,
  Medium 3.5, Small 4, Ministral 3) and DeepSeek (Flash, V4 Pro), each with a
  card. They route by prefix as before; they now appear in `known_models()`
  and `models_for` as routable ids instead of a bare provider name.
- The Anthropic catalog (`known_models`) adds the Claude 5.x models: Haiku 5.5,
  Sonnet 5 and 5.5, Opus 5 and 5.5, Fable 5 and 5.1. They were already
  routable by prefix; they now appear in `known_models()` and `models_for`.

- **Capabilities are per model where a card says so.** `supports`, `require`
  and `capabilities` given `model=` apply that model's card on top of the
  provider defaults, and `chat`'s capability gates use them. Today this only
  adds: `SAMPLING_PARAMS` is reported for Claude Haiku 4.5 and Sonnet 4.6. A
  card that removes a feature makes `chat` raise `UnsupportedCapabilityError`
  for that model. Provider-level calls (`supports(cap, "anthropic")`,
  `providers_for`, `models_for`) are unchanged.
- The `openai` provider no longer advertises `SAMPLING_PARAMS` at the provider
  level (support is per model, as on Anthropic):
  `supports(Capability.SAMPLING_PARAMS, "openai")` is now `False`, and `True`
  for `model="openai/gpt-4o-mini"` and the other models that accept it.

## [0.2.0] — 2026-10-11

0.2 rather than 0.1.1: besides the fixes, this adds API and narrows what the
Anthropic adapter accepts (see *Changed*). Callers pinned to `<0.2` need to
raise the pin.

### Fixed

- **Tool-call markup leaking into a string field is repaired** on the Anthropic
  tool paths (`TOOL_USE`, `STRICT_TOOL_USE`). A tool call sometimes ran one
  string argument on into the next, e.g. a `caveats` value ending
  `...</caveats>\n<parameter name="next_step">...` with `next_step` missing
  ([terraso-planning#369](https://github.com/IDEMSInternational/terraso-planning/pull/369),
  [#332](https://github.com/IDEMSInternational/terraso-planning/issues/332)). Trailing closing tags (the field's own,
  `</parameter>`, `</invoke>`, `</function_calls>`) are now stripped from
  top-level string fields, and each `<parameter name="X">value` segment is moved
  back out as field `X` (JSON-decoded when it parses), never overwriting a field
  already present. Models on structured outputs, which is every Claude 5.x model
  including Sonnet 5 and Opus 5, do not go through a tool and are unaffected.
- **Anthropic structured JSON now uses structured outputs** (`output_config.format`,
  constrained decoding) instead of a forced, non-strict tool
  ([#1](https://github.com/IDEMSInternational/inferenceswitch/issues/1)).
  `generate_structured_json` works on Claude Opus 5.5, Sonnet 5.5, Fable 5.1 and
  Mythos 5.1, which reject forced `tool_choice` with a 400, and the result can no
  longer arrive nested under a stray key such as `{"$PARAMETER_NAME": {...}}`.
- **`chat(force_tool=...)` and `ToolChoice.REQUIRED` work on Claude Opus 5.5,
  Sonnet 5.5, Fable 5.1 and Mythos 5.1**, which reject `tool_choice` `"tool"`
  and `"any"` with a 400. On those models the request goes out with
  `tool_choice: auto` and a system-prompt line asking for the tool (appended
  after any system prompt you passed). Since the model can still answer without
  calling it, a turn with no call to the forced tool (or, for `REQUIRED`, no
  tool call at all) raises `ToolChoiceError`. Older Claude models are unchanged:
  they still get a forced `tool_choice`, and a turn without the call is returned
  as before.
- Gemini schema translation no longer rewrites an object carrying
  `additionalProperties: false` (as Pydantic's `extra="forbid"` emits) into a
  key/value array. The boolean is dropped instead, so callers no longer need to
  strip it before calling.

### Added

- `Client.generate_structured`, which returns a `StructuredResult` with the
  parsed `value`, the call's token `usage`, its `stop_reason` and the `raw`
  provider response
  ([#4](https://github.com/IDEMSInternational/inferenceswitch/issues/4)). Each
  adapter fills `Usage` with the same mapping as its `chat` path; fields a
  provider doesn't report are `None`. `generate_structured_json` is unchanged and
  returns `generate_structured(...).value`.
- `inferenceswitch.schema.to_anthropic_schema`: translates a schema to the
  dialect Anthropic structured outputs accept. It closes every object, rewrites
  maps to key/value arrays (folded back on the way out, as for Gemini), and
  removes unsupported constraints (`minimum`, `maximum`, `multipleOf`,
  `minLength`, `maxLength`, `pattern`, ...). Recursive schemas, external `$ref`
  and free-form objects raise the new `UnsupportedSchemaError` before any request
  is sent. `required` is kept as the caller wrote it.
- `inferenceswitch.schema.schema_errors`: a small dependency-free validator. The
  Anthropic adapter checks every structured result against the caller's original
  schema, including the constraints removed for the request, and raises
  `StructuredOutputError` (with `context["schema_errors"]`) on a mismatch.
- Per-model structured-output mechanism: `Capabilities.model_structured_output`
  and `Capabilities.structured_output_for(model)`. New `StructuredMode` values
  `OUTPUT_CONFIG_JSON_SCHEMA`, `STRICT_TOOL_USE` and `TOOL_USE`. Anthropic
  defaults to structured outputs, and models that predate them (Claude 3.x, Opus
  4 / 4.1, Sonnet 4) fall back to a tool offered with `tool_choice: auto` and an
  instruction to call it. On that non-strict path, an answer wrapped in a single
  stray key is unwrapped only when the key is not a schema property and the
  inner value validates.
- Per-model forced tool choice: `Capabilities.forced_tool_choice`,
  `Capabilities.model_forced_tool_choice` and
  `Capabilities.forced_tool_choice_for(model)`, matched like
  `model_structured_output`. Anthropic defaults to no forced choice, so a model
  newer than the table is not sent a request it would reject. Claude 3.x, 4.x,
  Opus 5, Sonnet 5, Fable 5 and Mythos 5 keep forced choice.
- `ToolChoiceError`, carrying the turn that came back as `.response` and the
  provider, model, requested choice, stop reason and tools called in `.context`.
- `StructuredOutputError` for an Anthropic refusal (`stop_reason: "refusal"`,
  with the category in `context["refusal_category"]`) and for a fallback
  response that did not call the tool.

### Changed

- `StructuredMode.FORCED_TOOL_USE` is a deprecated alias of `TOOL_USE`; the tool
  is no longer forced.
- The `anthropic` extra now requires `anthropic>=0.77`, the first SDK release
  with `output_config` on the Messages API.
- A free-form `{"type": "object"}` schema is rejected on Anthropic models that
  use structured outputs, because the dialect cannot express it.

## [0.1.0] — first public release

Initial release. Developed privately as `llmswitch` and renamed for
publication: that name was crowded on both PyPI and GitHub, and `llm` was too
narrow for a library that already dispatches to local small-model servers
(`ollama`, `lmstudio`) alongside the hosted providers.

- Static provider registry with prefix, `provider/model`, and explicit routing.
  Unroutable or ambiguous model strings raise `ProviderResolutionError` — there
  is no silent default provider.
- Uniform structured-JSON and plain-text generation across Anthropic, Gemini,
  OpenAI, and OpenAI-compatible providers (Mistral, DeepSeek, Groq, Ollama,
  LM Studio).
- Schema-dialect translation for Gemini's `response_schema`, which rejects
  `additionalProperties`: dict-typed nodes are rewritten to key/value arrays and
  folded back on the way out. Driven by the caller's own schema, including
  `$defs` / `$ref` and `anyOf`-wrapped optional dicts.
- Per-model output caps, with a process-wide table as the control surface.
- Portable prompt-caching surface across providers.
- Capability introspection (`models_for`, effort control, assertions).
- Zero required dependencies; provider SDKs are optional extras, lazily imported.

The entry points are `Client` and `Response`, unprefixed like every other
export (`Message`, `Tool`, `Usage`, `Capability`). They were `LLMClient` and
`LLMResponse` during private development; the prefix was dropped for the same
reason `llm` left the package name, and because the package already qualifies
them.
