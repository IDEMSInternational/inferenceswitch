# inferenceswitch

A lightweight, **import-only** multi-provider LLM dispatch library with
first-class structured output. Think liteLLM/OpenRouter, minus the proxy server,
the dynamic provider loading, and the commission — just a static registry and a
thick client so you stop re-writing `match provider` blocks across projects.

## Why it exists

Several of our projects were each re-implementing the same provider dispatch: map a
model name to a provider, build the right SDK client, and — the hard part —
force schema-valid JSON in each provider's own way. `inferenceswitch` owns that once.

It is deliberately small. No network proxy, no plugin system, no
caller-injected base URLs, and no logging at all — so keys cannot be logged.
Because this is a library you import rather than a service you run, there is no
server, no dynamic provider loading, and no deployment of ours to attack: the
runtime surface is the provider SDKs you already trust.

## Install

Provider SDKs are optional extras — install only what you use:

```
pip install "inferenceswitch[anthropic]"   # Anthropic (native)
pip install "inferenceswitch[gemini]"      # Google Gemini (native)
pip install "inferenceswitch[openai]"      # OpenAI + Mistral/DeepSeek/Groq/OpenRouter/Ollama/LM Studio/llama.cpp
pip install "inferenceswitch[all]"
```

## Usage

```python
from inferenceswitch import Client

client = Client()

# Structured output — same call regardless of provider mechanics.
data = client.generate_structured_json(
    model="claude-opus-4-8",             # routes to anthropic by prefix
    schema=MyPydanticModel.model_json_schema(),
    prompt="...",
    system="...",
)

# The same call, with the token usage the provider reported.
result = client.generate_structured(
    model="claude-opus-4-8",
    schema=MyPydanticModel.model_json_schema(),
    prompt="...",
)
result.value                # what generate_structured_json returns
result.usage.input_tokens   # Usage fields the provider doesn't report are None
result.usage.output_tokens
result.usage.prompt_seconds # a local server's own timing (llamacpp, LM Studio /api/v0), else None
result.stop_reason          # StopReason, and result.raw is the provider response

# Plain text.
text = client.generate_text(model="gemini-3.8-flash", prompt="Summarize ...")

# Key smoke-test (cheapest authenticated call, never raises).
ok, detail = client.verify_key("anthropic")
```

### Selecting a provider

| Form | Example | When |
|---|---|---|
| Prefix routing | `model="claude-opus-4-8"` | Native providers with unambiguous prefixes |
| `provider/model` | `model="groq/llama-3.3-70b-versatile"` | OpenAI-compatible / ambiguous model names |
| Explicit `provider=` | `provider="ollama", model="qwen2.5-coder"` | Local servers, or overriding routing |

Unroutable or ambiguous model strings raise `ProviderResolutionError` — there is
no silent default provider.

## Providers

| Provider | Kind | Key env | Notes |
|---|---|---|---|
| `anthropic` | native | `ANTHROPIC_API_KEY` | structured output via `output_config.format` (tool fallback on models that predate it) + dialect translation |
| `gemini` | native | `GEMINI_API_KEY` | structured output via `response_schema` + dict-dialect translation |
| `openai` | openai-compat | `OPENAI_API_KEY` | |
| `mistral` | openai-compat | `MISTRAL_API_KEY` | |
| `deepseek` | openai-compat | `DEEPSEEK_API_KEY` | |
| `xai` | openai-compat | `XAI_API_KEY` | Grok (`grok-*` routes here) |
| `groq` | openai-compat | `GROQ_API_KEY` | select explicitly (`groq/...`) |
| `openrouter` | openai-compat | `OPENROUTER_API_KEY` | one key, many hosted models; select explicitly (`openrouter/z-ai/glm-5.3-flash`), best-effort JSON |
| `cheaperinference` | openai-compat | `CHEAPER_INFERENCE_API_KEY` | [Cheaper Inference](https://www.cheaperinference.com/docs) · `cheaperinference/deepseek-v4.1-flash` (paid) |
| `freeai` | openai-compat | `FREEAI_API_KEY` | [FreeAI](https://www.freeai.com/docs) · `freeai/auto/chat:free` |
| `ollama` | openai-compat | — | local `http://localhost:11434/v1`, best-effort JSON |
| `lmstudio` | openai-compat | — | local `http://localhost:1234/v1`, best-effort JSON |
| `llamacpp` | openai-compat | — | local `http://localhost:8080/v1` (llama.cpp's `llama-server`), schema enforced as a grammar and also given in the prompt; reports its own prompt and generation time |
| `claude-code` | the Claude Code CLI | — | **not registered by default**: your own Claude subscription, through the installed `claude` program; see below |

Select Cheaper Inference or FreeAI explicitly with the qualified names above or
with `provider=`. For example, `provider="freeai", model="auto/chat:free"` keeps
the slash in the Auto route. Both use Chat Completions with best-effort JSON.
FreeAI may choose a different model for each request. Some backends may use
inputs for training. Review its [privacy policy](https://www.freeai.com/privacy)
before sending sensitive data.

## Your own Claude subscription (`claude-code`)

A person with a Claude subscription can run calls on it instead of an API key:
`claude-code` starts their installed, unmodified Claude Code (`claude -p`), signed in
as they signed it in. inferenceswitch never sees, reads or stores the login.

```python
from inferenceswitch import Client, with_claude_code

client = Client(registry=with_claude_code())   # added on purpose; never by default
client.verify_key("claude-code")               # installed and signed in? no model call
client.generate_structured(provider="claude-code", model="haiku", schema=..., prompt=...)
```

| Call | How |
|---|---|
| `generate_structured` | `--json-schema`, no tools; the value is also checked against the schema here |
| `generate_text`, `chat` without tools | the conversation is written into the prompt |
| `run_tools` | Claude Code runs the loop; your tools are served to it by an MCP server on 127.0.0.1 that only this call has the token for, so each call comes back to your handler. Hooks and stop conditions work as for other providers |
| `chat` with tools | **unsupported** (no `TOOL_CALLING`; `OWN_TOOL_LOOP` instead): the CLI runs every tool it is given, so a single turn's call is never handed back |

Each call runs in an empty temporary folder with the person's own CLAUDE.md,
settings, plugins and MCP servers left out (`--setting-sources ""`,
`--strict-mcp-config`), saves no session, and replaces Claude Code's own system
prompt with yours. API-key variables (`ANTHROPIC_API_KEY` and the like) are removed
from its environment, so it cannot quietly bill an API account; `result.raw` (a
`CliRun`) says who was billed (`billed_to`) and what the call would have cost at API
prices (`cost_usd`, notional on a subscription). The plan's usage window raises
`UsageLimitError`. Models are Claude Code's names (`haiku`, `sonnet`, `opus`) or a
full ID; name the provider, since `claude-*` routes to `anthropic`.

**What Anthropic's terms allow** (read 2026-12-17; check them again before you rely on this):

- *Your own use* of your own subscription through Claude Code, such as your own
  scripts and review tools, is ordinary Claude Code use.
- *An application may offer it as its user's own choice*: Claude Code's
  [legal page](https://code.claude.com/docs/en/legal-and-compliance) lets a product's
  users sign in with their own subscription through the unmodified Claude Code, and
  forbids a developer offering a Claude.ai login or collecting, storing or
  intermediating its credentials. The [Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview)
  page is stricter for products built on the SDK, which this provider does not use;
  ask Anthropic before advertising it widely.
- *Never a default, never a hosted service, never shared*: the
  [Usage Policy](https://www.anthropic.com/legal/aup) forbids services that route
  requests through consumer subscriptions, and the
  [Consumer Terms](https://www.anthropic.com/legal/consumer-terms) forbid sharing an
  account. A service you run for others uses API keys.
- *Data*: under the Consumer Terms, Anthropic may train on what is sent unless the
  person has opted out in their account settings; API use is under the Commercial
  Terms instead.

**Practical costs:** each call starts a program (a few seconds), there is no
temperature, output-length or image input, and it fails on a machine where Claude
Code is not installed and signed in to a subscription.

## Tool calling & the "pick a model for this call" flow

`chat` is the normalized, optionally tool-using turn. You write one shape;
each adapter maps it into that provider's native mechanism (OpenAI `tool_calls`,
Anthropic `tool_use`/`tool_result`, Gemini `functionCall`/`functionResponse`) and
normalizes the reply (`text`, `tool_calls`, `stop_reason`, `usage`).

The full flow you'd build a UI/config around — *declare what the call needs →
list models that can serve it → user picks one → run it*:

```python
from inferenceswitch import Client, Capability, Tool, user

client = Client()

# 1. Which models can serve a tool-using call?
choices = client.models_for(Capability.TOOL_CALLING)
#    -> [ModelChoice("anthropic/claude-opus-4-8"), ..., ModelChoice("groq"), ...]
#    Curated models come back as routable `provider/model` ids. Providers with no
#    curated catalog (Groq, Ollama, LM Studio, your own entries) appear as a bare
#    provider name with `.needs_model` — they qualify, you supply the model.

# 2. User selects one — from a dropdown, .env, hard-coded, wherever.
chosen = pick_one(choices)                              # your UI / config
if chosen.needs_model:                                  # bare provider picked
    chosen = f"{chosen.provider}/{ask_for_model_name()}"

# 3. Run it. No provider switch/case — the adapter for `chosen` handles it.
weather = Tool("get_weather", "Current weather for a city",
               {"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]})

resp = client.chat(model=chosen, messages=[user("Weather in Paris?")], tools=[weather])
for call in resp.tool_calls:      # normalized across providers
    ...                           # execute call.name(call.input), then send results back
```

Or let the library drive the whole loop — you supply `{tool_name: fn}`:

```python
def get_weather(inp): return f"{inp['city']}: 20C, clear"

final = client.run_tools(
    model=chosen,
    messages=[user("Weather in Paris?")],
    tools=[weather],
    handlers={"get_weather": get_weather},
)
print(final.text)
```

To end the loop on a "decision" tool, trace each call, and get the history
and total usage back:

```python
run = client.run_tools(
    model=chosen,
    messages=history,
    tools=[weather, decide],
    handlers={"get_weather": get_weather, "decide": record_decision},
    terminal_tools={"decide"},          # or stop_when=lambda call, output: ...
    on_tool_call=lambda call, result, seconds: trace.append((call.name, seconds)),
    return_run=True,
)
run.stopped_by      # the `decide` call, or None if the model finished itself
run.messages        # full history; append a user turn to continue
run.usage           # summed over every model call
```

`cache=` takes a handle from `create_cache` (its prefix then supplies the
system prompt and tools) and is forwarded to every round.

Passing `tools` to a provider without `Capability.TOOL_CALLING` raises
`UnsupportedCapabilityError` — it fails loudly instead of silently dropping tools.

## Images

An `Image` is a content part of a user message: the bytes (or a base64
string) and the media type. PNG and JPEG are read by every provider with
`Capability.VISION`; GIF and WebP are accepted too, but xAI takes neither and
Gemini no GIF.

```python
from inferenceswitch import Client, Image, user

photo = Image.from_file("exercise.jpg")       # or Image(data, "image/jpeg")

resp = client.chat(model="claude-sonnet-5",
                   messages=[user("Transcribe this exercise.", images=[photo])])

text = client.generate_text(model="grok-4.6", prompt="Transcribe it.",
                            images=[photo])
data = client.generate_structured_json(model="gemini-3.8-flash", schema=SCHEMA,
                                       prompt="Transcribe it.", images=[photo])
```

`run_tools` takes the same messages. Each adapter sends the provider's own
part:

| Provider | What is sent |
|---|---|
| Anthropic | `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` |
| OpenAI-compatible (OpenAI, xAI, Mistral, ...) | `{"type": "image_url", "image_url": {"url": "data:<type>;base64,..."}}` in a content-part array |
| Gemini | `{"inline_data": {"mime_type": ..., "data": <bytes>}}` |

On the structured calls and `generate_text`, the images go in the user turn
after `cache_prefix` and before `prompt`, so a cached prefix is read back for
the next image. An image sent to a model without `Capability.VISION` (by its
provider or its model card) raises `UnsupportedCapabilityError` before any
request; so does an image outside a user message. Size limits are the
provider's (Anthropic: 5 MB per image), and a too-large image surfaces the
provider's own 400.

## Reasoning effort (one level, three native knobs)

Pass a normalized `effort` to `chat` and each provider maps it to its own
mechanism — Anthropic adaptive thinking + `output_config.effort`, OpenAI
`reasoning_effort`, Gemini thinking-token budget. No provider switch/case:

```python
from inferenceswitch import Client, Effort, Capability, user

client = Client()

# Discover which models let you control effort, then run with it:
for model in client.models_for(Capability.REASONING_EFFORT):
    if model.needs_model:      # a provider with no curated catalog — name a model
        continue               # yourself, or skip it as here
    resp = client.chat(model=model, messages=[user("Prove ...")], effort=Effort.HIGH)
```

`Effort` is `NONE | LOW | MEDIUM | HIGH | MAX`. `NONE` disables reasoning where
the provider allows it; `MAX` maps to each provider's ceiling (Anthropic `max`,
Gemini dynamic budget, OpenAI `high`). Requesting `effort` from a provider
without `Capability.REASONING_EFFORT` (Groq, Mistral, DeepSeek, locals) raises
`UnsupportedCapabilityError`. The local providers do not declare it; a model card
can, for a model seen to honour it (`google/gemma-4-e2b` on LM Studio does). DeepSeek reasoning is reached by selecting the
`deepseek-reasoner` *model*, not an effort level, so it isn't an effort knob.

> Effort support is per-**model** for some providers (e.g. Anthropic Haiku 4.5
> doesn't take it). The capability is modeled at the provider level; a request
> with `effort` on a model that lacks it surfaces that provider's own 400.

## Streaming thinking while a call runs

Thinking normally arrives with the finished reply. To show it as it is
produced, pass `on_stream`. It is called with a `StreamDelta` for each piece
of thinking (`kind="thinking"`) or answer text (`kind="text"`) while the
reply streams:

```python
from inferenceswitch import Client, Effort, user

so_far = []

def on_stream(delta):
    if delta.kind == "thinking":
        so_far.append(delta.text)
        show("".join(so_far))         # your UI

resp = client.chat(model="claude-opus-4-8", messages=[user("Prove ...")],
                   effort=Effort.HIGH, on_stream=on_stream)
```

It works the same on `generate_text`, `generate_structured` /
`generate_structured_json` (where the text is the JSON as it is written) and
`run_tools`, which passes it to every model call. In `run_tools`, each call's
deltas arrive before its `on_response`, so start "thinking so far" afresh
after each `on_response`. The call returns exactly what it would without
the callback. An exception from the callback propagates and ends the call.

| Provider | Thinking streamed | How |
|---|---|---|
| `anthropic` | yes, when thinking is on (`effort`) | `thinking_delta` events; with `on_stream`, inferenceswitch asks for `display: "summarized"`, since some models omit thinking by default |
| `gemini` | yes | `include_thoughts` thought summaries |
| `deepseek` | yes, on `deepseek-reasoner` | `delta.reasoning_content` |
| `groq`, `ollama`, `lmstudio`, `llamacpp` | where the server and model report it | `delta.reasoning` or `delta.reasoning_content` |
| `openai`, `mistral` | no, text only | Chat Completions streams no reasoning |

`Capability.STREAMED_THINKING` marks the providers that stream thinking. A
provider or model that shows no thinking sends no thinking deltas. That is
never an error. Tool-call arguments are not streamed.

## Output caps (Anthropic and Gemini)

Anthropic requires `max_tokens` on every request, so inferenceswitch has to choose one
when you don't. It sends **that model's own maximum** — 128000 on Sonnet/Opus,
64000 on Haiku 4.5 — rather than a single conservative number: output is billed
per token *generated*, not per token requested, so a lower default only buys you
silent truncation (`StopReason.MAX_TOKENS`) on long answers.

Three levels of control, narrowest first:

```python
from inferenceswitch import CLAUDE_MAX_OUTPUT_TOKENS, claude_max_output_tokens

# 1. Per call — wins over everything, and is never clamped to the model max.
client.chat(model="claude-opus-4-8", messages=[...], max_tokens=4000)

# 2. Process-wide — the table is the control surface. Lower a row for a house
#    ceiling, or add one for a model inferenceswitch doesn't know yet.
CLAUDE_MAX_OUTPUT_TOKENS["claude-opus-4-8"] = 32_000
CLAUDE_MAX_OUTPUT_TOKENS["claude-newthing-9"] = 128_000

# 3. Read it — what would this model default to?
claude_max_output_tokens("claude-haiku-4-5-20251001")   # 64000
```

Dated snapshots and provider-prefixed IDs (`anthropic.claude-opus-4-8`) resolve
to their base model's ceiling. A model matching no row falls back to 64000 — the
smallest ceiling in the current Claude line, and the largest value that is safe
to send blind; older models cap lower, so add a row before using one.

> Because the default is this large, the Anthropic adapter **streams** every
> request: the SDK refuses a non-streaming call whose `max_tokens` could outrun
> its 10-minute timeout. `get_final_message()` returns the same object, so this
> is invisible to callers.

**Gemini works the same way**, through `GEMINI_MAX_OUTPUT_TOKENS`,
`gemini_max_output_tokens()` and the same three levels of control. Gemini treats
`max_output_tokens` as *optional*, but omitting it is not the safe-looking thing
it appears to be: it hands the ceiling to an undocumented provider default that
can move under you, and leaves the same call returning far less from Gemini than
from Claude. The whole current line — Gemini 3.x and 2.5, pro/flash/flash-lite —
caps at 65536, so that is both every row in the table and the unknown-model
fallback. Retired pre-2.5 models capped at 8192; add an explicit row if you are
pinned to one.

```python
from inferenceswitch import GEMINI_MAX_OUTPUT_TOKENS, gemini_max_output_tokens

gemini_max_output_tokens("gemini-3-flash-preview")   # 65536
GEMINI_MAX_OUTPUT_TOKENS["gemini-3.8-flash"] = 16_000
```

When a Gemini response *is* cut at the cap, `generate_structured_json` raises
`StructuredOutputError` saying so — naming the ceiling in effect, the model's
maximum, and the prompt size — instead of letting `json.loads` blame the schema
with a character offset into a document that was simply unfinished.
`generate_text` returns the partial string (truncated prose is still usable);
`chat` reports `StopReason.MAX_TOKENS` on the response.

The remaining providers treat `max_tokens` as optional — inferenceswitch omits it when
you don't pass one, leaving each provider on its own default.

## Capability introspection (for model-specific workflows)

Each provider declares a feature set (`Capability` tokens) describing what it can
do — tool calling, vision, explicit prompt caching, reasoning effort, batch, etc.
Discover and gate on them so model-specific code fails loudly instead of 400-ing
deep in an SDK:

```python
from inferenceswitch import Client, Capability

client = Client()

if client.supports(Capability.EXPLICIT_PROMPT_CACHING, model="claude-opus-4-8"):
    ...  # this model takes inline cache breakpoints (see Prompt caching below)

# Or assert — raises UnsupportedCapabilityError with the list of what IS supported:
client.require(Capability.VISION, provider="gemini")

client.capabilities("anthropic").features   # the full frozenset
```

A feature flag means *the provider* supports it, independent of whether
inferenceswitch wraps it with a first-class method yet. For anything not yet wrapped,
use the **escape hatch** — the native SDK client, with routing and keys still
handled here:

```python
raw = client.raw_client(model="claude-opus-4-8")   # an anthropic.Anthropic()
raw.messages.create(..., extra_headers={...})       # provider-specific call
```

> Feature sets are populated **fail-closed**: a token is present only where
> support is reliable across the provider, so `require()` never green-lights a
> request that would error. (E.g. Anthropic omits `SAMPLING_PARAMS` because newer
> models reject `temperature` — support there is per-model, not per-provider.)

## Model cards and choosing a model by rung

Capabilities above describe a *provider*. **Model cards** describe a *model*:
a vendor-neutral **rung** (`nano` / `small` / `mid` / `large` / `frontier`),
how reliably it returns schema-valid JSON (`reliable` /
`best_effort` / `none`), its context window, list price per million tokens,
per-model capability overrides, and for open-weight models the family,
parameter count and quantization. They ship as a versioned data file
([`inferenceswitch/model_cards.json`](inferenceswitch/model_cards.json)); the
placement rubric and field reference are in
[`docs/model-cards.md`](docs/model-cards.md).

### What is supported, and what is equivalent

A rung is a **capability level**: a tool built for `mid` should get roughly the
same results from any provider's `mid` model. Read a column across providers to
see the equivalent choices; a model served by several providers is in each row.
`*` marks a model Epoch has not scored yet, whose rung comes from an estimate or
the Artificial Analysis index instead. Best first within a cell.

<!-- model-table:start -->
| Provider | nano | small | mid | large | frontier |
|---|---|---|---|---|---|
| Anthropic | – | `claude-haiku-4-5` | `claude-haiku-5-5`<br>`claude-opus-4-8`<br>`claude-sonnet-5`<br>`claude-sonnet-4-6` | `claude-fable-5-1`<br>`claude-sonnet-5-5`<br>`claude-opus-5`<br>`claude-fable-5` | `claude-opus-5-5` |
| Google Gemini | – | `gemini-3.5-flash-lite`<br>`gemini-3.1-flash-lite` | `gemini-3.8-flash`<br>`gemini-3.5-flash`<br>`gemini-3.6-flash`<br>`gemini-3-flash` | `gemini-3.1-pro-preview`\* | – |
| OpenAI | `gpt-4o-mini` | `gpt-5.6-luna`<br>`gpt-5.4-mini`<br>`gpt-5.4-nano`<br>`gpt-4.1`<br>`gpt-4.1-mini` | `gpt-5.6-terra`<br>`gpt-5.4`<br>`gpt-6-luna` | `gpt-6.1-sol`<br>`gpt-6-sol`<br>`gpt-5.6-sol` | `gpt-6-astra` |
| Mistral | `ministral-3-3b`\* | `mistral-medium-3-5`<br>`mistral-small-4`\*<br>`mistral-large-3`\*<br>`ministral-3-14b`\*<br>`ministral-3-8b`\* | `mistral-large-4` | – | – |
| DeepSeek | – | `deepseek-v4-pro` | `deepseek-flash`\* | – | – |
| xAI | – | – | `grok-4.6`<br>`grok-4.20-non-reasoning`\* | – | – |
| Groq | – | `qwen3.8-27b`<br>`gpt-oss-120b`<br>`gpt-oss-20b` | – | – | – |
| OpenRouter | – | `hy3`\*<br>`nemotron-3.5-super-vl`\*<br>`muse-glimmer-30b`\*<br>`qwen3.6-27b`<br>`step-3.7-flash`\*<br>`gemma-4-31b`<br>`qwen3.6-35b-a3b`<br>`gemma-4-26b-a4b`<br>`qwen3.5-9b`<br>`nemotron-3.5-lightning`\*<br>`granite-4.2-8b`\*<br>`qwen3-30b-a3b` | `mimo-v2.6-pro`\*<br>`kimi-k3.1-pro`<br>`deepseek-v4.1-flash-1017`<br>`minimax-m3.1-flash`\*<br>`qwen3.8-2.4t-a95b`\*<br>`inkling-2-small`\*<br>`qwen3.8-flash`\*<br>`glm-5.3`<br>`deepseek-v4.1-flash`<br>`mimo-v2.6-flash`\*<br>`glm-5.3-flash`<br>`hy4`\* | – | – |
| Ollama (local) | `qwen3-4b`\*<br>`llama3.3-70b`<br>`llama3.1-8b` | `gpt-oss-120b`<br>`qwen3-32b`<br>`gpt-oss-20b`<br>`qwen3-30b-a3b`<br>`qwen3-8b` | – | – | – |
| LM Studio (local) | `gemma-4-e4b`\*<br>`gemma-4-e2b`\*<br>`qwen3-4b`\*<br>`llama3.3-70b`<br>`llama3.1-8b` | `gemma-4-12b-qat`\*<br>`gpt-oss-120b`<br>`qwen3-32b`<br>`gpt-oss-20b`<br>`qwen3-30b-a3b`<br>`qwen3-8b` | – | – | – |
<!-- model-table:end -->

### How a model gets its rung

A rung is a **fixed threshold on a measured score**, not a vendor's tier name, so
an established tool is never made stricter by a new generation of models: the
thresholds are frozen and models move across them as they are re-scored. Each
card records the benchmarks it was placed on, and is graded on the lower of up to
three views:

1. **[Epoch AI's Capabilities Index](https://epoch.ai/benchmarks/eci)** (ECI): 50+
   benchmarks of very different difficulty stitched onto one scale, with a 95%
   interval, so a model that tops one benchmark still gets a fair score on a harder one.
2. **An estimated ECI**, for a model Epoch has not scored yet: its other published
   benchmarks (GPQA, HLE, IFBench, tool use, long context and so on) mapped onto the
   ECI scale from the models that have both, using only those that are neither at
   their floor nor their ceiling. Its leave-one-out error is about 4 ECI points, so
   its band is wide and a card inside it is not moved.
3. **[Artificial Analysis's Intelligence Index](https://artificialanalysis.ai)**,
   which covers the newest models first but leans to agentic work.

The chart shows the evidence for every card, in its rung's band on each scale; the
way a rung is decided is written up in [`docs/model-cards.md`](docs/model-cards.md).
A weekly job refreshes the scores and redraws this chart and the table above.

![Every model card, grouped by rung, on the Epoch Capabilities Index and the Artificial Analysis index](docs/model-cards-chart.svg)

Ask for a rung, the hard requirements and a preference, and get back whichever
*available* model fits, with the reason:

```python
from inferenceswitch import Client

client = Client()
choice = client.select_model(
    "mid",                          # this rung or above (allow_higher=False for exact)
    needs=["tool_calling"],         # Capability tokens or their string values
    structured_output="reliable",   # grade floor: reliable > best_effort > none
    min_context=32_000,
    prefer="local",                 # "local" | "cheapest" (default) | "fastest" | "newest"
)
choice.model        # e.g. "gemini/gemini-3.6-flash" — pass straight to chat(model=...)
choice.reason       # why it won, and what came second
choice.to_dict()    # JSON-able record for a run log: request, candidates, exclusions
print(choice.explain())
```

- **Availability.** A hosted provider counts when its key resolves (your
  `key_provider`; by default its env var is set). A local server (Ollama,
  LM Studio, llama.cpp) counts when it answers `GET /models` within half a second, and
  then only the models it lists count. Results are cached on the client;
  `refresh=True` checks again, and `client.availability()` shows them.
- **Requirements** exclude; **preference** ranks. `local` puts local models
  first, then the closest rung, then price. `cheapest` ranks by blended price
  (3 x input + output, / 4; local is free), then closest rung. `fastest`
  takes the closest rung, then hosted before local (local speed depends on the
  machine), then the smaller and cheaper model. In both, two hosted models
  on the same price go to the one released later. `newest` takes the closest
  rung, then the latest release date on the card (cards with none last): with
  `providers=["anthropic"]` and `allow_higher=False` it is Anthropic's newest
  model at that rung. `client.cards.newest("mid", "anthropic")` answers the
  same from the cards alone, without checking availability.
- **Nothing fits** raises `NoModelAvailableError`, whose message names the
  unavailable providers, the models that would fit if they were available, and
  the requirements that excluded the rest.
- **Restrict providers** with an allow-list when a reason the ranking can't
  see decides it: credits to use up, a contract, a data agreement.
  `providers=["anthropic"]` keeps only routes on those registry providers.
  They are filtered before ranking, so the reason and candidates still explain
  the choice among them. The other routes appear among the candidates as
  `excluded: restricted to anthropic`, and their providers are not checked for
  availability. `to_dict()` records the list under `request.providers`. When
  nothing fits, the message leads with the restriction ("No available anthropic
  model fits rung mid or above; …"). A name not in the registry raises
  `ValueError`. Without `providers`, every provider is considered, as before.
- **Cards override provider capabilities per model.** `supports`, `require`
  and `capabilities` given a `model=` apply its card, and `chat` gates on them:
  `client.supports(Capability.SAMPLING_PARAMS, model="claude-haiku-4-5")` is
  `True` though the Anthropic provider default is `False`. Models without a
  card get the provider default.

The cards are a starting guess about equivalence, not evidence. Your own task
evals decide whether a substitute works, and pinning a model by id always
bypasses selection.

Add or override cards with a file in the same format, or in code:

```python
from inferenceswitch import Client, ModelCards, default_cards

cards = default_cards().merged(ModelCards.load("my_cards.json"))  # same id replaces
client = Client(cards=cards)

# Tests, or environments that must not probe: declare availability instead.
client = Client(availability={"anthropic": True, "ollama": ["qwen3:8b"]})
```

## Prompt caching

Two *different* contracts, kept as separate capabilities because they have
different mechanisms and different providers:

- **`EXPLICIT_PROMPT_CACHING`** — inline, caller-placed cache breakpoints. You
  mark a content block or tool with `cache=True`; the adapter emits Anthropic
  `cache_control`. Only **Anthropic** advertises this (its native mechanism).
- **`IMPLICIT_PROMPT_CACHING`** — automatic prefix caching you don't control.
  **OpenAI, DeepSeek, Gemini** do it server-side; there's nothing to place, and
  the savings show up as `response.usage.cache_read_tokens` (decoded for every
  provider). A workflow that *wants* the guarantee can filter on it.
- **`REUSABLE_PROMPT_CACHE`** — the **portable** create-once / reference-many
  surface: `create_cache(...) -> handle`, then `chat(cache=handle)`. Backed by
  **Gemini** `CachedContent` (a server resource) *and* **Anthropic** (a
  client-side handle that replays the prefix with a `cache_control` breakpoint) —
  so the same caller code caches on either provider. The caller holds the handle,
  so reuse and its cost stay explicit.

There are two layers. The **portable** one — write it once, run it on Anthropic
*or* Gemini, no branching:

```python
from inferenceswitch import Client, Message, Text

client = Client()

def answer(model, questions):                 # model picked from a dropdown / .env
    handle = client.create_cache(              # Gemini: server resource; Anthropic: replay handle
        model=model,
        system=big_system_prompt,
        messages=[Message("user", [Text(reference_doc)])],
        ttl=3600,                              # seconds (exact on Gemini; ~5 min on Anthropic today)
    )
    try:
        # Only the dynamic tail goes here — the cached prefix owns system + tools.
        return [client.chat(model=model, cache=handle, messages=[Message("user", [Text(q)])]).text
                for q in questions]
    finally:
        client.delete_cache(handle)            # frees the Gemini resource; no-op for a replay handle

answer("claude-opus-4-8", qs)     # ✓
answer("gemini-3.6-flash", qs)    # ✓ — identical code
```

`create_cache`/`chat(cache=)` on a provider without `REUSABLE_PROMPT_CACHE`
raises `UnsupportedCapabilityError`; a handle is not portable across providers
(passing one to a different route raises).

And the **low-level, Anthropic-specific** one — `EXPLICIT_PROMPT_CACHING` —
inline breakpoints for arbitrary placement when you want direct control:

```python
resp = client.chat(
    model="claude-opus-4-8",
    messages=[Message("user", [Text(long_context, cache=True), Text(question)])],
)
```

The marker **is** the declaration: its presence derives an
`EXPLICIT_PROMPT_CACHING` requirement, so `models_for(Capability.EXPLICIT_PROMPT_CACHING)`
lists only Anthropic models and routing a `cache=True` request elsewhere raises
rather than silently dropping the breakpoint.

> **Why not one inline flag for everything?** We *don't* fake Gemini's handle
> behind `cache=True`: Gemini's cache pays off only by deliberately reusing a
> named resource, so a stateless per-request marker would create a billable
> resource and never reuse it — forcing it would bury per-process billable state
> in the library. The unification runs the *other* direction (an Anthropic
> handle that replays inline), where the hidden part is free and stateless. Two
> seams stay visible on purpose: cache **minimums** (Anthropic ~1024 tokens,
> silently skipped below; Gemini ~32k, which *raises*) and **TTL granularity**
> (exact seconds on Gemini; 5-min ephemeral on Anthropic today).

**Structured calls** take a `cache_prefix`: static text sent before `prompt`,
in the same user turn. On Anthropic it gets a `cache_control` breakpoint, which
also caches the system prompt and the schema above it. On other providers it is
sent first, so implicit caching (Gemini, OpenAI, DeepSeek) can match it. Unlike
a `cache=True` marker it is a hint and never raises, because the model sees the
same text either way:

```python
result = client.generate_structured(
    model=model, schema=schema, system=system,
    cache_prefix=book_scope + run_context,   # the same on every call
    prompt=change_request,                   # what varies
)
result.usage.cache_write_tokens, result.usage.cache_read_tokens
```

See [`examples/prompt_caching.py`](examples/prompt_caching.py) for one runnable
example per mechanism.

## Architecture

- **Capability model** (`capabilities.py`) — adapters declare their *structured-
  output mechanism* and *schema dialect*. The thick call dispatches on these,
  never on provider name. Adding another OpenAI clone is a registry row.
- **Static registry** (`registry.py`) — providers are data, not plugins. Nothing
  is loaded dynamically, but you can hand the client your own registry — see
  [Adding a provider](#adding-a-provider).
- **Adapters** (`adapters/`) — one `OpenAICompatibleAdapter` for all OpenAI-shaped
  providers; native `AnthropicAdapter` and `GeminiAdapter` where the wire format
  genuinely differs. SDKs are imported lazily.
- **Model cards** (`cards.py`, `model_cards.json`, `selection.py`) — per-model
  data parsed from a JSON file (no code is loaded), and resolution from (rung,
  requirements, preference) to an available model.
- **Client** (`client.py`) — resolution + key resolution + adapter caching +
  the uniform `generate_structured` / `generate_structured_json` /
  `generate_text` calls.

### Adding a provider

The built-in provider set is not a closed list. `Client` takes a `registry`,
so you can add a provider — a self-hosted server, a regional or national API, a
gateway, another OpenAI clone — **without forking inferenceswitch**. A provider is a
`ProviderSpec` value; adding one is writing that value, not writing code.

```python
from inferenceswitch import (
    Client, ProviderSpec, Capabilities, Capability,
    SchemaDialect, StructuredMode, default_registry,
)
from inferenceswitch.registry import KIND_OPENAI

registry = default_registry()          # start from the built-ins ...
registry.add(                          # ... and add your own
    ProviderSpec(
        name="mylab",
        kind=KIND_OPENAI,              # drives the OpenAI-compatible adapter
        base_url="https://llm.mylab.example/v1",
        api_key_env="MYLAB_API_KEY",
        capabilities=Capabilities(
            structured_output=StructuredMode.RESPONSE_FORMAT_JSON_SCHEMA,
            schema_dialect=SchemaDialect.OPENAI,
            features=frozenset({
                Capability.MULTI_TURN, Capability.SYSTEM_PROMPT,
                Capability.TOOL_CALLING, Capability.STRICT_SCHEMA_OUTPUT,
            }),
            config={"openai_strict": False},
        ),
        model_prefixes=("mylab-",),          # bare `mylab-*` routes here
        known_models=("mylab-7b-instruct",), # catalog for models_for()
    )
)

client = Client(registry=registry)
client.generate_text(model="mylab-7b-instruct", prompt="...")
```

Your provider is now a first-class citizen: it routes by prefix, by
`mylab/<model>`, and by bare known-model name; it appears in `models_for()` and
`providers_for()` alongside the built-ins; and `supports()` / `require()` gate on
the features you declared. Pass `Registry([...])` instead of `default_registry()`
to ship a *restricted* set — e.g. locals only, for an offline or
data-residency-constrained deployment.

Filling in the spec:

| Field | What to put |
|---|---|
| `kind` | `KIND_OPENAI` for anything OpenAI-shaped. `KIND_ANTHROPIC` / `KIND_GEMINI` only for those wire formats — a new *format* needs a new adapter, which is the one case that isn't just data. |
| `base_url` | Required for OpenAI-compatible providers. Optional for the native ones, where `None` means the official address. Every adapter passes it to its SDK, so an SDK's own base-URL environment variable never applies. |
| `api_key_env` | Env var to read. `None` + `is_local=True` for keyless local servers. Or skip env vars entirely with `key_provider=` (below). |
| `capabilities` | Declare **fail-closed**: list a feature only where it reliably works, since `require()` trusts this. Local/uncertain servers want `StructuredMode.JSON_OBJECT_BEST_EFFORT`. |
| `model_prefixes` | Leave empty when your model names collide with another host's (as Groq's do) — callers then select you explicitly. |
| `known_models` | Optional. With a catalog you contribute one routable `provider/model` option per model; without one you still appear in `models_for()` as a bare provider whose `needs_model` is True. |

The registry is only consulted at resolution time, so a spec that's wrong is a
loud `ProviderResolutionError` or a provider-side 400 — never a silent
misroute.

### Bring-your-own-key (per-user)

The library does **not** store or encrypt keys. By default it reads each
provider's env var. For per-user BYOK, pass a `key_provider` (or a per-call
`api_key`) that returns the decrypted plaintext key:

```python
def key_provider(spec):
    return decrypt_for_current_user(spec.name)   # your storage/crypto

client = Client(key_provider=key_provider)
```

### Through a gateway (keys kept out of the process)

A deployment that must not give its provider keys to the code it runs (a
container per person, say) runs a **gateway**. The gateway holds the keys,
accepts calls made with a token, puts the real key in and forwards each call to
the provider unchanged. The client is given the gateway, not the keys:

```python
from inferenceswitch import Client, Gateway

client = Client(gateway=Gateway(url="http://gateway:8001/relay", token=token))
client.generate_text(model="gemini/gemini-3.8-flash", prompt="...")
```

Every hosted provider's calls then go to `<url>/<provider>` plus the path of the
provider's own address, the same way for every adapter:

| Provider | Goes to |
|---|---|
| `anthropic` | `http://gateway:8001/relay/anthropic/v1/messages` |
| `gemini` | `http://gateway:8001/relay/gemini/v1…/models/<model>:generateContent` |
| `openai` | `http://gateway:8001/relay/openai/v1/chat/completions` |
| `mistral`, `deepseek`, … | `http://gateway:8001/relay/<provider>/v1/…` (the registry's path) |

So a gateway strips `/<provider>` and forwards the rest to that provider's own
host. The token goes where that provider's SDK puts its key (`x-api-key` or
`Authorization: Bearer` for Anthropic, depending on the SDK version;
`x-goog-api-key` for Gemini; `Authorization: Bearer` for the rest), and the
request and reply are the provider's own.

- **A routed provider's key is never looked up.** `key_provider` isn't called and
  its environment variable isn't read, so no real key goes to the gateway.
- **A person's own key** (a per-call `api_key=`) goes to the gateway as it came
  only if the deployment allows it: `Gateway(..., own_keys=True)`. Otherwise
  such a call raises `GatewayKeyError` before anything is sent.
- **`providers={"gemini", ...}`** routes only those providers; the rest go
  direct. Local servers (`ollama`, `lmstudio`, `llamacpp`) are never routed.
- **Only the code that builds the `Client` sets a gateway.** Model strings,
  per-call arguments and environment variables can't set or change one.
- A routed provider counts as available to `select_model` (the gateway holds its
  key) unless you pass your own `availability=`.

The decision and the options it was chosen from are in
[#50](https://github.com/IDEMSInternational/inferenceswitch/issues/50).

## Why not just use the OpenAI format for everything?

For plain chat you can — that's why the OpenAI-compatible base adapter carries
six providers. But structured output is where the wire formats diverge
irreconcilably: Gemini rejects `additionalProperties` (so dict fields are
rewritten to key/value arrays and back), Anthropic constrains JSON through
`output_config.format` and accepts only closed, non-recursive objects without
numeric or length constraints, and each accepts a different schema dialect. A shim that "speaks OpenAI" to Gemini or
Anthropic drops schema enforcement, prompt caching, and thinking controls. The
native adapters exist to preserve exactly those.

## Development

```
pip install -e ".[dev]"
pytest            # resolution + schema tests run offline (no SDKs/network)
```
