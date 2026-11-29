# Recorded replies

Raw HTTP bodies from local model servers, replayed by `tests/test_server_timings.py`
through the real OpenAI SDK.

| File | Server, endpoint | How it was made |
|---|---|---|
| `lmstudio_v1.json` | LM Studio, `POST /v1/chat/completions` | Recorded 2026-11-28, `google/gemma-4-e2b` (Q4_K_M, llama.cpp vulkan runtime 2.83.0), `reasoning_effort: "none"` |
| `lmstudio_v1_stream.sse` | the same, `stream: true`, `include_usage` | Recorded, as above |
| `lmstudio_api_v0.json` | LM Studio, `POST /api/v0/chat/completions` | Recorded, as above |
| `lmstudio_api_v0_stream.sse` | the same, `stream: true`, `include_usage` | Recorded, as above |
| `llamacpp.json` | llama.cpp `llama-server`, `POST /v1/chat/completions` | Written to the shape of `tools/server` at ggml-org/llama.cpp@918fe46 (`to_json_oaicompat_chat`, `server_slot_stats::to_json`); no `llama-server` was at hand to record one |
| `llamacpp_stream.sse` | the same, `stream: true`, `include_usage` | As above (`to_json_oaicompat_chat_stream`: `timings` on the last chunk) |

