# Recorded replies

Raw HTTP bodies from local model servers, replayed by `tests/test_server_timings.py`
through the real OpenAI SDK.

| File | Server, endpoint | How it was made |
|---|---|---|
| `lmstudio_v1.json` | LM Studio, `POST /v1/chat/completions` | Recorded 2026-11-28, `google/gemma-4-e2b` (Q4_K_M, llama.cpp vulkan runtime 2.83.0), `reasoning_effort: "none"` |
| `lmstudio_v1_stream.sse` | the same, `stream: true`, `include_usage` | Recorded, as above |
| `lmstudio_api_v0.json` | LM Studio, `POST /api/v0/chat/completions` | Recorded, as above |
| `lmstudio_api_v0_stream.sse` | the same, `stream: true`, `include_usage` | Recorded, as above |
| `llamacpp.json` | llama.cpp `llama-server`, `POST /v1/chat/completions` | Recorded 2026-11-29 (#56) from the `llama-server.exe` in LM Studio's runtime folder (vulkan runtime 2.83.0, llama.cpp commit 33aeb17), router mode with a presets file: `gemma-4-E2B-it-Q4_K_M.gguf`, `reasoning = off`, `max_tokens: 32`. The second of two identical calls, so 10 of the 15 prompt tokens came from the cache (`cache_n`) |
| `llamacpp_stream.sse` | the same, `stream: true`, `include_usage` | Recorded, as above: `timings` on the last chunk. The `__lmstudio` field there is LM Studio's addition to its build of `llama-server`, kept as sent |
