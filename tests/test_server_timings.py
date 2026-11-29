"""A local model server's own prompt and generation time, on ``Response.usage``.

Offline. Each test serves a reply from ``tests/replies`` (see its README for where
each came from) on a local port and calls it through the real OpenAI SDK, streamed
and not, so what is read is what the SDK hands over from the wire.
"""
from __future__ import annotations

import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from inferenceswitch import StopReason, Usage, user
from inferenceswitch.adapters.openai_compat import OpenAICompatibleAdapter
from inferenceswitch.client import LOCAL_PLACEHOLDER_KEY
from inferenceswitch.registry import default_registry

pytest.importorskip("openai")

REPLIES = Path(__file__).parent / "replies"


@pytest.fixture
def serve():
    """``serve(name)``: the address of a server that answers every POST with that reply
    (or with ``body``, sent as a stream)."""
    servers: list[ThreadingHTTPServer] = []

    def start(name: str = ".sse", body: bytes | None = None) -> str:
        body = (REPLIES / name).read_bytes() if body is None else body
        kind = "text/event-stream" if name.endswith(".sse") else "application/json"

        class Reply(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - the handler's own name
                self.rfile.read(int(self.headers.get("content-length", 0)))
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Reply)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}/v1"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _call(provider: str, address: str, *, stream: bool) -> Usage:
    spec = default_registry().get(provider)
    if provider == "ollama":  # stands in for a llama-server the registry does not name
        spec = replace(spec, name="llamacpp")
    adapter = OpenAICompatibleAdapter(spec, LOCAL_PLACEHOLDER_KEY, base_url=address)
    on_stream = (lambda delta: None) if stream else None
    return adapter.chat(model="m", messages=[user("Say hi in three words.")], on_stream=on_stream).usage


@pytest.mark.parametrize("stream, reply", [(False, "llamacpp.json"), (True, "llamacpp_stream.sse")])
def test_llamacpp_timings(serve, stream, reply):
    usage = _call("ollama", serve(reply), stream=stream)
    assert usage.prompt_seconds == pytest.approx(0.084312)
    assert usage.generation_seconds == pytest.approx(0.15125)
    # the token counts are read as before: the prompt's cached tokens apart
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (18, 4, 6)


def test_llamacpp_streamed_timings_without_usage(serve):
    """Without ``include_usage`` llama.cpp sends no usage chunk: its timings ride on the
    finish chunk, and are kept though the token counts are not reported."""
    chunks = (REPLIES / "llamacpp_stream.sse").read_text().split("\n\n")
    finish, usage_chunk = chunks[3], chunks[4]
    timings = usage_chunk[usage_chunk.index(',"timings"') :]  # to the chunk's closing brace
    chunks[3:5] = [finish[:-1] + timings]
    usage = _call("ollama", serve(body="\n\n".join(chunks).encode()), stream=True)
    assert (usage.prompt_seconds, usage.generation_seconds) == pytest.approx((0.084312, 0.15125))
    assert usage.input_tokens is None


def test_lmstudio_native_endpoint_timings(serve):
    """LM Studio's ``/api/v0`` endpoint reports ``stats`` (in seconds) on a reply."""
    usage = _call("lmstudio", serve("lmstudio_api_v0.json"), stream=False)
    assert usage.prompt_seconds == pytest.approx(0.112869)
    assert usage.generation_seconds == pytest.approx(0.310421)
    assert (usage.input_tokens, usage.output_tokens) == (15, 4)


@pytest.mark.parametrize(
    "stream, reply",
    [
        (False, "lmstudio_v1.json"),  # stats: {}
        (True, "lmstudio_v1_stream.sse"),
        (True, "lmstudio_api_v0_stream.sse"),  # /api/v0 streams no stats either
    ],
)
def test_no_timings_where_the_server_reports_none(serve, stream, reply):
    usage = _call("lmstudio", serve(reply), stream=stream)
    assert (usage.prompt_seconds, usage.generation_seconds) == (None, None)
    assert (usage.input_tokens, usage.output_tokens) == (15, 4)


def test_timings_sum_like_the_token_counts():
    a = Usage(input_tokens=10, prompt_seconds=0.5, generation_seconds=1.25)
    b = Usage(input_tokens=5, prompt_seconds=0.25)
    total = a + b
    assert (total.prompt_seconds, total.generation_seconds) == (0.75, 1.25)
    assert (Usage() + Usage()).prompt_seconds is None


def test_llamacpp_streamed_timings_on_a_reply_cut_by_max_tokens(serve):
    """A streamed reply cut at ``max_tokens`` returns (#54), and keeps its timings."""
    body = (REPLIES / "llamacpp_stream.sse").read_text().replace(
        '"finish_reason":"stop"', '"finish_reason":"length"'
    )
    adapter = OpenAICompatibleAdapter(
        replace(default_registry().get("ollama"), name="llamacpp"),
        LOCAL_PLACEHOLDER_KEY,
        base_url=serve(body=body.encode()),
    )
    resp = adapter.chat(model="m", messages=[user("hi")], on_stream=lambda delta: None)
    assert resp.stop_reason is StopReason.MAX_TOKENS
    assert (resp.usage.prompt_seconds, resp.usage.generation_seconds) == pytest.approx((0.084312, 0.15125))
