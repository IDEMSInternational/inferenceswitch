"""The ``claude-code`` provider: calls run by the installed Claude Code CLI, on the
signed-in person's own Claude subscription (#61).

Nothing here talks to Anthropic. Each call starts the person's unmodified ``claude``
program (``claude -p``) in an empty temporary folder and reads its ``stream-json``
output. Claude Code signs itself in; this module never sees, reads or stores the
login. It only removes from the child's environment what would make it bill an API
account instead (``ANTHROPIC_API_KEY`` and the like) or think it is a parent Claude
Code session's child.

* ``generate_structured``: ``--json-schema``, with no tools (``--tools ""``).
* ``generate_text`` and ``chat`` without tools: the conversation is written into
  the prompt, which goes on stdin (a command line is too short for a long one).
* ``run_tools``: Claude Code runs the loop itself. The caller's tools are served to
  it by an MCP server on 127.0.0.1 that only this call knows the token for
  (:class:`_ToolServer`), so each call comes back to the caller's handler.
  ``chat`` *with* tools cannot be done: the CLI always runs a tool it is given,
  even at ``--max-turns 1``, so a single turn's tool call is never handed back.

The person's own CLAUDE.md, settings, plugins and MCP servers are left out
(``--setting-sources ""``, ``--strict-mcp-config``, an empty folder), and nothing
is saved as a session (``--no-session-persistence``).

Not in :func:`~inferenceswitch.default_registry`: a program adds it on purpose with
:func:`~inferenceswitch.with_claude_code`, so model selection never picks it. See
the README's *Your own Claude subscription* for what Anthropic's terms allow.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..errors import (
    InferenceSwitchError,
    MissingDependencyError,
    StructuredOutputError,
    UnsupportedCapabilityError,
    UsageLimitError,
)
from ..messages import (
    CacheHandle,
    Effort,
    Image,
    Message,
    Response,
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
)
from ..schema import schema_errors
from .base import Adapter, split_system

WINDOWS = os.name == "nt"

#: What would make the CLI bill an API account instead of the person's
#: subscription, without a word: it prefers an API key to its claude.ai login.
API_ACCOUNT = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
#: ``CLAUDE*`` variables kept: a long-lived login from ``claude setup-token``, and
#: another configuration folder. Every other ``CLAUDE*`` variable is a parent Claude
#: Code session's, or a cloud provider's (``CLAUDE_CODE_USE_BEDROCK`` and the like).
KEEP = frozenset({"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"})

#: The MCP server name the caller's tools are served under; Claude Code calls
#: them ``mcp__<SERVER>__<tool>``.
SERVER = "inferenceswitch"
PREFIX = f"mcp__{SERVER}__"

#: Used when the caller gives no system prompt. Without one, ``--system-prompt``
#: would be left off and Claude Code's own (a coding agent's) would apply.
DEFAULT_SYSTEM = "You are a helpful assistant."

_EFFORT = {
    Effort.NONE: "low",  # the CLI has no "off"
    Effort.LOW: "low",
    Effort.MEDIUM: "medium",
    Effort.HIGH: "high",
    Effort.MAX: "max",
}


def clean_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """``environ`` (default: this process's) without API-key variables and
    without the ``CLAUDE*`` variables a parent Claude Code session sets for its
    children (with those, a session started from inside another fails with
    "OAuth session expired"), keeping :data:`KEEP`."""
    environ = dict(os.environ if environ is None else environ)
    return {
        k: v
        for k, v in environ.items()
        if k in KEEP or not (k.startswith("CLAUDE") or k in API_ACCOUNT)
    }


def find_claude() -> str:
    """The ``claude`` program on PATH, or :class:`MissingDependencyError`."""
    exe = shutil.which("claude")
    if not exe:
        raise MissingDependencyError(
            "The claude-code provider runs Claude Code, which is not on PATH. "
            "Install it (https://claude.com/claude-code) and sign in with `claude`."
        )
    return exe


def billed_to(init: dict | None) -> str:
    """Who pays for a call, from its ``init`` event: ``"subscription"`` when it
    used no API key."""
    source = (init or {}).get("apiKeySource")
    return "subscription" if source in (None, "none") else f"API key ({source})"


@dataclass
class CliRun:
    """One ``claude -p`` run: every event, the ``init`` and ``result`` events, and
    the exit code. ``raw`` on a result is this, so a caller can read the
    notional cost (``result["total_cost_usd"]``) and :attr:`billed_to`."""

    events: list[dict] = field(default_factory=list)
    init: dict | None = None
    result: dict | None = None
    exit_code: int | None = None

    @property
    def billed_to(self) -> str:
        return billed_to(self.init)

    @property
    def cost_usd(self) -> float | None:
        """What the CLI says the run would have cost at API prices. On a
        subscription nothing is charged per call: it is notional."""
        return (self.result or {}).get("total_cost_usd")


def _usage(raw: dict | None) -> Usage:
    raw = raw or {}
    details = raw.get("output_tokens_details") or {}
    return Usage(
        input_tokens=raw.get("input_tokens"),
        output_tokens=raw.get("output_tokens"),
        cache_read_tokens=raw.get("cache_read_input_tokens"),
        cache_write_tokens=raw.get("cache_creation_input_tokens"),
        reasoning_tokens=details.get("thinking_tokens"),
    )


def _stop_reason(value: str | None) -> StopReason:
    try:
        return StopReason(value) if value else StopReason.END_TURN
    except ValueError:
        return StopReason.OTHER


def _limit(events: list[dict]) -> str | None:
    """What the plan's usage window said, if a ``rate_limit_event`` refused."""
    for e in events:
        if e.get("type") == "rate_limit_event":
            info = e.get("rate_limit_info") or {}
            if info.get("status") not in (None, "allowed", "allowed_warning"):
                kind = info.get("rateLimitType", "usage")
                return f"{kind} window {info.get('status')}, resets at {info.get('resetsAt')}"
    return None


def render(messages: list[Message]) -> str:
    """A conversation as one prompt: a lone user message as itself; more, as a
    transcript ending with an instruction to answer the last user turn."""
    rest = [m for m in messages if m.role != "system"]
    if len(rest) == 1 and rest[0].role == "user":
        return _text(rest[0])
    lines = ["The conversation so far:", ""]
    for m in rest:
        lines += [f"[{m.role}]", _text(m), ""]
    lines.append("Reply as the assistant to the last user turn. Give only the reply.")
    return "\n".join(lines)


def _text(message: Message) -> str:
    out: list[str] = []
    for part in message.parts():
        if isinstance(part, Text):
            out.append(part.text)
        elif isinstance(part, ToolUse):
            out.append(f"(called tool {part.name} with {json.dumps(part.input)})")
        elif isinstance(part, ToolResult):
            tag = "tool error" if part.is_error else "tool result"
            out.append(f"({tag}{f' from {part.name}' if part.name else ''}: {part.content})")
        elif isinstance(part, Image):
            raise UnsupportedCapabilityError("The claude-code provider takes no images.")
    return "\n".join(out)


class ClaudeCodeAdapter(Adapter):
    """Drives the ``claude`` CLI. ``raw_client`` is the path of the program."""

    def _build_client(self, api_key: str) -> Any:
        return None  # found when first needed, so a registry entry costs nothing

    @property
    def raw_client(self) -> Any:
        if self._client is None:
            self._client = find_claude()
        return self._client

    # ── running the CLI ────────────────────────────────────────────────────────

    def _args(self, model: str, effort: Effort | None, stream: bool) -> list[str]:
        exe = self.raw_client  # a path, or (for tests) a command as a list
        args = [
            *(exe if isinstance(exe, (list, tuple)) else [exe]), "-p",
            "--output-format", "stream-json", "--verbose",
            "--model", model,
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
        ]
        if effort is not None:
            args += ["--effort", _EFFORT[effort]]
        if stream:
            args.append("--include-partial-messages")
        return args

    def _run(
        self,
        args: list[str],
        prompt: str,
        system: str | None,
        *,
        on_event: Callable[[dict], None] | None = None,
        on_stream: StreamCallback | None = None,
        cwd: str | None = None,
    ) -> CliRun:
        """Run ``args`` with ``prompt`` on stdin and ``system`` from a file (a
        command line is too short for a long one); each event to ``on_event``, text
        and thinking deltas to ``on_stream``. Raises what the run ended with."""
        run = CliRun()
        with tempfile.TemporaryDirectory(prefix="inferenceswitch-cc-") as empty, \
                tempfile.TemporaryDirectory(prefix="inferenceswitch-sys-") as files:
            prompt_file = Path(files) / "system.txt"
            prompt_file.write_text(system or DEFAULT_SYSTEM, encoding="utf-8")
            proc = subprocess.Popen(
                [*args, "--system-prompt-file", str(prompt_file)],
                cwd=cwd or empty,
                env=clean_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
            )
            self._proc = proc
            errors: list[bytes] = []
            drain = threading.Thread(target=lambda: errors.append(proc.stderr.read()), daemon=True)
            drain.start()
            try:
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()
                for raw in proc.stdout:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    run.events.append(event)
                    kind = event.get("type")
                    if kind == "system" and event.get("subtype") == "init":
                        run.init = event
                    elif kind == "result":
                        run.result = event
                    elif kind == "stream_event" and on_stream is not None:
                        _delta(event, on_stream)
                    if on_event is not None:
                        on_event(event)
            except BaseException:
                _stop(proc)
                raise
            finally:
                run.exit_code = proc.wait()
                drain.join(5)
                self._proc = None
        self._check(run, b"".join(errors).decode("utf-8", "replace"))
        return run

    def _check(self, run: CliRun, stderr: str) -> None:
        if limit := _limit(run.events):
            raise UsageLimitError(f"Claude subscription usage limit: {limit}.")
        r = run.result
        if r is None:
            tail = stderr.strip()[-500:] or f"exit code {run.exit_code}"
            raise InferenceSwitchError(f"claude ended without a result: {tail}")
        if r.get("subtype") == "error_max_turns":
            raise InferenceSwitchError(f"claude stopped at its turn limit ({r.get('num_turns')}).")
        if r.get("is_error"):
            raise InferenceSwitchError(f"claude: {str(r.get('result') or r.get('subtype'))[:500]}")

    # ── the adapter contract ───────────────────────────────────────────────────

    def generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        schema: dict,
        system: str | None = None,
        tool_name: str = "generate_json",
        temperature: float | None = 0.1,
        max_tokens: int | None = None,
        cache_prefix: str | None = None,
        on_stream: StreamCallback | None = None,
    ) -> StructuredResult:
        if cache_prefix:
            prompt = f"{cache_prefix}\n\n{prompt}"
        args = self._args(model, None, on_stream is not None)
        args += ["--tools", "", "--json-schema", json.dumps(schema)]
        run = self._run(args, prompt, system, on_stream=on_stream)
        r = run.result or {}
        value = r.get("structured_output")
        context = {"provider": self.spec.name, "model": model, "subtype": r.get("subtype")}
        if value is None:
            raise StructuredOutputError("claude returned no structured output.", context=context)
        if errors := schema_errors(value, schema):
            raise StructuredOutputError(
                f"claude's structured output does not match the schema: {'; '.join(errors[:5])}",
                context=context,
            )
        return StructuredResult(value, _usage(r.get("usage")), StopReason.END_TURN, run)

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.1,
        max_tokens: int | None = None,
        on_stream: StreamCallback | None = None,
    ) -> str:
        args = self._args(model, None, on_stream is not None) + ["--tools", ""]
        run = self._run(args, prompt, system, on_stream=on_stream)
        return str((run.result or {}).get("result") or "")

    def chat(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice = ToolChoice.AUTO,
        force_tool: str | None = None,
        system: str | None = None,
        effort: Effort | None = None,
        cache: CacheHandle | None = None,
        temperature: float | None = 0.1,
        max_tokens: int | None = None,
        on_stream: StreamCallback | None = None,
    ) -> Response:
        if tools or force_tool:
            raise UnsupportedCapabilityError(
                "The claude-code provider can't hand a tool call back: Claude Code runs "
                "every tool itself. Use run_tools, which it runs as one loop."
            )
        system, rest = split_system(messages, system)
        args = self._args(model, effort, on_stream is not None) + ["--tools", ""]
        run = self._run(args, render(rest), system, on_stream=on_stream)
        r = run.result or {}
        return Response(
            text=str(r.get("result") or ""),
            stop_reason=_stop_reason(r.get("stop_reason")),
            usage=_usage(r.get("usage")),
            raw=run,
        )

    def run_tools(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[Tool],
        handlers: dict[str, Callable[[dict], Any]],
        system: str | None = None,
        effort: Effort | None = None,
        max_turns: int = 10,
        terminal_tools: Collection[str] | None = None,
        stop_when: Callable[[ToolCall, Any], bool] | None = None,
        on_response: Callable[[Response, float], None] | None = None,
        on_tool_call: Callable[[ToolCall, ToolResult, float], None] | None = None,
        on_stream: StreamCallback | None = None,
        return_run: bool = False,
    ) -> Response | ToolRun:
        """The whole tool loop, run by Claude Code (see the module docstring).
        Hooks and stop conditions behave as on :meth:`Client.run_tools`; the
        loop is ended by stopping the CLI once a stopping call has run."""
        system, rest = split_system(messages, system)
        loop = _Loop(self, list(messages), handlers, terminal_tools, stop_when,
                     on_response, on_tool_call)
        with _ToolServer(tools, loop.call) as server, tempfile.TemporaryDirectory(
            prefix="inferenceswitch-mcp-"
        ) as folder:
            config = Path(folder) / "mcp.json"
            config.write_text(json.dumps(server.config()), encoding="utf-8")
            args = self._args(model, effort, on_stream is not None)
            args += [
                "--tools", "",
                "--mcp-config", str(config),
                "--allowedTools", f"mcp__{SERVER}",
                "--max-turns", str(max_turns),
            ]
            try:
                run = self._run(args, render(rest), system, on_event=loop.event,
                                on_stream=on_stream)
            except InferenceSwitchError:
                if loop.failure is not None:
                    raise loop.failure from None
                if loop.stopped_by is None:
                    raise
                run = None  # stopped on purpose: no result event
        if loop.failure is not None:
            raise loop.failure
        return loop.finish(run, return_run)

    def verify_key(self) -> tuple[bool, str]:
        """Whether Claude Code is installed and signed in to a subscription. No
        model call, so it costs nothing."""
        return availability()


@dataclass
class _Turn:
    message_id: str
    text: list[str] = field(default_factory=list)
    calls: list[ToolCall] = field(default_factory=list)
    usage: dict | None = None
    stop_reason: str | None = None


class _Loop:
    """What :meth:`ClaudeCodeAdapter.run_tools` sees of a run: the model's turns,
    from the stream, and the tool calls, from the MCP server."""

    def __init__(self, adapter, history, handlers, terminal, stop_when, on_response, on_tool_call):
        self.adapter = adapter
        self.history: list[Message] = history
        self.handlers = handlers
        self.terminal = frozenset(terminal or ())
        self.stop_when = stop_when
        self.on_response = on_response
        self.on_tool_call = on_tool_call
        self.turn: _Turn | None = None
        self.responses: list[Response] = []
        self.started = time.perf_counter()
        self.stopped_by: ToolCall | None = None
        self.stopping_response: Response | None = None
        self.failure: BaseException | None = None
        self.lock = threading.Lock()
        self.pending: dict[str, ToolResult] = {}
        self.ended = False

    # From the stream (the reading thread).
    def event(self, event: dict) -> None:
        if self.ended:
            return  # what the run wrote after the stop is not part of the loop
        kind = event.get("type")
        if kind == "assistant":
            message = event.get("message") or {}
            mid = message.get("id") or ""
            if self.turn is None or self.turn.message_id != mid:
                self._close_turn()
                self.turn = _Turn(mid)
            for block in message.get("content") or []:
                if block.get("type") == "text":
                    self.turn.text.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    name = str(block.get("name", "")).removeprefix(PREFIX)
                    self.turn.calls.append(ToolCall(block.get("id", ""), name, block.get("input") or {}))
            self.turn.usage = message.get("usage") or self.turn.usage
            self.turn.stop_reason = message.get("stop_reason") or self.turn.stop_reason
        elif kind == "user":
            self._close_turn()
            results = []
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_result":
                    results.append(self._result(block))
            if results:
                self.history.append(Message(role="user", content=results))
            if self.stopped_by is not None and not self.ended:
                # The stopping call's round is answered: end the run before the
                # model takes another turn, as Client.run_tools would.
                self.ended = True
                self._end()
        elif kind == "result":
            self._close_turn()

    def _close_turn(self) -> None:
        turn, self.turn = self.turn, None
        if turn is None:
            return
        text = "".join(turn.text)
        response = Response(
            text=text,
            tool_calls=turn.calls,
            stop_reason=StopReason.TOOL_USE if turn.calls else _stop_reason(turn.stop_reason),
            usage=_usage(turn.usage),
        )
        self.responses.append(response)
        parts: list = [ToolUse(c.id, c.name, c.input) for c in turn.calls]
        if text:
            parts.insert(0, Text(text))
        if parts:
            self.history.append(Message(role="assistant", content=parts if turn.calls else text))
        now = time.perf_counter()
        if self.on_response is not None:
            self._guard(self.on_response, response, now - self.started)
        self.started = now
        if self.stopped_by is not None and self.stopping_response is None:
            self.stopping_response = response

    def _result(self, block: dict) -> ToolResult:
        tid = block.get("tool_use_id", "")
        with self.lock:
            known = self.pending.pop(tid, None)
        if known is not None:
            return known
        content = block.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        return ToolResult(tid, str(content or ""), is_error=bool(block.get("is_error")))

    # From the MCP server (its own threads).
    def call(self, name: str, arguments: dict) -> tuple[str, bool]:
        call = self._match(name, arguments)
        handler = self.handlers.get(name)
        if handler is None:
            result = ToolResult(call.id, f"No handler for tool {name!r}.", is_error=True, name=name)
            if self.on_tool_call is not None:
                self._guard(self.on_tool_call, call, result, 0.0)
            return result.content, True
        started = time.perf_counter()
        output: Any = None
        try:
            output = handler(arguments)
            result = ToolResult(call.id, str(output), name=name)
        except Exception as exc:  # noqa: BLE001 - reported back to the model
            result = ToolResult(call.id, f"Tool error: {exc}", is_error=True, name=name)
        with self.lock:
            self.pending[call.id] = result
        if self.on_tool_call is not None:
            self._guard(self.on_tool_call, call, result, time.perf_counter() - started)
        if not result.is_error and self.stopped_by is None:
            stops = name in self.terminal
            if self.stop_when is not None:
                stops = self._guard(self.stop_when, call, output) or stops
            if stops:
                self.stopped_by = call  # the run ends once its result is in the stream
        return result.content, result.is_error

    def _match(self, name: str, arguments: dict) -> ToolCall:
        """The model's call this request answers: the latest unanswered call of
        that tool with those arguments (the server is not told its id)."""
        candidates = [r.tool_calls for r in self.responses]
        if self.turn is not None:
            candidates.append(self.turn.calls)
        with self.lock:
            for calls in reversed(candidates):
                for c in calls:
                    if c.name == name and c.input == arguments and c.id not in self.pending:
                        return c
        return ToolCall(f"call_{secrets.token_hex(6)}", name, arguments)

    def _guard(self, fn, *args):
        try:
            return fn(*args)
        except BaseException as exc:  # a hook's exception ends the loop, as in Client
            if self.failure is None:
                self.failure = exc
            self._end()
            return None

    def _end(self) -> None:
        proc = getattr(self.adapter, "_proc", None)
        if proc is not None:
            _stop(proc)

    def finish(self, run: CliRun | None, return_run: bool) -> Response | ToolRun:
        self._close_turn()
        if self.stopped_by is not None:
            response = self.stopping_response or (self.responses[-1] if self.responses else Response(""))
        else:
            response = self.responses[-1] if self.responses else Response("")
            if run is not None and run.result:
                response.text = str(run.result.get("result") or response.text)
        response.raw = run
        if not return_run:
            return response
        turns = len(self.responses)
        if response in self.responses:
            turns = self.responses.index(response) + 1
        usage = Usage()
        for r in self.responses[:turns]:  # each model call's own, as Client.run_tools sums them
            usage = usage + r.usage
        return ToolRun(response, self.history, usage, turns, self.stopped_by)


def _delta(event: dict, on_stream: StreamCallback) -> None:
    inner = event.get("event") or {}
    if inner.get("type") != "content_block_delta":
        return
    delta = inner.get("delta") or {}
    if delta.get("type") == "text_delta" and delta.get("text"):
        on_stream(StreamDelta("text", delta["text"]))
    elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
        on_stream(StreamDelta("thinking", delta["thinking"]))


def _stop(proc: subprocess.Popen) -> None:
    """End ``proc`` and what it started."""
    if proc.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        proc.kill()


# ── the MCP server for run_tools ──────────────────────────────────────────────


class _QuietServer(ThreadingHTTPServer):
    """Prints nothing: a client that goes away mid-reply (a run being stopped) is
    expected, and this library writes no logs."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass


class _ToolServer:
    """The caller's tools as an MCP server (streamable HTTP, JSON replies) on
    127.0.0.1, for one run. Requests without its random token are refused, so no
    other program on the machine can call the caller's handlers through it."""

    def __init__(self, tools: list[Tool], call: Callable[[str, dict], tuple[str, bool]]):
        self.tools = tools
        self.call = call
        self.token = secrets.token_urlsafe(24)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # no logging: nothing here is printed
                pass

            def do_GET(self):  # no server-to-client stream
                self.send_response(405)
                self.end_headers()

            def do_DELETE(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                if self.headers.get("Authorization") != f"Bearer {server.token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"null")
                except ValueError:
                    self.send_response(400)
                    self.end_headers()
                    return
                batch = body if isinstance(body, list) else [body]
                replies = [r for r in (server.answer(m) for m in batch) if r is not None]
                if not replies:
                    self.send_response(202)
                    self.end_headers()
                    return
                data = json.dumps(replies if isinstance(body, list) else replies[0]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _ToolServer:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/mcp"

    def config(self) -> dict:
        """The ``--mcp-config`` that points Claude Code here."""
        return {"mcpServers": {SERVER: {
            "type": "http",
            "url": self.url,
            "headers": {"Authorization": f"Bearer {self.token}"},
        }}}

    def answer(self, message: Any) -> dict | None:
        """The JSON-RPC reply to one message; ``None`` for a notification."""
        if not isinstance(message, dict) or "id" not in message:
            return None
        mid, method, params = message["id"], message.get("method"), message.get("params") or {}
        if method == "initialize":
            result: dict = {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER, "version": "1"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [
                {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                for t in self.tools
            ]}
        elif method == "tools/call":
            text, is_error = self.call(str(params.get("name", "")), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": text}], "isError": is_error}
        else:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": f"Unknown method {method!r}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}


def availability() -> tuple[bool, str]:
    """Whether Claude Code is installed and signed in to a Claude account here,
    without making a model call."""
    try:
        exe = find_claude()
    except MissingDependencyError:
        return False, "Claude Code is not installed"
    try:
        out = subprocess.run([exe, "auth", "status", "--json"], env=clean_env(),
                             capture_output=True, text=True, encoding="utf-8",
                             timeout=30, stdin=subprocess.DEVNULL)
        status = json.loads(out.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False, "Claude Code did not say whether it is signed in"
    if not status.get("loggedIn"):
        return False, "Claude Code is not signed in"
    method = status.get("authMethod") or "an account"
    if method != "claude.ai":
        return False, f"Claude Code is signed in with {method}, not a Claude subscription"
    return True, "signed in to Claude Code with a Claude subscription"
