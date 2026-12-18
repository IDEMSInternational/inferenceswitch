"""The claude-code provider (#61), against a stand-in CLI (tests/fake_claude.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from inferenceswitch import (
    CLAUDE_CODE,
    Capability,
    Client,
    InferenceSwitchError,
    Message,
    StructuredOutputError,
    Tool,
    UnsupportedCapabilityError,
    UsageLimitError,
    default_registry,
    with_claude_code,
)
from inferenceswitch.adapters import claude_code as cc

FAKE = str(Path(__file__).with_name("fake_claude.py"))
SCHEMA = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Point the provider at the stand-in; return a reader for what it recorded."""
    log = tmp_path / "log.json"
    monkeypatch.setattr(cc, "find_claude", lambda: [sys.executable, FAKE])
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))

    def read() -> dict:
        return json.loads(log.read_text(encoding="utf-8"))

    return read


@pytest.fixture
def client() -> Client:
    return Client(registry=with_claude_code())


def test_not_in_the_default_registry():
    assert "claude-code" not in default_registry()
    assert "claude-code" in with_claude_code()
    client = Client()
    assert all(not c.startswith("claude-code") for c in client.models_for())
    assert "claude-code" not in client.providers_for(Capability.SYSTEM_PROMPT)


def test_never_through_a_gateway():
    assert CLAUDE_CODE.is_local


def test_structured_runs_the_cli_without_the_persons_setup(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "structured")
    result = client.generate_structured(
        provider="claude-code", model="haiku", schema=SCHEMA, prompt="Classify this.",
        system="You classify.")
    assert result.value == {"label": "neutral"}
    assert result.usage.input_tokens == 3 and result.usage.output_tokens == 4
    assert result.raw.billed_to == "subscription"
    assert result.raw.cost_usd == 0.001
    seen = fake()
    argv = seen["argv"]
    assert argv[argv.index("--model") + 1] == "haiku"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert json.loads(argv[argv.index("--json-schema") + 1]) == SCHEMA
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert seen["stdin"] == "Classify this."
    assert seen["system"] == "You classify."
    assert seen["cwd_files"] == []  # an empty folder: no CLAUDE.md to read


def test_a_value_off_the_schema_is_refused(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "structured")
    monkeypatch.setenv("FAKE_CLAUDE_VALUE", '{"other": 1}')
    with pytest.raises(StructuredOutputError):
        client.generate_structured(provider="claude-code", model="haiku", schema=SCHEMA, prompt="x")


def test_api_keys_and_a_parent_sessions_variables_are_not_passed_on(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "text")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SDK_HAS_HOST_AUTH_REFRESH", "1")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "from-setup-token")
    client.generate_text(provider="claude-code", model="haiku", prompt="hi")
    env = set(fake()["env"])
    assert not env & {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDECODE",
                      "CLAUDE_CODE_SDK_HAS_HOST_AUTH_REFRESH"}
    assert "CLAUDE_CODE_OAUTH_TOKEN" in env


def test_a_default_system_prompt_replaces_claude_codes_own(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "text")
    client.generate_text(provider="claude-code", model="haiku", prompt="hi")
    assert fake()["system"] == cc.DEFAULT_SYSTEM


def test_chat_writes_the_conversation_into_the_prompt_and_streams(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "text")
    deltas = []
    reply = client.chat(
        provider="claude-code", model="sonnet",
        messages=[Message("system", "Be brief."), Message("user", "I am Ada."),
                  Message("assistant", "Hello Ada."), Message("user", "Who am I?")],
        on_stream=deltas.append)
    assert reply.text == "Hello"
    assert [d.text for d in deltas] == ["Hel", "lo"]
    seen = fake()
    assert seen["system"] == "Be brief."
    assert "[assistant]\nHello Ada." in seen["stdin"] and seen["stdin"].rstrip().endswith("reply.")


def test_chat_with_tools_is_unsupported(client):
    tool = Tool("t", "A tool.", {"type": "object", "properties": {}})
    with pytest.raises(UnsupportedCapabilityError):
        client.chat(provider="claude-code", model="haiku", messages=[Message("user", "x")],
                    tools=[tool])


def test_the_usage_window_has_its_own_error(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "limit")
    with pytest.raises(UsageLimitError, match="five_hour"):
        client.generate_text(provider="claude-code", model="haiku", prompt="x")


def test_a_run_with_no_result_says_what_it_wrote(fake, client, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE", "crash")
    with pytest.raises(InferenceSwitchError, match="something broke"):
        client.generate_text(provider="claude-code", model="haiku", prompt="x")


TOOLS = [
    Tool("read", "Read a note.", {"type": "object", "properties": {"name": {"type": "string"}}}),
    Tool("answer", "Answer.", {"type": "object", "properties": {"text": {"type": "string"}}}),
]


def _calls(monkeypatch, *calls):
    monkeypatch.setenv("FAKE_CLAUDE", "tools")
    monkeypatch.setenv("FAKE_CLAUDE_CALLS", json.dumps(list(calls)))


def test_run_tools_calls_back_into_the_handlers(fake, client, monkeypatch):
    _calls(monkeypatch, ["read", {"name": "a"}], ["nope", {}], ["read", {"name": "b"}])
    seen_calls = []
    run = client.run_tools(
        provider="claude-code", model="haiku", messages=[Message("user", "Go.")], tools=TOOLS,
        handlers={"read": lambda i: f"note {i['name']}", "answer": lambda i: i["text"]},
        on_tool_call=lambda call, result, s: seen_calls.append((call.id, call.name, result.content)),
        return_run=True)
    assert seen_calls == [("toolu_0", "read", "note a"),
                          ("toolu_1", "nope", "No handler for tool 'nope'."),
                          ("toolu_2", "read", "note b")]
    assert run.response.text == "done" and run.stopped_by is None
    assert run.turns == 4
    assert run.usage.input_tokens == 0 + 1 + 2 + 9  # each model call's own, summed
    roles = [m.role for m in run.messages]
    assert roles == ["user", "assistant", "user", "assistant", "user", "assistant", "user", "assistant"]
    seen = fake()
    assert seen["tools"] == ["read", "answer"]
    assert seen["denied"] == 401  # a request without the run's token is refused
    argv = seen["argv"]
    assert argv[argv.index("--allowedTools") + 1] == "mcp__inferenceswitch"
    assert argv[argv.index("--tools") + 1] == ""


def test_run_tools_stops_at_a_terminal_tool(fake, client, monkeypatch):
    _calls(monkeypatch, ["read", {"name": "a"}], ["answer", {"text": "a"}], ["read", {"name": "z"}])
    responses = []
    run = client.run_tools(
        provider="claude-code", model="haiku", messages=[Message("user", "Go.")], tools=TOOLS,
        handlers={"read": lambda i: "x", "answer": lambda i: i["text"]},
        terminal_tools=["answer"], on_response=lambda r, s: responses.append(r), return_run=True)
    assert run.stopped_by.name == "answer" and run.stopped_by.id == "toolu_1"
    assert run.turns == 2
    assert run.response.tool_calls[0].name == "answer"
    assert run.messages[-1].role == "user"  # ends with the stopping round's results
    assert all(r.tool_calls[0].input != {"name": "z"} for r in responses)


def test_a_hooks_exception_ends_the_loop(fake, client, monkeypatch):
    _calls(monkeypatch, ["read", {"name": "a"}], ["read", {"name": "b"}])

    def boom(call, result, seconds):
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        client.run_tools(provider="claude-code", model="haiku", messages=[Message("user", "Go.")],
                         tools=TOOLS, handlers={"read": lambda i: "x"}, on_tool_call=boom)


def test_availability_without_claude_code(monkeypatch):
    def missing():
        raise cc.MissingDependencyError("no")

    monkeypatch.setattr(cc, "find_claude", missing)
    client = Client(registry=with_claude_code())
    [found] = client.availability(["claude-code"])
    assert not found.available and "not installed" in found.detail
