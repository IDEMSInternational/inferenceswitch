"""A stand-in for the ``claude`` CLI, for tests of the claude-code provider (#61).

Run as ``python fake_claude.py -p ...``. What it does is chosen by
``FAKE_CLAUDE`` (structured, text, limit, crash, tools); it records its argv,
stdin, environment and system prompt to the JSON file named by ``FAKE_CLAUDE_LOG``.
In ``tools`` it acts as Claude Code's MCP client: it reads ``--mcp-config``,
initializes, lists the tools, and makes the calls in ``FAKE_CLAUDE_CALLS``.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def arg(name: str) -> str | None:
    argv = sys.argv
    return argv[argv.index(name) + 1] if name in argv else None


def post(server: dict, message: dict, token: str | None = None) -> dict | None:
    headers = dict(server.get("headers") or {})
    if token is not None:
        headers["Authorization"] = token
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(server["url"], json.dumps(message).encode(), headers, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        body = r.read()
        return json.loads(body) if body else None


def usage(n: int) -> dict:
    return {"input_tokens": n, "output_tokens": n + 1, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0}


def main() -> int:
    scenario = os.environ.get("FAKE_CLAUDE", "text")
    stdin = sys.stdin.read()
    system_file = arg("--system-prompt-file")
    log = {
        "argv": sys.argv[1:],
        "stdin": stdin,
        "env": sorted(os.environ),
        "system": open(system_file, encoding="utf-8").read() if system_file else None,
        "cwd_files": os.listdir("."),
    }
    if path := os.environ.get("FAKE_CLAUDE_LOG"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(log, f)

    emit({"type": "system", "subtype": "init", "apiKeySource": "none", "session_id": "s"})
    if scenario == "crash":
        sys.stderr.write("something broke\n")
        return 1
    if scenario == "limit":
        emit({"type": "rate_limit_event", "rate_limit_info": {
            "status": "rejected", "rateLimitType": "five_hour", "resetsAt": 1234}})
        emit({"type": "result", "subtype": "success", "is_error": True, "result": "limit"})
        return 1
    if scenario == "structured":
        value = json.loads(os.environ.get("FAKE_CLAUDE_VALUE", '{"label": "neutral"}'))
        emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
              "structured_output": value, "usage": usage(3), "total_cost_usd": 0.001})
        return 0
    if scenario == "text":
        if "--include-partial-messages" in sys.argv:
            for piece in ("Hel", "lo"):
                emit({"type": "stream_event", "event": {
                    "type": "content_block_delta", "delta": {"type": "text_delta", "text": piece}}})
        emit({"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": "Hello"}],
                                               "usage": usage(2)}})
        emit({"type": "result", "subtype": "success", "is_error": False, "result": "Hello",
              "stop_reason": "end_turn", "usage": usage(2)})
        return 0
    if scenario == "tools":
        config = json.load(open(arg("--mcp-config"), encoding="utf-8"))
        server = config["mcpServers"]["inferenceswitch"]
        log["denied"] = None
        try:
            post(server, {"jsonrpc": "2.0", "id": 0, "method": "ping"}, token="Bearer wrong")
        except urllib.error.HTTPError as e:
            log["denied"] = e.code
        init = post(server, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                             "params": {"protocolVersion": "2025-06-18"}})
        post(server, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = post(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        log["init"] = init["result"]
        log["tools"] = [t["name"] for t in listed["result"]["tools"]]
        if path := os.environ.get("FAKE_CLAUDE_LOG"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(log, f)
        calls = json.loads(os.environ.get("FAKE_CLAUDE_CALLS", "[]"))
        for n, (name, arguments) in enumerate(calls):
            tid = f"toolu_{n}"
            emit({"type": "assistant", "message": {"id": f"m{n}", "content": [
                {"type": "text", "text": f"step {n}"},
                {"type": "tool_use", "id": tid, "name": f"mcp__inferenceswitch__{name}",
                 "input": arguments}], "usage": usage(n), "stop_reason": "tool_use"}})
            reply = post(server, {"jsonrpc": "2.0", "id": 10 + n, "method": "tools/call",
                                  "params": {"name": name, "arguments": arguments}})
            result = reply["result"]
            emit({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid,
                 "content": result["content"], "is_error": result["isError"]}]}})
            time.sleep(0.05)
        emit({"type": "assistant", "message": {"id": "last", "content": [
            {"type": "text", "text": "done"}], "usage": usage(9), "stop_reason": "end_turn"}})
        emit({"type": "result", "subtype": "success", "is_error": False, "result": "done",
              "usage": usage(99)})
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
