"""llama.cpp's ``llama-server`` is sent the schema to enforce, and shown it too (#58)."""
import json

import pytest

from inferenceswitch import default_registry
from inferenceswitch.adapters.openai_compat import OpenAICompatibleAdapter

SCHEMA = {
    "type": "object",
    "properties": {"colour": {"type": "string", "description": "As a hex code."}},
    "required": ["colour"],
}


class _Sent(Exception):
    def __init__(self, request):
        self.request = request


def _request(provider: str) -> dict:
    """The request ``generate_structured`` would send to ``provider``."""
    spec = default_registry().get(provider)
    adapter = OpenAICompatibleAdapter(spec, "local", base_url="http://127.0.0.1:9/v1")

    def capture(on_stream, **kwargs):
        raise _Sent(kwargs)

    adapter._create = capture
    with pytest.raises(_Sent) as sent:
        adapter.generate_structured(model="m", prompt="Name a colour.", schema=SCHEMA)
    return sent.value.request


def test_llamacpp_sends_the_schema_to_be_enforced():
    request = _request("llamacpp")
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "generate_json", "schema": SCHEMA},
    }


def test_llamacpp_still_gives_the_schema_in_the_prompt():
    """The same prompt as best-effort mode: the grammar carries no descriptions."""
    prompt = _request("llamacpp")["messages"][-1]["content"]
    assert prompt.startswith("Name a colour.")
    assert prompt.endswith(json.dumps(SCHEMA))
    assert prompt == _request("ollama")["messages"][-1]["content"]


@pytest.mark.parametrize("provider", ["ollama", "lmstudio"])
def test_other_local_servers_are_unchanged(provider):
    assert _request(provider)["response_format"] == {"type": "json_object"}


def test_hosted_json_schema_providers_get_no_schema_in_the_prompt():
    assert _request("groq")["messages"][-1]["content"] == "Name a colour."
