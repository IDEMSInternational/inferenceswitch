"""Request formats for local OpenAI-compatible servers (#25, #58)."""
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


@pytest.mark.parametrize("provider", ["llamacpp", "lmstudio"])
def test_local_json_schema_servers_get_the_original_schema(provider):
    request = _request(provider)
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "generate_json", "schema": SCHEMA},
    }


@pytest.mark.parametrize("provider", ["llamacpp", "lmstudio"])
def test_local_json_schema_servers_keep_field_descriptions_in_the_prompt(provider):
    prompt = _request(provider)["messages"][-1]["content"]
    assert prompt.startswith("Name a colour.")
    assert prompt.endswith(json.dumps(SCHEMA))
    assert prompt == _request("ollama")["messages"][-1]["content"]


def test_ollama_keeps_json_object():
    assert _request("ollama")["response_format"] == {"type": "json_object"}


def test_hosted_json_schema_providers_get_no_schema_in_the_prompt():
    assert _request("groq")["messages"][-1]["content"] == "Name a colour."
