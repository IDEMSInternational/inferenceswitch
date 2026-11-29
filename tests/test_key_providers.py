from inferenceswitch import default_registry


def test_keyed_providers_have_a_label_and_env_var():
    keyed = default_registry().key_providers()
    assert [s.name for s in keyed][:3] == ["anthropic", "gemini", "openai"]
    assert all(s.api_key_env and s.title for s in keyed)
    assert all(s.takes_key for s in keyed)


def test_local_servers_take_no_key():
    reg = default_registry()
    assert not reg["ollama"].takes_key
    assert "ollama" not in [s.name for s in reg.key_providers()]
    assert reg["ollama"].title == "ollama"


def test_llamacpp_is_a_local_openai_compatible_server():
    """llama.cpp's own ``llama-server``, at its default port, takes no key (#56)."""
    spec = default_registry()["llamacpp"]
    assert spec.is_local and not spec.takes_key
    assert spec.kind == "openai"
    assert spec.base_url == "http://localhost:8080/v1"
    assert spec.sdk.extra == "openai"
