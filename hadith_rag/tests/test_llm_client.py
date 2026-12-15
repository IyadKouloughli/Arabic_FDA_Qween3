import sys
from types import ModuleType

from hadith_rag.llm_client import OpenAICompatibleClient


def test_openai_client_retries_temporary_provider_failures(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    openai_module = ModuleType("openai")
    openai_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    OpenAICompatibleClient(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )

    assert captured["max_retries"] == 5
