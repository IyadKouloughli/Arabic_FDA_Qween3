import json

import pytest

from hadith_rag.embedder import GeminiEmbedder


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_gemini_embedder_batches_and_returns_dense_vectors(monkeypatch):
    requests = []

    def fake_urlopen(req, timeout):
        requests.append((req, timeout))
        body = json.loads(req.data.decode("utf-8"))
        vectors = [
            {"values": [float(index), 0.5]}
            for index, _ in enumerate(body["requests"])
        ]
        return FakeResponse({"embeddings": vectors})

    monkeypatch.setattr("hadith_rag.embedder.urlopen", fake_urlopen)
    embedder = GeminiEmbedder(
        "test-key",
        dimensions=2,
        batch_size=2,
        timeout=13,
    )

    vectors = embedder.encode(["one", "two", "three"])

    assert len(vectors) == 3
    assert vectors[0] == {"dense": [0.0, 0.5]}
    assert len(requests) == 2
    assert requests[0][0].get_header("X-goog-api-key") == "test-key"
    assert requests[0][1] == 13
    first_body = json.loads(requests[0][0].data.decode("utf-8"))
    assert len(first_body["requests"]) == 2
    assert first_body["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"


def test_gemini_embedder_rejects_mismatched_response(monkeypatch):
    monkeypatch.setattr(
        "hadith_rag.embedder.urlopen",
        lambda *_args, **_kwargs: FakeResponse({"embeddings": []}),
    )
    embedder = GeminiEmbedder("test-key", dimensions=2)

    with pytest.raises(RuntimeError, match="expected 1"):
        embedder.encode(["one"])


def test_gemini_embedding_2_uses_model_specific_document_format(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse({"embeddings": [{"values": [0.1, 0.2]}]})

    monkeypatch.setattr("hadith_rag.embedder.urlopen", fake_urlopen)
    embedder = GeminiEmbedder(
        "test-key",
        model_name="gemini-embedding-2",
        dimensions=2,
    )

    embedder.encode(["باب الإيمان الحديث"])

    item = seen["body"]["requests"][0]
    assert "gemini-embedding-2" in seen["url"]
    assert item["content"]["parts"][0]["text"] == (
        "title: none | text: باب الإيمان الحديث"
    )
    assert "taskType" not in item


def test_gemini_embedder_rejects_missing_api_key():
    with pytest.raises(ValueError, match="API key"):
        GeminiEmbedder("")


def test_gemini_embedder_empty_input_does_not_call_api(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("API should not be called for empty input")

    monkeypatch.setattr("hadith_rag.embedder.urlopen", fail_if_called)

    assert GeminiEmbedder("test-key").encode([]) == []
