import pytest

from hadith_rag.embedder import LocalE5SmallEmbedder
from hadith_rag.reranker import LocalMiniLMReranker


def test_local_e5_uses_query_and_passage_prefixes():
    embedder = object.__new__(LocalE5SmallEmbedder)
    calls = []
    embedder._encode = lambda texts, prefix: calls.append((texts, prefix)) or []

    embedder.encode_queries(["بحث"])
    embedder.encode_documents(["حديث"])

    assert calls == [(["بحث"], "query: "), (["حديث"], "passage: ")]


class FakeLogits:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def test_local_reranker_converts_binary_logits_to_positive_probability():
    scores = LocalMiniLMReranker._scores_from_logits(
        FakeLogits([[0.0, 0.0], [0.0, 2.0]])
    )

    assert scores == pytest.approx([0.5, 0.880797])


def test_local_reranker_rejects_unexpected_number_of_labels():
    with pytest.raises(RuntimeError, match="expected one or two"):
        LocalMiniLMReranker._scores_from_logits(FakeLogits([[0.0, 1.0, 2.0]]))
