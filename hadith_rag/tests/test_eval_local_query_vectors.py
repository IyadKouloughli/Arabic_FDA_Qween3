import pytest

from scripts.run_eval_v2 import _precompute_local_query_vectors


def _sample(query, category="find_hadith", broken=False, expected_ids=None):
    return {
        "category": category,
        "expected": {"hadith_text": query},
        "gold": {
            "broken": broken,
            "expected_ids": [1] if expected_ids is None else expected_ids,
        },
    }


class FakeEmbedder:
    def __init__(self, vector_count=None):
        self.queries = None
        self.vector_count = vector_count

    def encode_queries(self, queries):
        self.queries = queries
        count = len(queries) if self.vector_count is None else self.vector_count
        return [{"dense": [float(index)]} for index in range(count)]


def test_local_eval_embeddings_deduplicate_and_skip_non_retrieval_rows():
    rows = [
        _sample("حديث عن النية"),
        _sample("حديث عن النية"),
        _sample("حديث عن الصيام"),
        _sample("حديث عن الصلاة", category="list_by_chapter"),
        _sample("حديث عن الزكاة", broken=True),
        _sample("   "),
    ]
    embedder = FakeEmbedder()

    vectors = _precompute_local_query_vectors(rows, embedder)

    assert embedder.queries == ["حديث عن الصيام", "حديث عن النية"]
    assert list(vectors) == embedder.queries
    assert len(vectors) == 2


def test_local_eval_embeddings_reject_a_wrong_vector_count():
    embedder = FakeEmbedder(vector_count=0)

    with pytest.raises(RuntimeError, match="unique evaluation queries"):
        _precompute_local_query_vectors([_sample("حديث عن النية")], embedder)
