import json
from argparse import Namespace

from hadith_rag.data import grade_category
from hadith_rag.store_sqlite import SQLiteStore
from scripts import build_gemini_index


def _database(path):
    with SQLiteStore(path) as sqlite:
        sqlite.rebuild(
            [
                {
                    "Book": "Sahih al-Bukhari",
                    "Chapter_Number": 1,
                    "Chapter_Title_Arabic": "باب الإيمان",
                    "Arabic_Text": "إنما الأعمال بالنيات",
                    "Grade": "Sahih",
                    "Reference": "",
                    "In-book reference": "",
                },
                {
                    "Book": "Sahih al-Bukhari",
                    "Chapter_Number": 1,
                    "Chapter_Title_Arabic": "باب الإيمان",
                    "Arabic_Text": "بني الإسلام على خمس",
                    "Grade": "Sahih",
                    "Reference": "",
                    "In-book reference": "",
                },
            ],
            grade_category,
        )
        sqlite.set_metadata("source_signature", "fixture")


def test_gemini_index_build_is_resumable_and_uses_dense_only_qdrant(
    tmp_path, monkeypatch
):
    class FakeEmbedder:
        def __init__(self, **kwargs):
            assert kwargs["model_name"] == "gemini-embedding-001"

        def encode(self, texts):
            return [{"dense": [1.0] + [0.0] * 767} for _ in texts]

    monkeypatch.setattr(build_gemini_index, "GeminiEmbedder", FakeEmbedder)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    database = tmp_path / "hadith.db"
    qdrant_path = tmp_path / "qdrant_gemini"
    checkpoint = tmp_path / "checkpoint.json"
    _database(database)
    args = Namespace(
        database=database,
        qdrant=qdrant_path,
        checkpoint=checkpoint,
        batch_size=2,
    )

    build_gemini_index.build(args)
    build_gemini_index.build(args)

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert state["next_hadith_offset"] == 2
    assert state["next_chapter_offset"] == 1


def test_gemini_index_refuses_to_target_bge_path(tmp_path):
    settings = build_gemini_index.load_settings()
    bge_path = build_gemini_index.project_path(settings["paths"]["qdrant"])
    args = Namespace(
        database=tmp_path / "missing.db",
        qdrant=bge_path,
        checkpoint=tmp_path / "checkpoint.json",
        batch_size=2,
    )

    try:
        build_gemini_index.build(args)
    except ValueError as exc:
        assert "Refusing to overwrite the BGE Qdrant index" in str(exc)
    else:
        raise AssertionError("Expected the existing BGE index to be protected")
