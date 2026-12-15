import json
from argparse import Namespace

from hadith_rag.data import grade_category
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore
from scripts import build_local_e5_index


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


def test_local_e5_index_build_is_resumable_and_dense_only(tmp_path, monkeypatch):
    class FakeEmbedder:
        dimensions = 384

        def __init__(self, **kwargs):
            assert kwargs["max_length"] == 256

        def encode_documents(self, texts):
            return [{"dense": [1.0] + [0.0] * 383} for _ in texts]

    monkeypatch.setattr(build_local_e5_index, "LocalE5SmallEmbedder", FakeEmbedder)
    database = tmp_path / "hadith.db"
    qdrant_path = tmp_path / "qdrant_local"
    checkpoint = tmp_path / "checkpoint.json"
    _database(database)
    args = Namespace(
        database=database,
        qdrant=qdrant_path,
        checkpoint=checkpoint,
        batch_size=2,
        device="cpu",
    )

    build_local_e5_index.build(args)
    build_local_e5_index.build(args)

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert state["next_hadith_offset"] == 2
    assert state["next_chapter_offset"] == 1
    qdrant = QdrantStore(qdrant_path, dimensions=384, sparse=False)
    try:
        assert qdrant.count("hadith") == 2
        assert {
            record_id
            for record_id, _score in qdrant.search_dense(
                [1.0] + [0.0] * 383,
                limit=2,
            )
        } == {1, 2}
    finally:
        qdrant.close()


def test_local_e5_index_refuses_to_target_bge_path(tmp_path):
    settings = build_local_e5_index.load_settings()
    bge_path = build_local_e5_index.project_path(settings["paths"]["qdrant"])
    args = Namespace(
        database=tmp_path / "missing.db",
        qdrant=bge_path,
        checkpoint=tmp_path / "checkpoint.json",
        batch_size=2,
        device="cpu",
    )

    try:
        build_local_e5_index.build(args)
    except ValueError as exc:
        assert "Refusing to overwrite the BGE or Gemini" in str(exc)
    else:
        raise AssertionError("Expected the existing BGE index to be protected")
