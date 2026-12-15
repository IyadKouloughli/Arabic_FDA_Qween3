import sqlite3
from pathlib import Path

from hadith_rag.data import grade_category
from hadith_rag.embedder import HashingEmbedder
from hadith_rag.retrieval import RetrievalService, reciprocal_rank_fusion
from hadith_rag.router import RoutedQuery
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore


def _records():
    return [
        {
            "Book": "Sahih al-Bukhari",
            "Chapter_Number": 1,
            "Chapter_Title_Arabic": "باب الإيمان",
            "Arabic_Text": "حَدَّثَنَا عُمَرُ قَالَ إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ",
            "Grade": "Sahih (Darussalam)",
            "Reference": "https://example.test/1",
            "In-book reference": "Book 1, Hadith 1",
        },
        {
            "Book": "Sahih Muslim",
            "Chapter_Number": 1,
            "Chapter_Title_Arabic": "باب الإيمان",
            "Arabic_Text": "قَالَ رَسُولُ اللَّهِ الإِسْلَامُ بُنِيَ عَلَى خَمْسٍ",
            "Grade": "",
            "Reference": "https://example.test/2",
            "In-book reference": "Book 1, Hadith 2",
        },
    ]


def test_sqlite_stores_only_normalized_hadith_and_chapter_text():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        first = store.get_hadith(1)
        assert store.count() == 2
        assert store.chapter_count() == 2
        assert first["arabic_norm"].startswith("حدثنا")
        assert "arabic_text" not in first
        assert "chapter_title_ar" not in first
        assert first["chapter_title_norm"] == "باب الإيمان"
        assert first["grade"] == "Sahih (Darussalam)"
        assert store.book_counts()["Sahih Muslim"] == 1
        assert store.list_by_book("Sahih Muslim", 3)[0]["grade_category"] == "unknown"


def test_existing_database_migrates_and_discards_original_text(tmp_path: Path):
    database = tmp_path / "legacy.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE hadith (
            id INTEGER PRIMARY KEY, book TEXT NOT NULL, chapter_number INTEGER,
            chapter_title_ar TEXT NOT NULL, arabic_text TEXT NOT NULL,
            arabic_norm TEXT NOT NULL, grade TEXT NOT NULL,
            grade_category TEXT NOT NULL, reference TEXT NOT NULL,
            in_book_ref TEXT NOT NULL
        );
        CREATE TABLE chapters (
            chapter_id INTEGER PRIMARY KEY, book TEXT NOT NULL,
            chapter_number INTEGER, chapter_title_ar TEXT NOT NULL,
            chapter_title_norm TEXT NOT NULL, UNIQUE(book, chapter_number)
        );
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )
    raw_hadith = "حَدَّثَنَا 中文 １２３ رَسُولُ اللَّهِ"
    raw_chapter = "باب 中文 الإيمان ۱۲"
    connection.execute(
        "INSERT INTO hadith VALUES (1, ?, 1, ?, ?, 'legacy', 'Sahih', 'sahih', '', '')",
        ("Sahih al-Bukhari", raw_chapter, raw_hadith),
    )
    connection.execute(
        "INSERT INTO chapters VALUES (1, ?, 1, ?, 'legacy')",
        ("Sahih al-Bukhari", raw_chapter),
    )
    connection.commit()
    connection.close()

    with SQLiteStore(database) as store:
        row = store.get_hadith(1)
        assert row["arabic_norm"] == "حدثنا رسول الله"
        assert row["chapter_title_norm"] == "باب الإيمان"
        assert "arabic_text" not in row
        assert "chapter_title_ar" not in row
        hadith_columns = {
            column["name"]
            for column in store.connection.execute("PRAGMA table_info(hadith)")
        }
        chapter_columns = {
            column["name"]
            for column in store.connection.execute("PRAGMA table_info(chapters)")
        }
        assert "arabic_text" not in hadith_columns
        assert "chapter_title_ar" not in hadith_columns
        assert "chapter_title_ar" not in chapter_columns
        assert store.search_fts("حدثنا رسول الله", limit=3)


def test_fts_retrieval_returns_exact_match_without_reranker():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        service = RetrievalService(store, settings={"retrieval": {"fts_enabled": True}})
        routed = RoutedQuery(
            intents=["find_hadith"],
            hadith_text="الأعمال بالنيات",
            confidence=0.9,
        )
        result = service.retrieve(routed)
        assert result["status"] == "matched"
        assert result["results"][0]["record"]["id"] == 1


def test_word_fts_bm25_retrieves_rows_matching_any_query_term():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)

        hits = store.search_word_fts("بالنيات الإسلام", limit=3)

        assert {record_id for record_id, _score in hits} == {1, 2}


def test_live_retrieval_exposes_word_bm25_as_its_own_channel():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        service = RetrievalService(
            store,
            settings={
                "retrieval": {
                    "word_fts_enabled": True,
                    "fts_enabled": False,
                }
            },
        )

        result = service.retrieve(
            RoutedQuery(
                intents=["find_hadith"],
                hadith_text="بالنيات الإسلام",
                confidence=0.9,
            )
        )

        assert "word_bm25" in result["debug"]["channels"]
        assert {item["id"] for item in result["debug"]["channels"]["word_bm25"]} == {
            1,
            2,
        }


def test_lexical_retrieval_does_not_assert_ambiguous_partial_quote():
    duplicate = _records()[1].copy()
    duplicate["Arabic_Text"] = "وَقَالَ إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ"
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records() + [duplicate], grade_category)
        service = RetrievalService(store, settings={"retrieval": {"fts_enabled": True}})
        routed = RoutedQuery(
            intents=["find_hadith"],
            hadith_text="الأعمال بالنيات",
            confidence=0.9,
        )
        result = service.retrieve(routed)
        assert result["status"] == "no_confident_match"
        assert result["debug"]["rerank"]["exact_match_count"] == 2


def test_rrf_combines_channels_and_uses_deterministic_ties():
    fused = reciprocal_rank_fusion(
        [
            [(2, 0.9), (1, 0.8)],
            [(1, 0.9), (3, 0.7)],
        ],
        k=60,
        keep=3,
    )
    assert [record_id for record_id, _ in fused] == [1, 2, 3]


def test_rerank_score_below_configured_threshold_returns_candidates_only():
    class LowScoreReranker:
        def score(self, query, passages):
            return [-1.0] * len(passages)

    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        service = RetrievalService(
            store,
            reranker=LowScoreReranker(),
            settings={"retrieval": {"fts_enabled": True, "rerank_min_score": 0.0}},
        )
        result = service.retrieve(
            RoutedQuery(
                intents=["find_hadith"],
                hadith_text="الأعمال بالنيات",
                confidence=0.9,
            )
        )
        assert result["status"] == "no_confident_match"
        assert result["results"]


def test_chapter_direct_lookup_requires_book_if_chapter_is_ambiguous():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        service = RetrievalService(store)
        routed = RoutedQuery(
            intents=["list_by_chapter"],
            filters={"chapter": "باب الإيمان"},
            limit=3,
            confidence=0.9,
        )
        result = service.retrieve(routed)
        assert result["status"] == "clarify"
        assert "أي كتاب" in result["message"]


def test_chapter_list_takes_precedence_over_extra_book_list_intent():
    records = _records() + [
        {
            "Book": "Sahih al-Bukhari",
            "Chapter_Number": 2,
            "Chapter_Title_Arabic": "باب الطهارة",
            "Arabic_Text": "حديث اختبار",
            "Grade": "Sahih (Darussalam)",
            "Reference": "https://example.test/3",
            "In-book reference": "Book 2, Hadith 1",
        }
    ]
    with SQLiteStore(":memory:") as store:
        store.rebuild(records, grade_category)
        result = RetrievalService(store).retrieve(
            RoutedQuery(
                intents=["list_by_chapter", "list_by_book"],
                filters={
                    "book": "Sahih al-Bukhari",
                    "chapter": "باب الطهارة",
                },
                limit=1,
                confidence=0.9,
            )
        )

    assert result["status"] == "matched"
    assert result["resolved_chapter"]["chapter_number"] == 2
    assert [item["record"]["id"] for item in result["results"]] == [3]


def test_chapter_number_lookup_preserves_digits_removed_by_text_normalizer():
    with SQLiteStore(":memory:") as store:
        store.rebuild(_records(), grade_category)
        service = RetrievalService(store)
        for chapter_filter in ("1", "١", "باب ١"):
            routed = RoutedQuery(
                intents=["list_by_chapter"],
                filters={
                    "chapter": chapter_filter,
                    "book": "Sahih al-Bukhari",
                },
                limit=3,
                confidence=0.9,
            )
            result = service.retrieve(routed)
            assert result["status"] == "matched"
            assert all(
                item["record"]["chapter_number"] == 1
                for item in result["results"]
            )


def test_qdrant_local_named_dense_and_sparse_vectors(tmp_path: Path):
    encoder = HashingEmbedder()
    vectors = encoder.encode(["باب الإيمان حديث الأعمال بالنيات"])
    store = QdrantStore(tmp_path / "vectors", dimensions=1024)
    try:
        store.initialize(reset=True)
        row = {
            "id": 1,
            "book": "Sahih al-Bukhari",
            "chapter_number": 1,
            "grade_category": "sahih",
        }
        store.upsert_hadith([row], vectors)
        assert store.count("hadith") == 1
        assert store.search_dense(vectors[0]["dense"], limit=1)[0][0] == 1
        assert store.search_sparse(vectors[0]["sparse"], limit=1)[0][0] == 1
        assert store.search_dense(
            vectors[0]["dense"], limit=1, book="Sahih Muslim"
        ) == []
        assert store.search_sparse(
            vectors[0]["sparse"], limit=1, grade_category="daif"
        ) == []
        chapters = [
            {
                "chapter_id": 1,
                "book": row["book"],
                "chapter_number": 1,
                        "chapter_title_norm": "باب الايمان",
            }
        ]
        store.upsert_chapters(chapters, vectors)
        assert store.search_chapters(vectors[0]["dense"], limit=1)[0][0] == 1
        store.initialize(reset=False)
        assert store.count("hadith") == 1
    finally:
        store.close()


def test_qdrant_supports_dense_only_collection(tmp_path: Path):
    store = QdrantStore(tmp_path / "dense-only", dimensions=2, sparse=False)
    try:
        store.initialize()
        store.upsert_hadith(
            [
                {
                    "id": 7,
                    "book": "Sahih al-Bukhari",
                    "chapter_number": 1,
                    "grade_category": "sahih",
                }
            ],
            [{"dense": [0.25, 0.75]}],
        )

        assert store.count("hadith") == 1
        assert store.search_dense([0.25, 0.75], limit=1)[0][0] == 7
    finally:
        store.close()
