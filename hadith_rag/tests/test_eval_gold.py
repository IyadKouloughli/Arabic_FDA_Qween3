import pytest

from hadith_rag.eval_gold import prepare_eval_records, resolve_gold_ids


@pytest.fixture
def records():
    return prepare_eval_records(
        [
            {
                "id": 1,
                "book": "Sahih al-Bukhari",
                "arabic_norm": "إنما الأعمال بالنيات",
                "chapter_title_norm": "باب الإيمان",
            },
            {
                "id": 2,
                "book": "Sahih Muslim",
                "arabic_norm": "إنما الأعمال بالنيات",
                "chapter_title_norm": "باب الإيمان",
            },
            {
                "id": 3,
                "book": "Sahih al-Bukhari",
                "arabic_norm": "الإسلام بني على خمس",
                "chapter_title_norm": "باب الصلاة",
            },
        ]
    )


def test_anchor_gold_uses_project_normalization_and_book_filter(records):
    gold = {
        "type": "anchor",
        "anchor_any": ["إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ\u200f"],
        "book": "Sahih al-Bukhari",
    }

    assert resolve_gold_ids(gold, records) == [1]


def test_chapter_gold_respects_book_scope_and_any_book_scope(records):
    strict = {
        "type": "chapter",
        "book": "Sahih al-Bukhari",
        "chapter_title": "بَابُ الإِيمَانِ",
        "scope": "book_and_title",
    }
    any_book = {**strict, "book": None, "scope": "title_any_book"}

    assert resolve_gold_ids(strict, records) == [1]
    assert resolve_gold_ids(any_book, records) == [1, 2]


def test_gold_resolver_rejects_unknown_shapes(records):
    with pytest.raises(ValueError, match="Unsupported evaluation gold type"):
        resolve_gold_ids({"type": "unknown"}, records)
