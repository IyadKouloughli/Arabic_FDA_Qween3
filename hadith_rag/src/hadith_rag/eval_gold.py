"""Resolve evaluation gold against the normalized SQLite schema."""

from typing import Any

from hadith_rag.normalize import normalize_ar


def prepare_eval_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize the existing normalized-only SQLite fields for gold matching."""
    return [
        {
            "id": int(row["id"]),
            "book": str(row["book"]),
            "arabic_norm": normalize_ar(str(row["arabic_norm"] or "")),
            "chapter_title_norm": normalize_ar(str(row["chapter_title_norm"] or "")),
        }
        for row in records
    ]


def resolve_gold_ids(
    gold: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[int]:
    """Return all normalized SQLite record IDs matched by a text or chapter gold."""
    gold_type = gold.get("type")
    if gold_type == "anchor":
        raw_anchors = gold.get("anchor_any")
        if not isinstance(raw_anchors, list) or not raw_anchors:
            raise ValueError("Anchor gold requires a non-empty anchor_any list")
        anchors = [normalize_ar(anchor) for anchor in raw_anchors]
        anchors = [anchor for anchor in anchors if anchor]
        if not anchors:
            raise ValueError("Anchor gold normalizes to empty text")
        book = gold.get("book")
        return [
            row["id"]
            for row in records
            if (book is None or row["book"] == book)
            and any(anchor in row["arabic_norm"] for anchor in anchors)
        ]

    if gold_type == "chapter":
        title = normalize_ar(str(gold.get("chapter_title") or ""))
        if not title:
            raise ValueError("Chapter gold requires a non-empty chapter_title")
        scope = gold.get("scope", "book_and_title")
        if scope not in {"book_and_title", "title_any_book"}:
            raise ValueError(f"Unsupported chapter gold scope: {scope}")
        book = gold.get("book")
        if scope == "book_and_title" and not book:
            raise ValueError("book_and_title chapter gold requires a book")
        return [
            row["id"]
            for row in records
            if row["chapter_title_norm"] == title
            and (scope == "title_any_book" or row["book"] == book)
        ]

    raise ValueError(f"Unsupported evaluation gold type: {gold_type!r}")
