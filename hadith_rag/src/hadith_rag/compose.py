"""Arabic response templates populated only from the SQLite record fields."""

from typing import Any, Callable

from hadith_rag.display import arabic_book, arabic_grade


def _value(value: Any) -> str:
    return str(value) if value not in (None, "") else "غير متوفر في بيانات المجموعة"


def _format_record(record: dict[str, Any], include_all: bool) -> list[str]:
    lines: list[str] = []
    if include_all:
        lines.extend(
            [
                f"نص الحديث: {record['arabic_norm']}",
                f"الكتاب: {arabic_book(_value(record['book']))}",
                f"الباب: {_value(record['chapter_number'])} — {_value(record['chapter_title_norm'])}",
                f"الدرجة كما وردت في المصدر: {arabic_grade(_value(record['grade']))}",
                f"المرجع داخل الكتاب: {_value(record['in_book_ref'])}",
                f"الرابط: {_value(record['reference'])}",
            ]
        )
        return lines
    return lines


def _requested_fields(
    intents: set[str],
) -> list[tuple[str, str, Callable[[str], str]]]:
    identity = lambda value: value
    fields = []
    if "hadith_text" in intents or (
        "find_hadith" in intents
        and not intents.intersection({"grade", "book", "chapter", "explain"})
    ):
        fields.append(("نص الحديث", "arabic_norm", identity))
    if "book" in intents:
        fields.append(("الكتاب", "book", arabic_book))
    if "chapter" in intents:
        fields.append(("الباب", "chapter_title_norm", identity))
    if "grade" in intents:
        fields.append(("الدرجة المسجلة", "grade", arabic_grade))
    return fields


def _format_requested_fields(
    record: dict[str, Any],
    fields: list[tuple[str, str, Callable[[str], str]]],
) -> list[str]:
    return [
        f"{label}: {formatter(_value(record[key]))}"
        for label, key, formatter in fields
    ]


def compose(
    routed,
    retrieval: dict[str, Any],
) -> str:
    status = retrieval["status"]
    if status == "clarify":
        return retrieval.get("message", "يرجى توضيح الطلب.")
    if status == "no_match":
        return retrieval.get(
            "message",
            "لم أجد سجلا مطابقا في مجموعة الأحاديث المتاحة.",
        )

    intents = set(routed.intents)
    results = retrieval.get("results", [])
    if "other_books" in intents:
        books = retrieval.get("other_books", [])
        if not books:
            return "لم أجد في قاعدة البيانات كتابا آخر يورد هذا المتن."
        return "ورد الحديث أيضا في: " + "، ".join(
            arabic_book(book) for book in books
        )
    if not results:
        return "لم أجد أحاديث مطابقة للمرشحات المحددة."

    if status == "no_confident_match":
        lines = [
            "لم أجد تطابقا موثوقا. هذه أقرب النتائج المرشحة فقط وليست إجابة مؤكدة:"
        ]
        is_list = (
            "list_by_book" in intents or "list_by_chapter" in intents
        )
        fields = _requested_fields(intents)
        for number, item in enumerate(results[:3], start=1):
            record = item["record"]
            lines.append(f"\nمرشح {number}:")
            if is_list:
                lines.extend(_format_record(record, include_all=True))
            else:
                lines.extend(_format_requested_fields(record, fields))
        return "\n".join(lines)

    is_list = "list_by_book" in intents or "list_by_chapter" in intents
    if is_list:
        lines = []
        for number, item in enumerate(results[: routed.limit], start=1):
            if len(results) > 1 or is_list:
                lines.append(f"الحديث {number}:")
            lines.extend(_format_record(item["record"], include_all=True))
            if number < min(len(results), routed.limit):
                lines.append("")
        return "\n".join(lines)

    fields = _requested_fields(intents)
    if not fields:
        return ""
    return "\n".join(_format_requested_fields(results[0]["record"], fields))
