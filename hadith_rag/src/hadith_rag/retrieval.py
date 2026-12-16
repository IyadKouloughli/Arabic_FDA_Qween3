"""Hybrid retrieval and direct Hadith lookup operations."""

import logging
import re
import unicodedata
from typing import Any

from hadith_rag.embedder import Embedder
from hadith_rag.normalize import normalize_ar
from hadith_rag.reranker import Reranker
from hadith_rag.router import RoutedQuery
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore

LOGGER = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = 60,
    keep: int = 30,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for results in ranked_lists:
        for rank, (record_id, _score) in enumerate(results, start=1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:keep]


class RetrievalService:
    def __init__(
        self,
        sqlite: SQLiteStore,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        qdrant: QdrantStore | None = None,
        settings: dict[str, Any] | None = None,
    ):
        self.sqlite = sqlite
        self.embedder = embedder
        self.reranker = reranker
        self.qdrant = qdrant
        self.settings = settings or {}
        self.retrieval_settings = self.settings.get("retrieval", {})

    def _limit(self) -> int:
        return int(self.retrieval_settings.get("channel_limit", 50))

    def _resolve_chapter(
        self,
        chapter_query: str,
        book: str | None,
        debug: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        number_match = re.fullmatch(
            r"\s*(?:باب\s*)?([0-9\u0660-\u0669]+)\s*",
            chapter_query,
        )
        if number_match:
            number = int(
                "".join(
                    str(unicodedata.digit(char))
                    for char in number_match.group(1)
                )
            )
            for chapter in self.sqlite.chapters(book):
                if chapter["chapter_number"] == number:
                    debug["chapter_candidates"] = [
                        {
                            "book": chapter["book"],
                            "chapter_number": chapter["chapter_number"],
                            "title": chapter["chapter_title_norm"],
                            "score": 1.0,
                        }
                    ]
                    return chapter, None
            return None, "لم أجد بابا بهذا الرقم في الكتاب المحدد."

        normalized = normalize_ar(chapter_query)
        if not normalized:
            return None, "لم أفهم اسم الباب أو رقمه. يرجى توضيحه."

        chapters = self.sqlite.chapters(book)
        if not chapters:
            return None, "لم أجد أبوابا مطابقة للكتاب المحدد."

        candidates: dict[int, tuple[dict[str, Any], float]] = {}
        for chapter in chapters:
            title = chapter["chapter_title_norm"]
            if normalized == title:
                score = 1.0
            elif normalized in title or title in normalized:
                score = min(len(normalized), len(title)) / max(len(normalized), len(title))
            else:
                continue
            candidates[int(chapter["chapter_id"])] = (chapter, score)

        if self.embedder and self.qdrant:
            vector = self.embedder.encode_queries([normalized])[0]["dense"]
            dense_min = float(
                self.retrieval_settings.get("chapter_dense_min_score", 0.5)
            )
            for chapter_id, score in self.qdrant.search_chapters(
                vector, limit=10, book=book
            ):
                if float(score) < dense_min:
                    continue
                if chapter_id not in candidates:
                    chapter = next(
                        (c for c in chapters if int(c["chapter_id"]) == chapter_id),
                        None,
                    )
                    if chapter is not None:
                        candidates[chapter_id] = (chapter, float(score) * 0.8)
                else:
                    chapter, prior = candidates[chapter_id]
                    candidates[chapter_id] = (chapter, max(prior, float(score)))

        ranked = sorted(candidates.values(), key=lambda item: (-item[1], item[0]["book"]))
        debug["chapter_candidates"] = [
            {
                "book": row["book"],
                "chapter_number": row["chapter_number"],
                "title": row["chapter_title_norm"],
                "score": score,
            }
            for row, score in ranked[:10]
        ]
        if not ranked:
            return None, "لم أتمكن من مطابقة هذا الباب. يرجى ذكر اسم الكتاب أو رقم الباب."
        if not book and len(ranked) > 1:
            best, second = ranked[0], ranked[1]
            margin = float(self.retrieval_settings.get("chapter_ambiguity_margin", 0.05))
            if best[0]["book"] != second[0]["book"] and best[1] - second[1] <= margin:
                choices = "، ".join(
                    f"{row['book']}، باب {row['chapter_number']}"
                    for row, _score in ranked[:4]
                )
                return None, f"وجدت أبوابا متشابهة في كتب مختلفة: {choices}. أي كتاب تقصد؟"
        return ranked[0][0], None

    def _find_hadith(self, routed: RoutedQuery, debug: dict[str, Any]) -> dict[str, Any]:
        raw_query = routed.hadith_text or ""
        query = normalize_ar(raw_query)
        if not query:
            return {
                "status": "clarify",
                "message": "اكتب جزءا من الحديث أو معناه حتى أبحث عنه.",
                "results": [],
            }

        book = routed.filters.book
        grade = routed.filters.grade
        ranked_lists: dict[str, list[tuple[int, float]]] = {}
        if self.embedder and self.qdrant:
            vectors = self.embedder.encode_queries([query])
            vector = vectors[0]
            ranked_lists["dense"] = self.qdrant.search_dense(
                vector["dense"], self._limit(), book, grade
            )
            if "sparse" in vector:
                ranked_lists["sparse"] = self.qdrant.search_sparse(
                    vector["sparse"], self._limit(), book, grade
                )

        if self.retrieval_settings.get("word_fts_enabled", True):
            word_hits = self.sqlite.search_word_fts(
                query, self._limit(), book, grade
            )
            if word_hits:
                ranked_lists["word_bm25"] = word_hits
        if self.retrieval_settings.get("fts_enabled", True):
            trigram_hits = self.sqlite.search_fts(
                query, self._limit(), book, grade
            )
            if trigram_hits:
                ranked_lists["trigram_bm25"] = trigram_hits
        exact_hits = self.sqlite.search_substring(query, self._limit(), book, grade)
        if exact_hits:
            ranked_lists["exact"] = exact_hits

        debug["channels"] = {
            name: [{"id": record_id, "score": score} for record_id, score in hits[:10]]
            for name, hits in ranked_lists.items()
        }
        rrf = reciprocal_rank_fusion(
            list(ranked_lists.values()),
            k=int(self.retrieval_settings.get("rrf_k", 60)),
            keep=int(self.retrieval_settings.get("rrf_keep", 30)),
        )
        debug["rrf"] = [{"id": rid, "score": score} for rid, score in rrf]
        if not rrf:
            return {"status": "no_match", "results": []}

        ids = [record_id for record_id, _score in rrf]
        rows = self.sqlite.get_many(ids)
        by_id = {int(row["id"]): row for row in rows}
        fused_rows = [by_id[record_id] for record_id in ids if record_id in by_id]

        if self.reranker:
            passages = [
                f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
                for row in fused_rows
            ]
            scores = self.reranker.score(query, passages)
            if len(scores) != len(fused_rows):
                raise RuntimeError("Reranker returned a different number of scores than passages")
            ordered = sorted(
                zip(fused_rows, scores),
                key=lambda pair: (-pair[1], int(pair[0]["id"])),
            )
            debug["rerank"] = [
                {"id": int(row["id"]), "score": score} for row, score in ordered
            ]
            minimum = float(self.retrieval_settings.get("rerank_min_score", 0.0))
            confident = bool(ordered and ordered[0][1] >= minimum)
            results = [
                {"record": row, "score": float(score)}
                for row, score in ordered[: max(routed.limit, 5)]
            ]
        else:
            exact_count = self.sqlite.count_substring(query, book, grade)
            exact_ids_ordered = [
                record_id
                for record_id, _score in ranked_lists.get("exact", [])
            ]
            exact_ids = set(exact_ids_ordered)
            exact = [
                by_id[record_id]
                for record_id in exact_ids_ordered
                if record_id in by_id
            ]
            ordered_rows = exact + [
                row for row in fused_rows if int(row["id"]) not in exact_ids
            ]
            results = [
                {
                    "record": row,
                    "score": 1.0 if int(row["id"]) in exact_ids else 0.0,
                }
                for row in ordered_rows[: max(routed.limit, 5)]
            ]
            confident = exact_count == 1 and bool(exact)
            debug["rerank"] = {
                "status": "not configured",
                "exact_match_count": exact_count,
                "confidence_rule": "only a unique normalized substring is confident",
            }

        debug["gate"] = "confident" if confident else "no_confident_match"
        return {
            "status": "matched" if confident else "no_confident_match",
            "results": results,
            "query_norm": query,
        }

    def _find_other_books(
        self,
        routed: RoutedQuery,
        debug: dict[str, Any],
    ) -> dict[str, Any]:
        hadith_text = normalize_ar(routed.hadith_text or "")
        prophet_marker = "صلى الله عليه وسلم"
        if prophet_marker in hadith_text:
            hadith_text = hadith_text.split(prophet_marker, 1)[1]
        words = re.findall(r"[\u0600-\u06ff]+", hadith_text)
        if len(words) < 8:
            return {
                "status": "clarify",
                "message": "لم أتمكن من استخراج متن الحديث السابق للبحث عن كتبه الأخرى.",
                "results": [],
                "debug": debug,
            }

        excluded_book = routed.filters.book
        max_words = min(16, len(words))
        for word_count in range(max_words, 7, -1):
            phrase = " ".join(words[:word_count])
            match_count = self.sqlite.count_substring(phrase)
            if match_count < 2:
                continue
            ids = [
                record_id
                for record_id, _score in self.sqlite.search_substring(
                    phrase,
                    limit=match_count,
                )
            ]
            rows = self.sqlite.get_many(ids)
            by_book: dict[str, dict[str, Any]] = {}
            for row in rows:
                if row["book"] != excluded_book:
                    by_book.setdefault(row["book"], row)
            if by_book:
                books = sorted(by_book)
                debug["other_books"] = {
                    "shared_phrase": phrase,
                    "matched_books": books,
                    "excluded_book": excluded_book,
                }
                return {
                    "status": "matched",
                    "results": [
                        {"record": by_book[book], "score": None}
                        for book in books
                    ],
                    "other_books": books,
                    "debug": debug,
                }

        debug["other_books"] = {
            "matched_books": [],
            "excluded_book": excluded_book,
        }
        return {
            "status": "no_match",
            "message": "لم أجد في قاعدة البيانات كتابا آخر يورد هذا المتن.",
            "results": [],
            "other_books": [],
            "debug": debug,
        }

    def retrieve(self, routed: RoutedQuery) -> dict[str, Any]:
        debug: dict[str, Any] = {}
        intents = set(routed.intents)

        if "other_books" in intents:
            return self._find_other_books(routed, debug)

        if "list_by_chapter" in intents:
            if not routed.filters.chapter:
                return {
                    "status": "clarify",
                    "message": "ما اسم الباب أو رقمه الذي تريد البحث فيه؟",
                    "results": [],
                    "debug": debug,
                }
            chapter, message = self._resolve_chapter(
                routed.filters.chapter,
                routed.filters.book,
                debug,
            )
            if message:
                return {"status": "clarify", "message": message, "results": [], "debug": debug}
            records = self.sqlite.list_by_chapter(
                chapter["book"],
                chapter["chapter_number"],
                routed.limit,
                routed.filters.grade,
            )
            return {
                "status": "matched" if records else "no_match",
                "results": [{"record": row, "score": None} for row in records],
                "debug": debug,
                "resolved_chapter": chapter,
            }

        if "list_by_book" in intents:
            if not routed.filters.book:
                return {
                    "status": "clarify",
                    "message": "أي كتاب تقصد؟ اذكر اسم الكتاب المطلوب.",
                    "results": [],
                    "debug": debug,
                }
            records = self.sqlite.list_by_book(
                routed.filters.book,
                routed.limit,
                routed.filters.grade,
            )
            return {
                "status": "matched" if records else "no_match",
                "results": [{"record": row, "score": None} for row in records],
                "debug": debug,
            }

        if "find_hadith" in intents:
            result = self._find_hadith(routed, debug)
            result["debug"] = debug
            return result

        return {
            "status": "clarify",
            "message": "لم أتعرف على نوع الطلب. هل تريد العثور على حديث أو قائمة من كتاب أو باب؟",
            "results": [],
            "debug": debug,
        }
