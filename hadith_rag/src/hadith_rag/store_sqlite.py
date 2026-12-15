"""SQLite source of truth for original Hadith fields and retrieval text."""

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from hadith_rag.normalize import normalize_ar

LOGGER = logging.getLogger(__name__)

HADITH_FIELDS = (
    "book",
    "chapter_number",
    "chapter_title_norm",
    "arabic_norm",
    "grade",
    "grade_category",
    "reference",
    "in_book_ref",
)

CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS hadith (
    id INTEGER PRIMARY KEY,
    book TEXT NOT NULL,
    chapter_number INTEGER,
    chapter_title_norm TEXT NOT NULL,
    arabic_norm TEXT NOT NULL,
    grade TEXT NOT NULL,
    grade_category TEXT NOT NULL,
    reference TEXT NOT NULL,
    in_book_ref TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hadith_book ON hadith(book, id);
CREATE INDEX IF NOT EXISTS idx_hadith_grade ON hadith(grade_category);
CREATE INDEX IF NOT EXISTS idx_hadith_chapter ON hadith(book, chapter_number);

CREATE TABLE IF NOT EXISTS chapters (
    chapter_id INTEGER PRIMARY KEY,
    book TEXT NOT NULL,
    chapter_number INTEGER,
    chapter_title_norm TEXT NOT NULL,
    UNIQUE(book, chapter_number)
);
CREATE INDEX IF NOT EXISTS idx_chapters_book ON chapters(book, chapter_number);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_INSERT_HADITH = """
INSERT INTO hadith (
    id, book, chapter_number, chapter_title_norm, arabic_norm,
    grade, grade_category, reference, in_book_ref
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_HADITH_SELECT = """
SELECT id, book, chapter_number, chapter_title_norm, arabic_norm,
       grade, grade_category, reference, in_book_ref
FROM hadith
"""


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _chapter_number(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.row_factory = sqlite3.Row
        self.fts_available = False
        self.word_fts_available = False
        self.initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def initialize(self) -> bool:
        self.connection.executescript(CREATE_SCHEMA)
        migrated = self._migrate_remove_original_text()
        if sqlite3.sqlite_version_info < (3, 34, 0):
            LOGGER.warning(
                "SQLite %s does not support the configured trigram FTS; "
                "word-based BM25 and substring retrieval may still be used.",
                sqlite3.sqlite_version,
            )
        else:
            try:
                fts_exists = self.connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'hadith_fts'"
                ).fetchone() is not None
                self.connection.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS hadith_fts "
                    "USING fts5(arabic_norm, content='hadith', content_rowid='id', tokenize='trigram')"
                )
                self.connection.execute(
                    "CREATE TRIGGER IF NOT EXISTS hadith_fts_insert AFTER INSERT ON hadith BEGIN "
                    "INSERT INTO hadith_fts(rowid, arabic_norm) VALUES (new.id, new.arabic_norm); END"
                )
                self.connection.execute(
                    "CREATE TRIGGER IF NOT EXISTS hadith_fts_delete AFTER DELETE ON hadith BEGIN "
                    "INSERT INTO hadith_fts(hadith_fts, rowid, arabic_norm) "
                    "VALUES ('delete', old.id, old.arabic_norm); END"
                )
                self.connection.execute(
                    "CREATE TRIGGER IF NOT EXISTS hadith_fts_update AFTER UPDATE ON hadith BEGIN "
                    "INSERT INTO hadith_fts(hadith_fts, rowid, arabic_norm) "
                    "VALUES ('delete', old.id, old.arabic_norm); "
                    "INSERT INTO hadith_fts(rowid, arabic_norm) VALUES (new.id, new.arabic_norm); END"
                )
                if not fts_exists or migrated:
                    self.connection.execute(
                        "INSERT INTO hadith_fts(hadith_fts) VALUES ('rebuild')"
                    )
                self.fts_available = True
            except sqlite3.OperationalError as exc:
                LOGGER.warning("Could not enable FTS5 trigram search: %s", exc)

        try:
            word_fts_exists = self.connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'hadith_fts_words'"
            ).fetchone() is not None
            self.connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS hadith_fts_words "
                "USING fts5(arabic_norm, content='hadith', content_rowid='id', "
                "tokenize='unicode61')"
            )
            self.connection.execute(
                "CREATE TRIGGER IF NOT EXISTS hadith_fts_words_insert "
                "AFTER INSERT ON hadith BEGIN "
                "INSERT INTO hadith_fts_words(rowid, arabic_norm) "
                "VALUES (new.id, new.arabic_norm); END"
            )
            self.connection.execute(
                "CREATE TRIGGER IF NOT EXISTS hadith_fts_words_delete "
                "AFTER DELETE ON hadith BEGIN "
                "INSERT INTO hadith_fts_words(hadith_fts_words, rowid, arabic_norm) "
                "VALUES ('delete', old.id, old.arabic_norm); END"
            )
            self.connection.execute(
                "CREATE TRIGGER IF NOT EXISTS hadith_fts_words_update "
                "AFTER UPDATE ON hadith BEGIN "
                "INSERT INTO hadith_fts_words(hadith_fts_words, rowid, arabic_norm) "
                "VALUES ('delete', old.id, old.arabic_norm); "
                "INSERT INTO hadith_fts_words(rowid, arabic_norm) "
                "VALUES (new.id, new.arabic_norm); END"
            )
            if not word_fts_exists or migrated:
                self.connection.execute(
                    "INSERT INTO hadith_fts_words(hadith_fts_words) VALUES ('rebuild')"
                )
            self.word_fts_available = True
        except sqlite3.OperationalError as exc:
            LOGGER.warning("Could not enable FTS5 word-based BM25 search: %s", exc)
        self.connection.commit()
        return self.fts_available or self.word_fts_available

    def _migrate_remove_original_text(self) -> bool:
        migrated = False
        hadith_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(hadith)")
        }
        chapter_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(chapters)")
        }

        if "chapter_title_norm" not in hadith_columns:
            self.connection.execute(
                "ALTER TABLE hadith ADD COLUMN chapter_title_norm TEXT NOT NULL DEFAULT ''"
            )
            migrated = True
        if "chapter_title_ar" in hadith_columns:
            rows = self.connection.execute(
                "SELECT id, chapter_title_ar FROM hadith"
            ).fetchall()
            self.connection.executemany(
                "UPDATE hadith SET chapter_title_norm = ? WHERE id = ?",
                [
                    (normalize_ar(row["chapter_title_ar"]), row["id"])
                    for row in rows
                ],
            )
            migrated = True
        if "arabic_text" in hadith_columns:
            rows = self.connection.execute(
                "SELECT id, arabic_text FROM hadith"
            ).fetchall()
            self.connection.executemany(
                "UPDATE hadith SET arabic_norm = ? WHERE id = ?",
                [
                    (normalize_ar(row["arabic_text"]), row["id"])
                    for row in rows
                ],
            )
            migrated = True
        if "chapter_title_ar" in hadith_columns:
            self.connection.execute("ALTER TABLE hadith DROP COLUMN chapter_title_ar")
        if "arabic_text" in hadith_columns:
            self.connection.execute("ALTER TABLE hadith DROP COLUMN arabic_text")

        if "chapter_title_norm" not in chapter_columns:
            self.connection.execute(
                "ALTER TABLE chapters ADD COLUMN chapter_title_norm TEXT NOT NULL DEFAULT ''"
            )
            migrated = True
        if "chapter_title_ar" in chapter_columns:
            rows = self.connection.execute(
                "SELECT chapter_id, chapter_title_ar FROM chapters"
            ).fetchall()
            self.connection.executemany(
                "UPDATE chapters SET chapter_title_norm = ? WHERE chapter_id = ?",
                [
                    (normalize_ar(row["chapter_title_ar"]), row["chapter_id"])
                    for row in rows
                ],
            )
            migrated = True
        if "chapter_title_ar" in chapter_columns:
            self.connection.execute("ALTER TABLE chapters DROP COLUMN chapter_title_ar")
        self.connection.commit()
        return migrated

    def rebuild(self, records: Iterable[dict[str, Any]], grade_classifier) -> int:
        with self.connection:
            self.connection.execute("DELETE FROM hadith")
            self.connection.execute("DELETE FROM chapters")
            if self.fts_available:
                self.connection.execute("INSERT INTO hadith_fts(hadith_fts) VALUES ('rebuild')")
            if self.word_fts_available:
                self.connection.execute(
                    "INSERT INTO hadith_fts_words(hadith_fts_words) VALUES ('rebuild')"
                )

            count = 0
            chapter_rows: dict[tuple[str, int | None], str] = {}
            for record_id, row in enumerate(records, start=1):
                book = _text(row.get("Book")).strip()
                arabic_text = _text(row.get("Arabic_Text"))
                chapter_title_norm = normalize_ar(
                    _text(row.get("Chapter_Title_Arabic"))
                )
                grade = _text(row.get("Grade"))
                chapter_number = _chapter_number(row.get("Chapter_Number"))
                arabic_norm = normalize_ar(arabic_text)
                self.connection.execute(
                    _INSERT_HADITH,
                    (
                        record_id,
                        book,
                        chapter_number,
                        chapter_title_norm,
                        arabic_norm,
                        grade,
                        grade_classifier(grade),
                        _text(row.get("Reference")),
                        _text(row.get("In-book reference")),
                    ),
                )
                chapter_rows.setdefault(
                    (book, chapter_number),
                    chapter_title_norm,
                )
                count += 1

            self.connection.executemany(
                "INSERT INTO chapters(book, chapter_number, chapter_title_norm) "
                "VALUES (?, ?, ?)",
                (
                    (book, number, title_norm)
                    for (book, number), title_norm in chapter_rows.items()
                ),
            )
        return count

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM hadith").fetchone()[0])

    def chapter_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM chapters").fetchone()[0])

    def get_metadata(self, key: str) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def set_metadata(self, key: str, value: str) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def book_counts(self) -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT book, COUNT(*) AS n FROM hadith GROUP BY book ORDER BY book"
        )
        return {row["book"]: int(row["n"]) for row in rows}

    def get_hadith(self, hadith_id: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            _HADITH_SELECT + " WHERE id = ?", (hadith_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_many(self, hadith_ids: list[int]) -> list[dict[str, Any]]:
        if not hadith_ids:
            return []
        placeholders = ",".join("?" for _ in hadith_ids)
        rows = self.connection.execute(
            _HADITH_SELECT + f" WHERE id IN ({placeholders})", hadith_ids
        ).fetchall()
        by_id = {int(row["id"]): dict(row) for row in rows}
        return [by_id[hadith_id] for hadith_id in hadith_ids if hadith_id in by_id]

    def list_by_book(
        self,
        book: str,
        limit: int,
        grade_category: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = _HADITH_SELECT + " WHERE book = ?"
        params: list[Any] = [book]
        if grade_category:
            sql += " AND grade_category = ?"
            params.append(grade_category)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.connection.execute(sql, params)]

    def list_by_chapter(
        self,
        book: str,
        chapter_number: int | None,
        limit: int,
        grade_category: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = _HADITH_SELECT + " WHERE book = ? AND chapter_number IS ?"
        params: list[Any] = [book, chapter_number]
        if grade_category:
            sql += " AND grade_category = ?"
            params.append(grade_category)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.connection.execute(sql, params)]

    def chapters(self, book: str | None = None) -> list[dict[str, Any]]:
        sql = (
            "SELECT chapter_id, book, chapter_number, chapter_title_norm "
            "FROM chapters"
        )
        params: tuple[Any, ...] = ()
        if book:
            sql += " WHERE book = ?"
            params = (book,)
        sql += " ORDER BY book, chapter_number"
        return [dict(row) for row in self.connection.execute(sql, params)]

    def search_fts(
        self,
        query: str,
        limit: int = 50,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> list[tuple[int, float]]:
        if not self.fts_available or len(query) < 3:
            return []
        phrase = '"' + query.replace('"', '""') + '"'
        sql = (
            "SELECT h.id, bm25(hadith_fts) AS score FROM hadith_fts "
            "JOIN hadith h ON h.id = hadith_fts.rowid "
            "WHERE hadith_fts MATCH ?"
        )
        params: list[Any] = [phrase]
        if book:
            sql += " AND h.book = ?"
            params.append(book)
        if grade_category:
            sql += " AND h.grade_category = ?"
            params.append(grade_category)
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        try:
            return [
                (int(row["id"]), -float(row["score"]))
                for row in self.connection.execute(sql, params)
            ]
        except sqlite3.OperationalError as exc:
            LOGGER.warning("FTS query failed; skipping text channel: %s", exc)
            return []

    def search_word_fts(
        self,
        query: str,
        limit: int = 50,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> list[tuple[int, float]]:
        if not self.word_fts_available:
            return []
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query, flags=re.UNICODE)))
        if not terms:
            return []
        match_query = " OR ".join(f'"{term}"' for term in terms)
        sql = (
            "SELECT h.id, bm25(hadith_fts_words) AS score FROM hadith_fts_words "
            "JOIN hadith h ON h.id = hadith_fts_words.rowid "
            "WHERE hadith_fts_words MATCH ?"
        )
        params: list[Any] = [match_query]
        if book:
            sql += " AND h.book = ?"
            params.append(book)
        if grade_category:
            sql += " AND h.grade_category = ?"
            params.append(grade_category)
        sql += " ORDER BY score, h.id LIMIT ?"
        params.append(limit)
        try:
            return [
                (int(row["id"]), -float(row["score"]))
                for row in self.connection.execute(sql, params)
            ]
        except sqlite3.OperationalError as exc:
            LOGGER.warning("Word-based FTS query failed; skipping text channel: %s", exc)
            return []

    def search_substring(
        self,
        query: str,
        limit: int = 50,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> list[tuple[int, float]]:
        if not query:
            return []
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql = "SELECT id FROM hadith WHERE arabic_norm LIKE ? ESCAPE '\\'"
        params: list[Any] = [f"%{escaped}%"]
        if book:
            sql += " AND book = ?"
            params.append(book)
        if grade_category:
            sql += " AND grade_category = ?"
            params.append(grade_category)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        return [
            (int(row["id"]), float(limit - rank))
            for rank, row in enumerate(self.connection.execute(sql, params), start=1)
        ]

    def count_substring(
        self,
        query: str,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> int:
        if not query:
            return 0
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql = "SELECT COUNT(*) FROM hadith WHERE arabic_norm LIKE ? ESCAPE '\\'"
        params: list[Any] = [f"%{escaped}%"]
        if book:
            sql += " AND book = ?"
            params.append(book)
        if grade_category:
            sql += " AND grade_category = ?"
            params.append(grade_category)
        return int(self.connection.execute(sql, params).fetchone()[0])
