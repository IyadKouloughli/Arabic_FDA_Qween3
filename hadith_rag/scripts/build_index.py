"""Build the SQLite source database and resumable local Qdrant index."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.data import grade_category
from hadith_rag.embedder import BGEM3Embedder
from hadith_rag.normalize import normalize_ar
from hadith_rag.settings import load_settings, project_path
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore

LOGGER = logging.getLogger("build_index")


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset JSON not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError(f"Dataset must contain a JSON array of records: {path}")
    return records


def _source_signature(path: Path) -> str:
    stat = path.stat()
    return json.dumps(
        {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        sort_keys=True,
    )


def _write_checkpoint(path: Path, source: Path, next_offset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            {
                "source": str(source.resolve()),
                "source_size": source.stat().st_size,
                "source_mtime_ns": source.stat().st_mtime_ns,
                "next_offset": next_offset,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temp.replace(path)


def _load_checkpoint(path: Path, source: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        LOGGER.warning("Ignoring invalid index checkpoint: %s", path)
        return None
    stat = source.stat()
    if (
        state.get("source") != str(source.resolve())
        or state.get("source_size") != stat.st_size
        or state.get("source_mtime_ns") != stat.st_mtime_ns
    ):
        LOGGER.warning("Dataset has changed since checkpoint; rebuilding vector collections.")
        return None
    return state


def build(args: argparse.Namespace) -> None:
    settings = load_settings()
    source = args.input.resolve()
    records = _read_records(source)
    db_path = args.database
    db_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    source_signature = _source_signature(source)

    with SQLiteStore(db_path) as sqlite:
        stored_signature = sqlite.get_metadata("source_signature")
        if (
            args.rebuild_sqlite
            or sqlite.count() == 0
            or stored_signature is None
        ):
            count = sqlite.rebuild(records, grade_category)
            sqlite.set_metadata("source_signature", source_signature)
            LOGGER.info("Built SQLite with %s Hadith records.", count)
        elif stored_signature != source_signature:
            raise RuntimeError(
                "The dataset changed since SQLite was built. Rerun with --rebuild-sqlite."
            )
        elif sqlite.count() != len(records):
            raise RuntimeError(
                f"SQLite has {sqlite.count()} records but source has {len(records)}; "
                "rerun with --rebuild-sqlite."
            )
        else:
            LOGGER.info("Reusing existing SQLite database (%s records).", sqlite.count())

        LOGGER.info("SQLite chapters: %s", sqlite.chapter_count())
        LOGGER.info("Per-book counts: %s", json.dumps(sqlite.book_counts(), ensure_ascii=False))

        if args.sqlite_only:
            LOGGER.info("SQLite-only build complete in %.1f seconds.", time.monotonic() - started)
            return

        embedder = BGEM3Embedder(
            model_name=args.embedder,
            max_length=args.max_length,
        )
        qdrant = QdrantStore(args.qdrant, dimensions=int(settings["models"]["embedding_dimensions"]))
        checkpoint = args.checkpoint
        state = _load_checkpoint(checkpoint, source)
        reset = args.reset_vectors or state is None
        qdrant.initialize(reset=reset)
        if reset:
            offset = 0
        else:
            offset = int(state.get("next_offset", 0))
            if qdrant.count("hadith") != offset:
                LOGGER.warning("Vector count does not match checkpoint offset; restarting vectors.")
                qdrant.initialize(reset=True)
                offset = 0

        batch_size = args.batch_size
        checkpoint_batches = args.checkpoint_batches
        batch_number = 0
        while offset < len(records):
            rows = [
                dict(row)
                for row in sqlite.connection.execute(
                    "SELECT id, book, chapter_number, chapter_title_norm, "
                    "arabic_norm, grade_category "
                    "FROM hadith ORDER BY id LIMIT ? OFFSET ?",
                    (batch_size, offset),
                )
            ]
            if not rows:
                break
            texts = [
                f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
                for row in rows
            ]
            embeddings = embedder.encode(texts)
            qdrant.upsert_hadith(rows, embeddings)
            offset += len(rows)
            batch_number += 1
            if batch_number % checkpoint_batches == 0 or offset >= len(records):
                _write_checkpoint(checkpoint, source, offset)
            LOGGER.info("Indexed %s/%s Hadith records.", offset, len(records))

        chapters = sqlite.chapters()
        chapter_batch_size = max(1, batch_size)
        for start in range(0, len(chapters), chapter_batch_size):
            batch = chapters[start : start + chapter_batch_size]
            embeddings = embedder.encode([row["chapter_title_norm"] for row in batch])
            qdrant.upsert_chapters(batch, embeddings)

        hadith_count = qdrant.count("hadith")
        chapter_count = qdrant.count("chapters")
        if hadith_count != sqlite.count() or chapter_count != sqlite.chapter_count():
            raise RuntimeError(
                "SQLite/Qdrant count mismatch: "
                f"hadith {sqlite.count()}/{hadith_count}, "
                f"chapters {sqlite.chapter_count()}/{chapter_count}"
            )
        qdrant.close()
        LOGGER.info(
            "Index complete: %s Hadith records, %s chapters, %.1f seconds.",
            hadith_count,
            chapter_count,
            time.monotonic() - started,
        )


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_path("data/meeAtif_data/train.json"),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=project_path(settings["paths"]["database"]),
    )
    parser.add_argument(
        "--qdrant",
        type=Path,
        default=project_path(settings["paths"]["qdrant"]),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_path("data/index_checkpoint.json"),
    )
    parser.add_argument("--embedder", default=settings["models"]["embedder"])
    parser.add_argument(
        "--max-length",
        type=int,
        default=int(settings["models"]["max_input_tokens"]),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(settings["models"]["batch_size"]),
    )
    parser.add_argument(
        "--checkpoint-batches",
        type=int,
        default=int(settings["models"]["checkpoint_batches"]),
    )
    parser.add_argument("--sqlite-only", action="store_true")
    parser.add_argument("--rebuild-sqlite", action="store_true")
    parser.add_argument("--reset-vectors", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.checkpoint_batches < 1 or args.max_length < 1:
        parser.error("batch size, checkpoint batches, and max length must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(args)


if __name__ == "__main__":
    main()
