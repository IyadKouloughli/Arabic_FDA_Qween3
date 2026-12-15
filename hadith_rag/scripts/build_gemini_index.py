"""Build a resumable Gemini dense-vector index without touching the BGE index."""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.embedder import GeminiEmbedder
from hadith_rag.settings import load_settings, project_path
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore

LOGGER = logging.getLogger("build_gemini_index")
DIMENSIONS = 768
MAX_BATCH_SIZE = 48


def _write_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _load_checkpoint(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read Gemini index checkpoint: {path}") from exc
    if not isinstance(state, dict) or any(
        state.get(key) != value for key, value in identity.items()
    ):
        raise RuntimeError(
            "The Gemini checkpoint does not match this database/model configuration. "
            "Use a new checkpoint and Qdrant path to start a separate index."
        )
    return state


def _identity(
    database: Path,
    source_signature: str | None,
    hadith_count: int,
    chapter_count: int,
    model_name: str,
) -> dict[str, Any]:
    stat = database.stat()
    return {
        "database": str(database.resolve()),
        "database_size": stat.st_size,
        "database_mtime_ns": stat.st_mtime_ns,
        "source_signature": source_signature,
        "hadith_count": hadith_count,
        "chapter_count": chapter_count,
        "model": model_name,
        "dimensions": DIMENSIONS,
    }


def build(args: argparse.Namespace) -> None:
    settings = load_settings()
    bge_qdrant = project_path(settings["paths"]["qdrant"]).resolve()
    target_qdrant = args.qdrant.resolve()
    if target_qdrant == bge_qdrant:
        raise ValueError(
            "Refusing to overwrite the BGE Qdrant index; choose a separate --qdrant path."
        )
    if not args.database.is_file():
        raise FileNotFoundError(f"SQLite database not found: {args.database}")

    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        pass
    else:
        load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the project .env file or environment.")
    model_name = os.environ.get(
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-001",
    )
    embedder = GeminiEmbedder(
        api_key=api_key,
        model_name=model_name,
        dimensions=DIMENSIONS,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=args.batch_size,
    )

    started = time.monotonic()
    with SQLiteStore(args.database) as sqlite:
        hadith_count = sqlite.count()
        chapter_count = sqlite.chapter_count()
        if hadith_count == 0:
            raise RuntimeError("SQLite contains no Hadith records to index.")
        identity = _identity(
            args.database,
            sqlite.get_metadata("source_signature"),
            hadith_count,
            chapter_count,
            model_name,
        )
        state = _load_checkpoint(args.checkpoint, identity)
        qdrant = QdrantStore(
            target_qdrant,
            dimensions=DIMENSIONS,
            sparse=False,
        )
        try:
            qdrant.initialize()
            hadith_offset = int(state.get("next_hadith_offset", 0)) if state else 0
            chapter_offset = int(state.get("next_chapter_offset", 0)) if state else 0
            if not state and (qdrant.count("hadith") or qdrant.count("chapters")):
                raise RuntimeError(
                    "The target Gemini Qdrant path already contains points but has no "
                    "matching checkpoint; use a new --qdrant path."
                )
            if (
                qdrant.count("hadith") != hadith_offset
                or qdrant.count("chapters") != chapter_offset
            ):
                raise RuntimeError(
                    "Qdrant point counts do not match the checkpoint. "
                    "No existing points were deleted."
                )

            _write_checkpoint(
                args.checkpoint,
                {
                    **identity,
                    "next_hadith_offset": hadith_offset,
                    "next_chapter_offset": chapter_offset,
                },
            )
            while hadith_offset < hadith_count:
                rows = [
                    dict(row)
                    for row in sqlite.connection.execute(
                        "SELECT id, book, chapter_number, chapter_title_norm, "
                        "arabic_norm, grade_category FROM hadith "
                        "ORDER BY id LIMIT ? OFFSET ?",
                        (args.batch_size, hadith_offset),
                    )
                ]
                if not rows:
                    raise RuntimeError(
                        f"SQLite returned no rows at offset {hadith_offset}"
                    )
                texts = [
                    f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
                    for row in rows
                ]
                vectors = embedder.encode(texts)
                qdrant.upsert_hadith(rows, vectors)
                hadith_offset += len(rows)
                _write_checkpoint(
                    args.checkpoint,
                    {
                        **identity,
                        "next_hadith_offset": hadith_offset,
                        "next_chapter_offset": chapter_offset,
                    },
                )
                LOGGER.info(
                    "Indexed %s/%s Hadiths; checkpoint saved.",
                    hadith_offset,
                    hadith_count,
                )

            chapters = sqlite.chapters()
            while chapter_offset < chapter_count:
                batch = chapters[
                    chapter_offset : chapter_offset + args.batch_size
                ]
                if not batch:
                    raise RuntimeError(
                        f"SQLite returned no chapters at offset {chapter_offset}"
                    )
                vectors = embedder.encode(
                    [chapter["chapter_title_norm"] for chapter in batch]
                )
                qdrant.upsert_chapters(batch, vectors)
                chapter_offset += len(batch)
                _write_checkpoint(
                    args.checkpoint,
                    {
                        **identity,
                        "next_hadith_offset": hadith_offset,
                        "next_chapter_offset": chapter_offset,
                    },
                )
                LOGGER.info(
                    "Indexed %s/%s chapters; checkpoint saved.",
                    chapter_offset,
                    chapter_count,
                )

            if (
                qdrant.count("hadith") != hadith_count
                or qdrant.count("chapters") != chapter_count
            ):
                raise RuntimeError("Final SQLite/Qdrant point counts do not match.")
        finally:
            qdrant.close()

    LOGGER.info(
        "Gemini index complete: %s Hadiths, %s chapters, model %s, %s dimensions, "
        "%.1f seconds.",
        hadith_count,
        chapter_count,
        model_name,
        DIMENSIONS,
        time.monotonic() - started,
    )


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=project_path(settings["paths"]["database"]),
    )
    parser.add_argument(
        "--qdrant",
        type=Path,
        default=project_path("data/qdrant_gemini"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_path("data/gemini_index_checkpoint.json"),
    )
    parser.add_argument("--batch-size", type=int, default=MAX_BATCH_SIZE)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH_SIZE}")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    build(args)


if __name__ == "__main__":
    main()
