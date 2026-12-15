"""Send a small, read-only embedding sample to Google's Gemini API."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.embedder import GeminiEmbedder
from hadith_rag.settings import load_settings, project_path
from hadith_rag.store_sqlite import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    settings = load_settings()
    parser.add_argument(
        "--database",
        type=Path,
        default=project_path(settings["paths"]["database"]),
    )
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--dimensions", type=int, default=768)
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        pass
    else:
        load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY in the environment or project .env file before running."
        )
    model_name = args.model or os.environ.get(
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-001",
    )
    if not args.database.is_file():
        raise FileNotFoundError(f"SQLite database not found: {args.database}")

    with SQLiteStore(args.database) as sqlite:
        rows = sqlite.connection.execute(
            "SELECT chapter_title_norm, arabic_norm FROM hadith ORDER BY id LIMIT ?",
            (args.limit,),
        ).fetchall()
    if len(rows) != args.limit:
        raise RuntimeError(
            f"Requested {args.limit} sample rows but found only {len(rows)}"
        )

    texts = [
        f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
        for row in rows
    ]
    embedder = GeminiEmbedder(
        api_key=api_key,
        model_name=model_name,
        dimensions=args.dimensions,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=args.limit,
    )
    vectors = embedder.encode(texts)
    if len(vectors) != args.limit:
        raise RuntimeError(
            f"Received {len(vectors)} vectors for {args.limit} sample Hadiths"
        )

    print(
        f"Gemini API pilot succeeded with {model_name}: "
        f"{len(vectors)} separate vectors, "
        f"{len(vectors[0]['dense'])} dimensions. "
        "No database or Qdrant files were changed."
    )


if __name__ == "__main__":
    main()
