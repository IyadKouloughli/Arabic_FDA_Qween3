"""Interactive and one-shot Arabic Hadith RAG command line interface."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from hadith_rag.compose import compose
from hadith_rag.embedder import BGEM3Embedder, LocalE5SmallEmbedder
from hadith_rag.generator import GroundedAnswerGenerator
from hadith_rag.llm_client import OpenAICompatibleClient
from hadith_rag.reranker import BGEReranker, LocalMiniLMReranker
from hadith_rag.retrieval import RetrievalService
from hadith_rag.router import Router
from hadith_rag.settings import PROJECT_ROOT, load_settings, project_path
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore

LOGGER = logging.getLogger("hadith_rag")


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        LOGGER.info("python-dotenv is not installed; reading environment variables only.")


def _load_books() -> list[str]:
    path = PROJECT_ROOT / "config" / "book_aliases.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    books = data["canonical_books"]
    if not books or len(books) != len(set(books)):
        raise ValueError(f"Invalid canonical book list in {path}")
    return books


def _make_services(args: argparse.Namespace):
    settings = load_settings()
    _load_env()
    database_path = args.database or project_path(settings["paths"]["database"])
    if not database_path.is_file():
        raise FileNotFoundError(
            f"SQLite database not found: {database_path}. Run scripts\\build_index.py first."
        )
    sqlite = SQLiteStore(database_path)

    qdrant = None
    embedder = None
    reranker = None
    local_backend = args.backend == "local-e5"
    qdrant_setting = (
        settings["paths"]["qdrant_local_e5"]
        if local_backend
        else settings["paths"]["qdrant"]
    )
    qdrant_path = args.qdrant or project_path(qdrant_setting)
    if local_backend and not args.lexical_only and not qdrant_path.is_dir():
        raise FileNotFoundError(
            f"Local E5 index not found: {qdrant_path}. "
            "Run scripts\\build_local_e5_index.py first."
        )
    if not args.lexical_only and qdrant_path.is_dir():
        try:
            dimensions = int(
                settings["models"]["local_e5_dimensions"]
                if local_backend
                else settings["models"]["embedding_dimensions"]
            )
            candidate_store = QdrantStore(
                qdrant_path,
                dimensions=dimensions,
                sparse=not local_backend,
            )
            names = {item.name for item in candidate_store.client.get_collections().collections}
            if "hadith" in names and candidate_store.count("hadith") > 0:
                qdrant = candidate_store
                if local_backend:
                    embedder = LocalE5SmallEmbedder(
                        model_name=settings["models"]["local_e5_embedder"],
                        max_length=int(settings["models"]["local_e5_max_input_tokens"]),
                        batch_size=int(settings["models"]["local_e5_batch_size"]),
                    )
                    reranker = LocalMiniLMReranker(
                        model_name=settings["models"]["local_e5_reranker"],
                        max_length=int(settings["models"]["local_e5_reranker_max_tokens"]),
                        batch_size=int(settings["models"]["local_e5_batch_size"]),
                    )
                else:
                    embedder = BGEM3Embedder(
                        model_name=settings["models"]["embedder"],
                        max_length=int(settings["models"]["max_input_tokens"]),
                    )
                    reranker = BGEReranker(model_name=settings["models"]["reranker"])
            else:
                candidate_store.close()
                if local_backend:
                    raise RuntimeError(
                        f"Local E5 index contains no Hadith vectors: {qdrant_path}"
                    )
        except RuntimeError as exc:
            if local_backend:
                raise
            LOGGER.warning("%s Falling back to exact/FTS text retrieval.", exc)

    router_model = os.getenv(
        "LLM_ROUTER_MODEL", settings["router"]["model"]
    )
    router_base_url = (
        os.getenv("LLM_BASE_URL") or settings["router"].get("base_url")
    )
    client = OpenAICompatibleClient(
        model=router_model,
        base_url=router_base_url,
    )
    router = Router(
        client=client,
        canonical_books=_load_books(),
        confidence_min=float(settings["router"]["confidence_min"]),
        confidence_retrieve=float(settings["router"]["confidence_retrieve"]),
    )
    generation_settings = settings["generation"]
    generation_client = OpenAICompatibleClient(
        model=os.getenv(
            "LLM_GENERATION_MODEL", generation_settings["model"]
        ),
        base_url=(
            os.getenv("LLM_BASE_URL")
            or generation_settings.get("base_url")
        ),
    )
    answer_generator = GroundedAnswerGenerator(
        generation_client,
        max_output_tokens=int(generation_settings["max_output_tokens"]),
        temperature=float(generation_settings["temperature"]),
    )
    retrieval = RetrievalService(
        sqlite,
        embedder=embedder,
        reranker=reranker,
        qdrant=qdrant,
        settings=settings,
    )
    return sqlite, qdrant, router, retrieval, answer_generator


def run_detailed(
    query: str,
    router: Router,
    retrieval_service: RetrievalService,
    answer_generator: GroundedAnswerGenerator | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    routed = router.route(query, history=history) if history else router.route(query)
    gate = router.gate(routed)
    if gate == "ask":
        answer = routed.clarification_question or "يرجى توضيح طلبك."
        result: dict[str, Any] = {
            "status": "clarification_gate",
            "message": answer,
        }
    else:
        result = retrieval_service.retrieve(routed)
        is_list = (
            "list_by_book" in routed.intents
            or "list_by_chapter" in routed.intents
        )
        if (
            answer_generator
            and "explain" in routed.intents
            and not is_list
            and result.get("status") == "matched"
            and result.get("results")
        ):
            generated_answer = answer_generator.generate(query, routed, result)
            source_answer = compose(routed, result)
            answer = "\n\n".join(
                part for part in (generated_answer, source_answer) if part
            )
        else:
            answer = compose(routed, result)
    return {
        "routed": routed,
        "gate": gate,
        "retrieval": result,
        "answer": answer,
    }


def run_one(
    query: str,
    router: Router,
    retrieval_service: RetrievalService,
    debug: bool = False,
    answer_generator: GroundedAnswerGenerator | None = None,
) -> str:
    details = run_detailed(
        query,
        router,
        retrieval_service,
        answer_generator,
    )
    routed = details["routed"]
    result = details["retrieval"]
    if debug:
        print(
            json.dumps(
                {
                    "router": routed.model_dump()
                    if hasattr(routed, "model_dump")
                    else routed.dict(),
                    "confidence_gate": details["gate"],
                    "retrieval": result.get("debug", {}),
                    "retrieval_status": result.get("status"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
    return details["answer"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Run a single Arabic query and exit")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Do not load BGE/Qdrant; use SQLite exact and FTS retrieval only",
    )
    parser.add_argument("--database", type=Path)
    parser.add_argument("--qdrant", type=Path)
    parser.add_argument(
        "--backend",
        choices=("bge", "local-e5"),
        default="bge",
        help="Embedding/reranking models and vector index to use",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    sqlite, qdrant, router, retrieval, answer_generator = _make_services(args)
    try:
        if args.query:
            print(
                run_one(
                    args.query,
                    router,
                    retrieval,
                    args.debug,
                    answer_generator,
                )
            )
            return
        print("مساعد الأحاديث المحلي. اكتب «خروج» لإنهاء المحادثة.")
        while True:
            try:
                query = input("\nسؤالك: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if query.casefold() in {"خروج", "exit", "quit"}:
                break
            if not query:
                continue
            try:
                print(
                    run_one(
                        query,
                        router,
                        retrieval,
                        args.debug,
                        answer_generator,
                    )
                )
            except (ValueError, RuntimeError) as exc:
                LOGGER.error("تعذر معالجة الطلب: %s", exc)
    finally:
        sqlite.close()
        if qdrant:
            qdrant.close()


if __name__ == "__main__":
    main()
