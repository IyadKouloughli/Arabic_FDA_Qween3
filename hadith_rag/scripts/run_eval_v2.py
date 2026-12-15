"""Evaluate v2 Hadith queries against a local Hadith/Qdrant index."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.embedder import BGEM3Embedder, Embedder, LocalE5SmallEmbedder
from hadith_rag.normalize import normalize_ar
from hadith_rag.reranker import BGEReranker, LocalMiniLMReranker
from hadith_rag.retrieval import RetrievalService, reciprocal_rank_fusion
from hadith_rag.router import RoutedQuery
from hadith_rag.settings import load_settings, project_path
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore

METHODS = (
    "dense",
    "bge_sparse",
    "sqlite_word_bm25",
    "sqlite_trigram_bm25",
    "exact_substring",
    "hybrid_rrf",
    "hybrid_reranked",
)


def _metrics(ranked: list[int], expected: set[int]) -> tuple[float, float, float, float]:
    if not expected:
        return 0.0, 0.0, 0.0, 0.0
    recall_1 = float(bool(set(ranked[:1]) & expected))
    recall_5 = float(bool(set(ranked[:5]) & expected))
    recall_10 = float(bool(set(ranked[:10]) & expected))
    reciprocal_rank = next(
        (1.0 / rank for rank, record_id in enumerate(ranked, start=1) if record_id in expected),
        0.0,
    )
    return recall_1, recall_5, recall_10, reciprocal_rank


def _aggregate(
    values: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    return tuple(
        sum(item[column] for item in values) / len(values)
        for column in range(4)
    )


def _read_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[:limit] if limit else rows


def _validate_retrieval_gold(rows: list[dict[str, Any]]) -> None:
    unresolved = []
    malformed = []
    for row in rows:
        if "retrieval" not in row.get("checks", []):
            continue
        gold = row.get("gold")
        if not isinstance(gold, dict):
            malformed.append(row.get("id", "unknown"))
        elif "expected_ids" not in gold and not gold.get("broken"):
            unresolved.append(row.get("id", "unknown"))
    if malformed:
        raise ValueError(f"Retrieval rows missing gold objects: {', '.join(malformed[:10])}")
    if unresolved:
        raise ValueError(
            "Retrieval gold is unresolved. Run scripts/validate_eval_gold.py first; "
            f"examples: {', '.join(unresolved[:10])}"
        )


def _evaluate_chapter(
    sample: dict[str, Any],
    sqlite: SQLiteStore,
) -> tuple[list[int], set[int]]:
    expected = sample["expected"]
    gold_ids = {int(record_id) for record_id in sample["gold"]["expected_ids"]}
    routed = RoutedQuery(
        intents=["list_by_chapter"],
        filters=expected.get("filters", {}),
        limit=int(expected.get("limit") or 3),
        confidence=0.9,
    )
    result = RetrievalService(sqlite).retrieve(routed)
    ids = [
        int(item["record"]["id"])
        for item in result.get("results", [])
    ]
    return ids, gold_ids


def _precompute_local_query_vectors(
    rows: list[dict[str, Any]],
    embedder: Embedder,
) -> dict[str, dict[str, Any]]:
    queries = {
        normalize_ar(sample["expected"].get("hadith_text") or "")
        for sample in rows
        if not sample["gold"].get("broken")
        and sample["gold"].get("expected_ids")
        and not sample["category"].startswith("list_by_chapter")
    } - {""}
    ordered_queries = sorted(queries)
    vectors = embedder.encode_queries(ordered_queries)
    if len(vectors) != len(ordered_queries):
        raise RuntimeError(
            f"Local E5 returned {len(vectors)} query vectors for "
            f"{len(ordered_queries)} unique evaluation queries"
        )
    return dict(zip(ordered_queries, vectors))


def _report(
    rows: list[dict[str, Any]],
    method_results: dict[str, list[tuple[float, float, float, float]]],
    category_results: dict[str, dict[str, list[tuple[float, float, float, float]]]],
    chapter_results: dict[str, list[bool]],
    broken_count: int,
    empty_query_count: int,
) -> str:
    report = [
        "# Hadith retrieval evaluation",
        "",
        f"- Evaluation rows loaded: {len(rows)}",
        f"- Hadith-text retrieval queries scored: "
        f"{sum(len(values) for values in method_results.values()) // len(METHODS)}",
        f"- Chapter-list queries scored: "
        f"{sum(len(values) for values in chapter_results.values())}",
        f"- Broken gold rows excluded: {broken_count}",
        f"- Empty normalized Hadith queries skipped: {empty_query_count}",
        "- User query strings remain untouched; extracted Hadith text and chapter "
        "filters are normalized with `normalize_ar` at retrieval time.",
        "- Manually written meaning/misremembered queries still need human review. "
        "Broad anchor gold accepts any of its matched source records.",
        "- `bge_sparse` is the learned Qdrant sparse-vector channel; SQLite "
        "word-BM25, trigram-BM25, and exact-substring channels are measured separately.",
        "",
        "## Hadith text retrieval",
        "",
        "| Method | Queries | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in METHODS:
        recall_1, recall_5, recall_10, mrr = _aggregate(method_results[name])
        report.append(
            f"| {name} | {len(method_results[name])} | {recall_1:.3f} | "
            f"{recall_5:.3f} | {recall_10:.3f} | {mrr:.3f} |"
        )

    report.extend(
        [
            "",
            "## Hadith text results by category",
            "",
            "| Category | Method | Queries | Recall@1 | Recall@5 | Recall@10 | MRR |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for category in sorted(category_results):
        for method in METHODS:
            values = category_results[category][method]
            if not values:
                continue
            recall_1, recall_5, recall_10, mrr = _aggregate(values)
            report.append(
                f"| {category} | {method} | {len(values)} | {recall_1:.3f} | "
                f"{recall_5:.3f} | {recall_10:.3f} | {mrr:.3f} |"
            )

    report.extend(
        [
            "",
            "## Chapter-list direct lookup",
            "",
            "| Category | Queries | Correct chapter result |",
            "|---|---:|---:|",
        ]
    )
    for category, values in sorted(chapter_results.items()):
        accuracy = sum(values) / len(values) if values else 0.0
        report.append(f"| {category} | {len(values)} | {accuracy:.3f} |")
    return "\n".join(report) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_path("data/eval_queries_resolved.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Report path (defaults to a backend-specific report)",
    )
    parser.add_argument(
        "--backend",
        choices=("bge", "local-e5"),
        default="bge",
        help="Embedding/reranking models and vector index to evaluate",
    )
    parser.add_argument("--qdrant", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit; 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Resolved evaluation set not found: {args.input}; "
            "run scripts/validate_eval_gold.py first"
        )

    rows = _read_rows(args.input, args.limit)
    retrieval_rows = [row for row in rows if "retrieval" in row.get("checks", [])]
    _validate_retrieval_gold(retrieval_rows)
    settings = load_settings()
    local_backend = args.backend == "local-e5"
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
        dimensions = int(settings["models"]["local_e5_dimensions"])
        qdrant_path = args.qdrant or project_path(
            settings["paths"]["qdrant_local_e5"]
        )
        default_output = project_path("reports/eval_results_local_e5.md")
    else:
        embedder = BGEM3Embedder(
            model_name=settings["models"]["embedder"],
            max_length=int(settings["models"]["max_input_tokens"]),
        )
        reranker = BGEReranker(model_name=settings["models"]["reranker"])
        dimensions = int(settings["models"]["embedding_dimensions"])
        qdrant_path = args.qdrant or project_path(settings["paths"]["qdrant"])
        default_output = project_path("reports/eval_results.md")
    if not qdrant_path.is_dir():
        raise FileNotFoundError(f"Qdrant index not found: {qdrant_path}")
    output_path = args.output or default_output
    database_path = project_path(settings["paths"]["database"])
    local_query_vectors = (
        _precompute_local_query_vectors(retrieval_rows, embedder)
        if local_backend
        else {}
    )

    method_results: dict[str, list[tuple[float, float, float, float]]] = {
        name: [] for name in METHODS
    }
    category_results: dict[
        str, dict[str, list[tuple[float, float, float, float]]]
    ] = defaultdict(lambda: {name: [] for name in METHODS})
    chapter_results: dict[str, list[bool]] = defaultdict(list)
    broken_count = 0
    empty_query_count = 0

    with SQLiteStore(database_path) as sqlite:
        qdrant = QdrantStore(
            qdrant_path,
            dimensions,
            sparse=not local_backend,
        )
        try:
            for sample in retrieval_rows:
                gold = sample["gold"]
                if gold.get("broken") or not gold.get("expected_ids"):
                    broken_count += 1
                    continue
                category = sample["category"]
                if category.startswith("list_by_chapter"):
                    ids, expected_ids = _evaluate_chapter(sample, sqlite)
                    chapter_results[category].append(
                        bool(ids) and all(record_id in expected_ids for record_id in ids)
                    )
                    continue

                query = normalize_ar(sample["expected"].get("hadith_text") or "")
                if not query:
                    empty_query_count += 1
                    continue
                filters = sample["expected"].get("filters", {})
                book = filters.get("book")
                grade = filters.get("grade")
                if local_backend:
                    vector = local_query_vectors[query]
                else:
                    vector = embedder.encode_queries([query])[0]
                dense = qdrant.search_dense(vector["dense"], 50, book, grade)
                bge_sparse = (
                    qdrant.search_sparse(vector["sparse"], 50, book, grade)
                    if "sparse" in vector
                    else []
                )
                word_bm25 = (
                    sqlite.search_word_fts(query, 50, book, grade)
                    if settings["retrieval"].get("word_fts_enabled", True)
                    else []
                )
                trigram_bm25 = (
                    sqlite.search_fts(query, 50, book, grade)
                    if settings["retrieval"].get("fts_enabled", True)
                    else []
                )
                exact_substring = sqlite.search_substring(
                    query, 50, book, grade
                )
                ranked_lists = [dense]
                if bge_sparse:
                    ranked_lists.append(bge_sparse)
                if word_bm25:
                    ranked_lists.append(word_bm25)
                if trigram_bm25:
                    ranked_lists.append(trigram_bm25)
                if exact_substring:
                    ranked_lists.append(exact_substring)
                fused = reciprocal_rank_fusion(
                    ranked_lists,
                    k=int(settings["retrieval"]["rrf_k"]),
                    keep=int(settings["retrieval"]["rrf_keep"]),
                )
                target_ids = {int(record_id) for record_id in gold["expected_ids"]}
                ranked_channels = {
                    "dense": [record_id for record_id, _ in dense],
                    "bge_sparse": [record_id for record_id, _ in bge_sparse],
                    "sqlite_word_bm25": [
                        record_id for record_id, _ in word_bm25
                    ],
                    "sqlite_trigram_bm25": [
                        record_id for record_id, _ in trigram_bm25
                    ],
                    "exact_substring": [
                        record_id for record_id, _ in exact_substring
                    ],
                    "hybrid_rrf": [record_id for record_id, _ in fused],
                }
                candidates = sqlite.get_many(ranked_channels["hybrid_rrf"])
                by_id = {int(row["id"]): row for row in candidates}
                candidates = [
                    by_id[record_id]
                    for record_id in ranked_channels["hybrid_rrf"]
                    if record_id in by_id
                ]
                if candidates:
                    passages = [
                        f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
                        for row in candidates
                    ]
                    scores = reranker.score(query, passages)
                    if len(scores) != len(candidates):
                        raise RuntimeError(
                            "Reranker returned a different number of scores than passages"
                        )
                    ranked_channels["hybrid_reranked"] = [
                        int(row["id"])
                        for row, _ in sorted(
                            zip(candidates, scores),
                            key=lambda pair: (-pair[1], int(pair[0]["id"])),
                        )
                    ]
                else:
                    ranked_channels["hybrid_reranked"] = []

                for method in METHODS:
                    metrics = _metrics(ranked_channels[method], target_ids)
                    method_results[method].append(metrics)
                    category_results[category][method].append(metrics)
        finally:
            qdrant.close()

    report = _report(
        rows,
        method_results,
        category_results,
        chapter_results,
        broken_count,
        empty_query_count,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved evaluation report to {output_path}")


if __name__ == "__main__":
    main()
