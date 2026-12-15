"""Compare retrieval channels on the record-linked evaluation JSONL."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.embedder import BGEM3Embedder
from hadith_rag.normalize import normalize_ar
from hadith_rag.reranker import BGEReranker
from hadith_rag.retrieval import reciprocal_rank_fusion
from hadith_rag.settings import load_settings, project_path
from hadith_rag.store_qdrant import QdrantStore
from hadith_rag.store_sqlite import SQLiteStore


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=project_path("data/eval_queries_v1.jsonl"))
    parser.add_argument("--output", type=Path, default=project_path("reports/eval_results_v1.md"))
    parser.add_argument("--limit", type=int, default=0, help="Optional limit; 0 means all")
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Evaluation set not found: {args.input}; run generate_eval_queries_v1.py")
    settings = load_settings()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    embedder = BGEM3Embedder(
        model_name=settings["models"]["embedder"],
        max_length=int(settings["models"]["max_input_tokens"]),
    )
    reranker = BGEReranker(model_name=settings["models"]["reranker"])
    database_path = project_path(settings["paths"]["database"])
    qdrant_path = project_path(settings["paths"]["qdrant"])
    with SQLiteStore(database_path) as sqlite:
        qdrant = QdrantStore(qdrant_path, int(settings["models"]["embedding_dimensions"]))
        try:
            results: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
            chapter_lookups: list[float] = []
            for sample in rows:
                if sample["type"] == "chapter_list":
                    book = sample["filters"]["book"]
                    title = normalize_ar(sample["filters"]["chapter"] or "")
                    matching_chapter = next(
                        (
                            chapter for chapter in sqlite.chapters(book)
                            if chapter["chapter_title_norm"] == title
                        ),
                        None,
                    )
                    correct = False
                    if matching_chapter:
                        matched_hadiths = sqlite.list_by_chapter(
                            matching_chapter["book"],
                            matching_chapter["chapter_number"],
                            3,
                        )
                        correct = bool(matched_hadiths) and all(
                            row["book"] == book
                            and row["chapter_number"] == matching_chapter["chapter_number"]
                            for row in matched_hadiths
                        )
                    chapter_lookups.append(float(correct))
                    continue
                query = normalize_ar(sample["hadith_text"] or "")
                filters = sample.get("filters", {})
                vector = embedder.encode([query])[0]
                dense = qdrant.search_dense(
                    vector["dense"], 50, filters.get("book")
                )
                sparse = qdrant.search_sparse(
                    vector["sparse"], 50, filters.get("book")
                )
                fts = sqlite.search_fts(query, 50, filters.get("book"))
                if not fts:
                    fts = sqlite.search_substring(query, 50, filters.get("book"))
                target_ids = set(sample.get("expected_ids") or [sample["expected_id"]])
                channel_lists = {
                    "dense": dense,
                    "sparse": sparse,
                    "hybrid_rrf": reciprocal_rank_fusion(
                        [dense, sparse, fts], k=60, keep=30
                    ),
                }
                for name, ranked in channel_lists.items():
                    ids = [record_id for record_id, _score in ranked]
                    results[name].append(_metrics(ids, target_ids))

                fused_ids = [record_id for record_id, _score in channel_lists["hybrid_rrf"]]
                candidates = sqlite.get_many(fused_ids)
                by_id = {int(row["id"]): row for row in candidates}
                candidates = [by_id[record_id] for record_id in fused_ids if record_id in by_id]
                if candidates:
                    passages = [
                        f"{row['chapter_title_norm']} {row['arabic_norm']}".strip()
                        for row in candidates
                    ]
                    scores = reranker.score(query, passages)
                    ranked = [
                        int(row["id"])
                        for row, _score in sorted(
                            zip(candidates, scores),
                            key=lambda pair: (-pair[1], int(pair[0]["id"])),
                        )
                    ]
                    results["hybrid_reranked"].append(_metrics(ranked, target_ids))

        finally:
            qdrant.close()

    report = [
        "# Hadith retrieval evaluation",
        "",
        f"- Evaluation queries loaded: {len(rows)}",
        f"- Chapter-list direct-lookup accuracy: {sum(chapter_lookups) / len(chapter_lookups) if chapter_lookups else 0.0:.3f} ({len(chapter_lookups)} queries)",
        "- Recall@1/5/10 and MRR are computed against source-record ids; chapter-list queries use direct SQL lookup.",
        "- This generated set is deterministic and record-linked. The paraphrase-prompt rows are templates, not human-verified paraphrases; review/replace them before treating these metrics as a semantic benchmark.",
        "",
        "| Method | Queries | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("dense", "sparse", "hybrid_rrf", "hybrid_reranked"):
        recall_1, recall_5, recall_10, mrr = _aggregate(results[name])
        report.append(
            f"| {name} | {len(results[name])} | {recall_1:.3f} | "
            f"{recall_5:.3f} | {recall_10:.3f} | {mrr:.3f} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(args.output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
