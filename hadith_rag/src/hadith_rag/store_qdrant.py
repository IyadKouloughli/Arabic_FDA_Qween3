"""Qdrant local vector index for Hadith and chapter retrieval."""

from pathlib import Path
from typing import Any


class QdrantStore:
    def __init__(
        self,
        path: str | Path,
        dimensions: int = 1024,
        sparse: bool = True,
    ):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("qdrant-client is required for vector retrieval") from exc

        self.client = QdrantClient(path=str(path))
        self.dimensions = dimensions
        self.sparse = sparse
        self._models = None

    @property
    def models(self):
        if self._models is None:
            from qdrant_client import models

            self._models = models
        return self._models

    def initialize(self, reset: bool = False) -> None:
        models = self.models
        collections = {item.name for item in self.client.get_collections().collections}
        dense_vectors = {"dense": models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE)}
        for name in ("hadith", "chapters"):
            if name in collections and reset:
                self.client.delete_collection(name)
                collections.remove(name)
        if "hadith" not in collections:
            options = {
                "collection_name": "hadith",
                "vectors_config": dense_vectors,
            }
            if self.sparse:
                options["sparse_vectors_config"] = {
                    "sparse": models.SparseVectorParams()
                }
            self.client.create_collection(**options)
        if "chapters" not in collections:
            self.client.create_collection(
                collection_name="chapters",
                vectors_config=dense_vectors,
            )
        for collection in ("hadith", "chapters"):
            self.client.create_payload_index(
                collection_name=collection,
                field_name="book",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        for field in ("grade_category", "chapter_number", "id"):
            self.client.create_payload_index(
                collection_name="hadith",
                field_name=field,
                field_schema=(
                    models.PayloadSchemaType.KEYWORD
                    if field == "grade_category"
                    else models.PayloadSchemaType.INTEGER
                ),
            )
        self.client.create_payload_index(
            collection_name="chapters",
            field_name="chapter_number",
            field_schema=models.PayloadSchemaType.INTEGER,
        )

    def upsert_hadith(self, rows: list[dict[str, Any]], embeddings: list[dict[str, Any]]) -> None:
        if len(rows) != len(embeddings):
            raise ValueError("Hadith row and embedding counts differ")
        models = self.models
        points = []
        for row, embedding in zip(rows, embeddings):
            vectors = {"dense": embedding["dense"]}
            if self.sparse:
                sparse = embedding.get("sparse")
                if sparse is None:
                    raise ValueError("Sparse embeddings are required for this Qdrant store")
                vectors["sparse"] = models.SparseVector(
                    indices=[int(index) for index in sparse],
                    values=[float(value) for value in sparse.values()],
                )
            points.append(
                models.PointStruct(
                    id=int(row["id"]),
                    vector=vectors,
                    payload={
                        "id": int(row["id"]),
                        "book": row["book"],
                        "chapter_number": row["chapter_number"],
                        "grade_category": row["grade_category"],
                    },
                )
            )
        self.client.upsert(collection_name="hadith", points=points, wait=True)

    def upsert_chapters(
        self,
        chapters: list[dict[str, Any]],
        embeddings: list[dict[str, Any]],
    ) -> None:
        if len(chapters) != len(embeddings):
            raise ValueError("Chapter row and embedding counts differ")
        models = self.models
        points = [
            models.PointStruct(
                id=int(chapter["chapter_id"]),
                vector={"dense": embedding["dense"]},
                payload={
                    "chapter_id": int(chapter["chapter_id"]),
                    "book": chapter["book"],
                    "chapter_number": chapter["chapter_number"],
                },
            )
            for chapter, embedding in zip(chapters, embeddings)
        ]
        if points:
            self.client.upsert(collection_name="chapters", points=points, wait=True)

    @staticmethod
    def _filter(book: str | None = None, grade_category: str | None = None):
        from qdrant_client import models

        conditions = []
        if book:
            conditions.append(models.FieldCondition(key="book", match=models.MatchValue(value=book)))
        if grade_category:
            conditions.append(
                models.FieldCondition(
                    key="grade_category",
                    match=models.MatchValue(value=grade_category),
                )
            )
        return models.Filter(must=conditions) if conditions else None

    @staticmethod
    def _hits(response: Any) -> list[tuple[int, float]]:
        return [
            (int(point.payload["id"]), float(point.score))
            for point in response.points
            if point.payload and "id" in point.payload
        ]

    def search_dense(
        self,
        vector: list[float],
        limit: int = 50,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> list[tuple[int, float]]:
        response = self.client.query_points(
            collection_name="hadith",
            query=vector,
            using="dense",
            query_filter=self._filter(book, grade_category),
            limit=limit,
            with_payload=True,
        )
        return self._hits(response)

    def search_sparse(
        self,
        sparse: dict[Any, Any],
        limit: int = 50,
        book: str | None = None,
        grade_category: str | None = None,
    ) -> list[tuple[int, float]]:
        models = self.models
        query = models.SparseVector(
            indices=[int(index) for index in sparse],
            values=[float(value) for value in sparse.values()],
        )
        response = self.client.query_points(
            collection_name="hadith",
            query=query,
            using="sparse",
            query_filter=self._filter(book, grade_category),
            limit=limit,
            with_payload=True,
        )
        return self._hits(response)

    def search_chapters(
        self,
        vector: list[float],
        limit: int = 50,
        book: str | None = None,
    ) -> list[tuple[int, float]]:
        response = self.client.query_points(
            collection_name="chapters",
            query=vector,
            using="dense",
            query_filter=self._filter(book=book),
            limit=limit,
            with_payload=True,
        )
        return [
            (int(point.payload["chapter_id"]), float(point.score))
            for point in response.points
            if point.payload and "chapter_id" in point.payload
        ]

    def count(self, collection_name: str = "hadith") -> int:
        return int(self.client.count(collection_name=collection_name, exact=True).count)

    def close(self) -> None:
        self.client.close()
