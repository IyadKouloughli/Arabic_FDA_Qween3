"""Embedding interfaces and BGE-M3 implementation."""

import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Embedder(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> list[dict[str, Any]]:
        """Return dense and sparse representations aligned with input texts."""

    def encode_queries(self, texts: list[str]) -> list[dict[str, Any]]:
        return self.encode(texts)

    def encode_documents(self, texts: list[str]) -> list[dict[str, Any]]:
        return self.encode(texts)


class BGEM3Embedder(Embedder):
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        max_length: int = 512,
        use_fp16: bool | None = None,
    ):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ModuleNotFoundError as exc:
            if exc.name != "FlagEmbedding":
                raise
            raise RuntimeError(
                "FlagEmbedding is required for BGE-M3. Install project requirements "
                "or use --sqlite-only to build the SQLite source database."
            ) from exc

        import torch

        fp16 = torch.cuda.is_available() if use_fp16 is None else use_fp16
        self.max_length = max_length
        self.model = BGEM3FlagModel(model_name, use_fp16=fp16)

    def encode(self, texts: list[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        output = self.model.encode(
            texts,
            batch_size=len(texts),
            max_length=self.max_length,
            return_dense=True,
            return_sparse=True,
        )
        dense = output["dense_vecs"]
        sparse = output["lexical_weights"]
        if len(dense) != len(texts) or len(sparse) != len(texts):
            raise RuntimeError(
                f"BGE-M3 returned {len(dense)} dense and {len(sparse)} sparse vectors "
                f"for {len(texts)} texts"
            )
        return [
            {"dense": vector.tolist(), "sparse": dict(weights)}
            for vector, weights in zip(dense, sparse)
        ]


class GeminiEmbedder(Embedder):
    """Google Gemini API embedder returning dense vectors only."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimensions: int = 768,
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 48,
        timeout: float = 60,
    ):
        if not api_key.strip():
            raise ValueError("A Gemini API key is required")
        if dimensions < 1 or batch_size < 1 or timeout <= 0:
            raise ValueError("dimensions, batch_size, and timeout must be positive")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", model_name):
            raise ValueError("model_name must be a Gemini model ID")
        self.api_key = api_key
        self.model_name = model_name
        self.dimensions = dimensions
        self.task_type = task_type
        self.batch_size = batch_size
        self.timeout = timeout

    def encode(self, texts: list[str]) -> list[dict[str, Any]]:
        embeddings: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            embeddings.extend(self._encode_batch(batch))
        return embeddings

    def _encode_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:batchEmbedContents"
        )
        requests = []
        for text in texts:
            request_body = {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self.dimensions,
            }
            if self.model_name == "gemini-embedding-2":
                request_body["content"] = {
                    "parts": [{"text": f"title: none | text: {text}"}]
                }
            else:
                request_body["taskType"] = self.task_type
            requests.append(request_body)
        body = {"requests": requests}
        req = Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Gemini embedding API returned HTTP {exc.code}: {detail}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError("Gemini returned an invalid embedding response")
        raw_embeddings = payload.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
            actual = (
                len(raw_embeddings)
                if isinstance(raw_embeddings, list)
                else "invalid response"
            )
            raise RuntimeError(
                f"Gemini returned {actual} embeddings; expected {len(texts)}"
            )

        result = []
        for index, item in enumerate(raw_embeddings):
            values = item.get("values") if isinstance(item, dict) else None
            if (
                not isinstance(values, list)
                or len(values) != self.dimensions
                or not all(isinstance(value, (int, float)) for value in values)
            ):
                raise RuntimeError(
                    f"Gemini returned an invalid embedding at batch position {index}"
                )
            result.append({"dense": [float(value) for value in values]})
        return result


class LocalE5SmallEmbedder(Embedder):
    """CPU-capable E5-small embedder with distinct query/document prefixes."""

    def __init__(
        self,
        model_name: str = "mzahran1/arabic-english-e5-small-retrieval",
        max_length: int = 256,
        batch_size: int = 8,
        device: str = "cpu",
    ):
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ModuleNotFoundError as exc:
            if exc.name not in {"torch", "transformers"}:
                raise
            raise RuntimeError(
                "torch and transformers are required for local E5 embeddings. "
                "Install the project requirements."
            ) from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.dimensions = int(self.model.config.hidden_size)

    def encode(self, texts: list[str]) -> list[dict[str, Any]]:
        return self._encode(texts, "")

    def encode_queries(self, texts: list[str]) -> list[dict[str, Any]]:
        return self._encode(texts, "query: ")

    def encode_documents(self, texts: list[str]) -> list[dict[str, Any]]:
        return self._encode(texts, "passage: ")

    def _encode(
        self,
        texts: list[str],
        prefix: str,
    ) -> list[dict[str, Any]]:
        if not texts:
            return []
        embeddings: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                [f"{prefix}{text}" for text in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {
                name: tensor.to(self.device)
                for name, tensor in encoded.items()
            }
            with self.torch.inference_mode():
                output = self.model(**encoded)
                token_embeddings = output.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(
                    token_embeddings.dtype
                )
                pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(
                    dim=1
                ).clamp(min=1)
                normalized = self.torch.nn.functional.normalize(
                    pooled,
                    p=2,
                    dim=1,
                )
            vectors = normalized.cpu().tolist()
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Local E5 returned {len(vectors)} vectors for {len(batch)} texts"
                )
            if any(len(vector) != self.dimensions for vector in vectors):
                raise RuntimeError(
                    f"Local E5 returned vectors with an unexpected dimension "
                    f"(expected {self.dimensions})"
                )
            embeddings.extend(
                {"dense": [float(value) for value in vector]}
                for vector in vectors
            )
        return embeddings


class HashingEmbedder(Embedder):
    """Deterministic local smoke-test embedder; not a semantic BGE replacement."""

    def __init__(self, dimensions: int = 1024):
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> list[dict[str, Any]]:
        import hashlib
        import math

        result = []
        for text in texts:
            terms = text.casefold().split()
            counts = Counter(terms)
            dense = [0.0] * self.dimensions
            sparse: dict[int, float] = {}
            for term, count in counts.items():
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest, "little") % self.dimensions
                sign = 1.0 if digest[0] & 1 else -1.0
                dense[index] += sign * (1.0 + math.log(count))
                sparse[index] = sparse.get(index, 0.0) + float(count)
            norm = math.sqrt(sum(value * value for value in dense)) or 1.0
            result.append(
                {
                    "dense": [value / norm for value in dense],
                    "sparse": sparse,
                }
            )
        return result
