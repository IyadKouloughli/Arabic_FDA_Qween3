"""Reranker interface and BGE cross-encoder implementation."""

import math
from abc import ABC, abstractmethod
from typing import Any


class Reranker(ABC):
    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage, in input order."""


class BGEReranker(Reranker):
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as exc:
            raise RuntimeError(
                "FlagEmbedding is required for BGE reranking. Install project requirements."
            ) from exc
        self.model = FlagReranker(model_name, use_fp16=self._has_cuda())

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [[query, passage] for passage in passages]
        scores: Any = self.model.compute_score(pairs, normalize=False)
        if isinstance(scores, (int, float)):
            scores = [scores]
        return [float(score) for score in scores]


class LocalMiniLMReranker(Reranker):
    """CPU-capable local cross-encoder for Arabic/English passages."""

    def __init__(
        self,
        model_name: str = "mzahran1/arabic-english-reranker-mminilm",
        max_length: int = 512,
        batch_size: int = 8,
        device: str = "cpu",
    ):
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ModuleNotFoundError as exc:
            if exc.name not in {"torch", "transformers"}:
                raise
            raise RuntimeError(
                "torch and transformers are required for local reranking. "
                "Install the project requirements."
            ) from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            encoded = self.tokenizer(
                [query] * len(batch),
                batch,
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
                logits = self.model(**encoded).logits
            scores.extend(self._scores_from_logits(logits))
        if len(scores) != len(passages):
            raise RuntimeError(
                f"Local reranker returned {len(scores)} scores for {len(passages)} passages"
            )
        return scores

    @staticmethod
    def _scores_from_logits(logits: Any) -> list[float]:
        values = logits.detach().cpu().tolist()
        if not isinstance(values, list) or any(
            not isinstance(row, list) or not row for row in values
        ):
            raise RuntimeError("Local reranker returned invalid classification logits")
        label_count = len(values[0])
        if any(len(row) != label_count for row in values):
            raise RuntimeError("Local reranker returned inconsistent logit dimensions")
        if label_count == 1:
            return [float(row[0]) for row in values]
        if label_count == 2:
            return [
                1.0 / (1.0 + math.exp(max(-80.0, min(80.0, row[0] - row[1]))))
                for row in values
            ]
        raise RuntimeError(
            f"Local reranker returned {label_count} labels; expected one or two"
        )
