"""Sentence-transformers bi-encoder with normalised vectors and a query cache."""

from __future__ import annotations

import os

import numpy as np

# Quiet, single-process CPU defaults; set before the model loads.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Encoder:
    """Wraps a BGE model. Vectors are L2-normalised, so dot product = cosine.

    `query_prefix` is BGE's retrieval instruction: it is added to queries (`query`,
    `warm`) but never to documents (`encode`), as the BGE authors recommend. The cache
    is keyed by the raw query text.
    """

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        query_prefix: str = "",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.device = device
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    @property
    def model(self):  # noqa: ANN201 - SentenceTransformer, imported lazily
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode many texts (no caching; used for table documents)."""
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def warm(self, texts: list[str]) -> None:
        """Batch-encode query texts into the cache (much faster than one by one)."""
        todo = sorted({t for t in texts if t and t not in self._cache})
        if todo:
            vecs = self.encode([self.query_prefix + t for t in todo])
            for text, vec in zip(todo, vecs, strict=True):
                self._cache[text] = vec

    def query(self, text: str) -> np.ndarray:
        """Cached vector for one query string (prefix added before encoding)."""
        if text not in self._cache:
            self._cache[text] = self.encode([self.query_prefix + text])[0]
        return self._cache[text]
