"""Sentence-transformers bi-encoder with normalised vectors and a query cache."""

from __future__ import annotations

import os

import numpy as np

# Quiet, single-process CPU defaults; set before the model loads.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Encoder:
    """Wraps a BGE model. Vectors are L2-normalised, so dot product = cosine."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    @property
    def model(self):  # noqa: ANN201 - SentenceTransformer, imported lazily
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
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
            for text, vec in zip(todo, self.encode(todo), strict=True):
                self._cache[text] = vec

    def query(self, text: str) -> np.ndarray:
        """Cached vector for one query string."""
        if text not in self._cache:
            self._cache[text] = self.encode([text])[0]
        return self._cache[text]
