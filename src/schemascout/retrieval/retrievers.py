"""BM25, dense, concat-evidence and state-aware table retrievers."""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import numpy as np

from schemascout.models import ScoredTable, ScoreParts, State
from schemascout.retrieval.base import BaseTableRetriever
from schemascout.retrieval.encoder import Encoder
from schemascout.utils.text import tokenize


class BM25TableRetriever(BaseTableRetriever):
    """Baseline: BM25 over table documents, question only, identifiers split."""

    name = "bm25"

    def __init__(
        self, docs: dict[str, str], k1: float = 0.9, b: float = 0.4, method: str = "lucene"
    ) -> None:
        self.ids = sorted(docs)
        self.docs = docs
        self.k1, self.b, self.method = k1, b, method
        self._bm25: bm25s.BM25 | None = None

    def build(self) -> BM25TableRetriever:
        # Parameters are always passed explicitly (config `bm25`), never library defaults.
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b, method=self.method)
        self._bm25.index([tokenize(self.docs[i]) for i in self.ids], show_progress=False)
        return self

    def score(self, state: State) -> list[ScoredTable]:
        if self._bm25 is None:
            self.build()
        tokens = tokenize(state.question)
        scores = self._bm25.get_scores(tokens) if tokens else np.zeros(len(self.ids))
        return [
            ScoredTable(table_id=tid, score=float(s), parts=ScoreParts(q=float(s)))
            for tid, s in zip(self.ids, scores, strict=True)
        ]


class DenseTableRetriever(BaseTableRetriever):
    """BGE bi-encoder: cos(E(q), E(d_t)). Table vectors are cached on disk."""

    name = "dense"

    def __init__(self, docs: dict[str, str], encoder: Encoder, cache_dir: str | Path | None = None):
        self.ids = sorted(docs)
        self.docs = docs
        self.encoder = encoder
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.matrix: np.ndarray | None = None

    def build(self) -> DenseTableRetriever:
        """Load cached table vectors if the docs match, otherwise encode and save."""
        if self.cache_dir is not None:
            vec_path = self.cache_dir / "table_vectors.npy"
            meta_path = self.cache_dir / "table_vectors.json"
            meta = {
                "model": self.encoder.model_name,
                "ids": self.ids,
                "docs": [self.docs[i] for i in self.ids],
            }
            if vec_path.exists() and meta_path.exists():
                if json.loads(meta_path.read_text()) == meta:
                    self.matrix = np.load(vec_path)
                    return self
            self.matrix = self.encoder.encode([self.docs[i] for i in self.ids])
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(vec_path, self.matrix)
            meta_path.write_text(json.dumps(meta))
        else:
            self.matrix = self.encoder.encode([self.docs[i] for i in self.ids])
        return self

    def cosines(self, text: str) -> np.ndarray:
        """Cosine of one text against every table; zeros for empty text."""
        if self.matrix is None:
            self.build()
        if not text.strip():
            return np.zeros(len(self.ids), dtype=np.float32)
        return self.matrix @ self.encoder.query(text)

    def score(self, state: State) -> list[ScoredTable]:
        cos = self.cosines(state.question)
        return [
            ScoredTable(table_id=tid, score=float(c), parts=ScoreParts(q=float(c)))
            for tid, c in zip(self.ids, cos, strict=True)
        ]


class ConcatEvidenceRetriever(DenseTableRetriever):
    """Control: one embedding of q + P + ê joined as a single string."""

    name = "concat_evidence"

    @staticmethod
    def query_text(state: State) -> str:
        return " ".join(p for p in (state.question, state.evidence, state.error_query) if p)

    def score(self, state: State) -> list[ScoredTable]:
        cos = self.cosines(self.query_text(state))
        return [
            ScoredTable(table_id=tid, score=float(c), parts=ScoreParts(q=float(c)))
            for tid, c in zip(self.ids, cos, strict=True)
        ]


class StateAwareRetriever(DenseTableRetriever):
    """Main method: separate embeddings of q, P and ê fused with β, γ.

    s(t) = cos(q, d_t) + β cos(P, d_t) + γ cos(ê, d_t); a missing part contributes 0.
    (The λ FK term is added afterwards by FKScorer.)
    """

    name = "state_aware"

    def __init__(
        self,
        docs: dict[str, str],
        encoder: Encoder,
        beta: float,
        gamma: float,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(docs, encoder, cache_dir)
        self.beta = beta
        self.gamma = gamma

    def score(self, state: State) -> list[ScoredTable]:
        q = self.cosines(state.question)
        p = self.cosines(state.evidence)
        e = self.cosines(state.error_query)
        total = q + self.beta * p + self.gamma * e
        return [
            ScoredTable(
                table_id=tid,
                score=float(total[i]),
                parts=ScoreParts(q=float(q[i]), p=float(p[i]), e=float(e[i])),
            )
            for i, tid in enumerate(self.ids)
        ]
