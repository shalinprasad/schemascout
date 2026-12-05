"""Optional cross-encoder rerank of the top m tables (off by default)."""

from __future__ import annotations

from schemascout.models import ScoredTable, State
from schemascout.retrieval.base import rerank_in_place


class CrossEncoderReranker:
    """Replace the scores of the top `depth` tables with cross-encoder scores."""

    def __init__(
        self,
        model_name: str,
        docs: dict[str, str],
        depth: int = 20,
        device: str = "cpu",
        query: str = "state",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.docs = docs
        self.depth = depth
        self.device = device
        # "question": read q only (B3). "state": read q + P + ê joined.
        self.query_mode = query
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):  # noqa: ANN201 - CrossEncoder, imported lazily
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(self, state: State, ranking: list[ScoredTable]) -> list[ScoredTable]:
        if self.query_mode == "question":
            query = state.question
        else:
            query = " ".join(p for p in (state.question, state.evidence, state.error_query) if p)
        head, tail = ranking[: self.depth], ranking[self.depth :]
        if not head:
            return ranking
        pairs = [(query, self.docs[s.table_id]) for s in head]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        for s, sc in zip(head, scores, strict=True):
            s.score = float(sc)
        # Tail stays below every reranked table.
        floor = min(s.score for s in head)
        for s in tail:
            s.score = floor - 1.0 - s.rank
        return rerank_in_place(head + tail)
