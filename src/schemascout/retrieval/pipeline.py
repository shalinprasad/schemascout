"""Glue that turns a config into a full ranking: retriever -> rerank -> FK -> join path.

Every method (BM25 ... full SchemaScout) runs through this same code, so the only
differences between methods are the config switches.
"""

from __future__ import annotations

from pydantic import BaseModel

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.catalog.table_doc import TableDocBuilder
from schemascout.models import ScoredTable, State
from schemascout.retrieval.base import BaseTableRetriever
from schemascout.retrieval.encoder import Encoder
from schemascout.retrieval.reranker import CrossEncoderReranker
from schemascout.retrieval.retrievers import (
    BM25TableRetriever,
    ConcatEvidenceRetriever,
    DenseTableRetriever,
    StateAwareRetriever,
)
from schemascout.retrieval.structure import FKGraph, FKScorer, JoinPathExpander
from schemascout.utils.config import Config


class RetrievalOutput(BaseModel):
    """Top-m ranking (after FK rescoring) and the tables that go to the prompt."""

    ranking: list[ScoredTable]
    tables_sent: list[str]


class RetrievalPipeline:
    """Build once per config; call `run(state)` per question/attempt."""

    def __init__(
        self,
        cfg: Config,
        catalog: SchemaCatalog,
        encoder: Encoder | None = None,
        docs: dict[str, str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.catalog = catalog
        self.docs = docs or TableDocBuilder(catalog).build_all(cfg.table_doc)
        self.encoder = encoder
        self.retriever = self._make_retriever()
        self.graph = FKGraph(catalog)
        self.fk = FKScorer(self.graph, cfg.structure.fk_lambda)
        self.expander = JoinPathExpander(self.graph, catalog, cfg.structure.max_path_hops)
        self.reranker = (
            CrossEncoderReranker(cfg.rerank.model, self.docs, cfg.rerank.depth, cfg.rerank.device)
            if cfg.rerank.enabled
            else None
        )

    def _make_retriever(self) -> BaseTableRetriever:
        cfg = self.cfg
        if cfg.retriever == "bm25":
            return BM25TableRetriever(self.docs).build()
        if self.encoder is None:
            self.encoder = Encoder(cfg.embed_model)
        cache = cfg.resolve(cfg.paths.index_dir) / cfg.index_hash()
        if cfg.retriever == "dense":
            return DenseTableRetriever(self.docs, self.encoder, cache).build()
        if cfg.retriever == "concat_evidence":
            return ConcatEvidenceRetriever(self.docs, self.encoder, cache).build()
        return StateAwareRetriever(
            self.docs, self.encoder, cfg.fusion.beta, cfg.fusion.gamma, cache
        ).build()

    def rank(self, state: State, k: int | None = None) -> list[ScoredTable]:
        """Retrieval step: top max(m, k) tables (optionally cross-encoder reranked)."""
        ranking = self.retriever.rank(state, max(self.cfg.m, k or self.cfg.k))
        if self.reranker is not None:
            ranking = self.reranker.rerank(state, ranking)
        return ranking

    def structure(self, ranking: list[ScoredTable], k: int | None = None) -> RetrievalOutput:
        """Structure step: FK bonus on the top m, keep top k, add join-path tables."""
        k = k or self.cfg.k
        ranking = self.fk.rescore(ranking)
        top_k = [s.model_copy() for s in ranking[:k]]
        if self.cfg.structure.join_path:
            top_k = self.expander.expand(top_k)
        return RetrievalOutput(ranking=ranking, tables_sent=[s.table_id for s in top_k])

    def run(self, state: State, k: int | None = None) -> RetrievalOutput:
        """Both steps for one state; `k` overrides cfg.k (used to report several k)."""
        return self.structure(self.rank(state, k), k)
