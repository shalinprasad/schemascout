"""Glue that turns a config into a full ranking: retriever -> rerank -> FK -> join path.

Every method (BM25 ... full SchemaScout) runs through this same code, so the only
differences between methods are the config switches.
"""

from __future__ import annotations

from pydantic import BaseModel

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.catalog.table_doc import TableDocBuilder, token_counter
from schemascout.models import ScoredTable, State
from schemascout.retrieval.base import BaseTableRetriever
from schemascout.retrieval.crush import CrushRetriever
from schemascout.retrieval.encoder import Encoder
from schemascout.retrieval.jar import JarSelector, jar_ranking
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
        llm=None,  # noqa: ANN001 - LLMClient, only for B5 (crush)
        decompositions: dict[str, list[str]] | None = None,  # only for B6 (jar)
    ) -> None:
        self.cfg = cfg
        self.catalog = catalog
        if docs is None:
            counter = token_counter(cfg.embed_model) if cfg.table_doc.layout == "budget" else None
            docs = TableDocBuilder(catalog, counter).build_all(cfg.table_doc)
        self.docs = docs
        self.encoder = encoder
        self.llm = llm
        self.retriever = self._make_retriever()
        self.graph = FKGraph(catalog)
        self.fk = FKScorer(self.graph, cfg.structure.fk_lambda)
        self.expander = JoinPathExpander(self.graph, catalog, cfg.structure.max_path_hops)
        self.reranker = (
            CrossEncoderReranker(
                cfg.rerank.model,
                self.docs,
                cfg.rerank.depth,
                cfg.rerank.device,
                cfg.rerank.query,
                cfg.rerank.batch_size,
            )
            if cfg.rerank.enabled
            else None
        )
        self.jar = (
            JarSelector(catalog, self.encoder, cfg.jar, decompositions)
            if cfg.retriever == "jar"
            else None
        )

    def _make_retriever(self) -> BaseTableRetriever:
        cfg = self.cfg
        if cfg.retriever == "bm25":
            b = cfg.bm25
            return BM25TableRetriever(self.docs, b.k1, b.b, b.method).build()
        if self.encoder is None:
            self.encoder = Encoder(
                cfg.embed_model, query_prefix=cfg.embed_query_prefix, device=cfg.embed_device
            )
        cache = cfg.resolve(cfg.paths.index_dir) / cfg.index_hash()
        if cfg.retriever == "crush":
            if self.llm is None:
                raise ValueError("B5 (crush) needs an LLM client")
            return CrushRetriever(self.catalog, self.encoder, self.llm, cfg.crush.top_elements)
        if cfg.retriever in ("dense", "append_tables", "jar"):
            # B4 and B6 start from the question-only dense ranking.
            return DenseTableRetriever(self.docs, self.encoder, cache).build()
        if cfg.retriever == "concat_evidence":
            return ConcatEvidenceRetriever(self.docs, self.encoder, cache).build()
        return StateAwareRetriever(
            self.docs, self.encoder, cfg.fusion.beta, cfg.fusion.gamma, cache
        ).build()

    def rank(self, state: State, k: int | None = None) -> list[ScoredTable]:
        """Retrieval step: top max(m, k) tables.

        - B5 (crush): greedy collective selection of k tables, then the rest.
        - B6 (jar): dense candidates, then the program picks k connected tables.
        - B4 (append_tables): a second pass with the first pass's top-n tables appended.
        - otherwise: one retriever pass, optionally cross-encoder reranked.
        """
        k = k or self.cfg.k
        depth = max(self.cfg.m, k)
        if isinstance(self.retriever, CrushRetriever):
            return self.retriever.rank(state, k, depth)
        if self.jar is not None:
            pool = max(depth, self.cfg.jar.candidates)
            return jar_ranking(self.jar, state, self.retriever.rank(state, pool), k)[:depth]
        ranking = self._one_pass(state, depth)
        if self.cfg.retriever == "append_tables":
            ranking = self._append_pass(state, ranking, depth)
        return ranking

    def _one_pass(self, state: State, depth: int) -> list[ScoredTable]:
        ranking = self.retriever.rank(state, depth)
        if self.reranker is not None:
            ranking = self.reranker.rerank(state, ranking)
        return ranking

    def _append_pass(self, state: State, first: list[ScoredTable], depth: int) -> list[ScoredTable]:
        """B4: MURRE-style supplement. The first pass's top-n tables (name + columns)
        are appended to the question and retrieval runs again; the final list is the
        first-pass top-n followed by the second pass's other tables."""
        keep = first[: self.cfg.append.n]
        appended = " ".join(self._table_text(s.table_id) for s in keep)
        second = self._one_pass(
            state.model_copy(update={"question": f"{state.question} {appended}"}), depth
        )
        seen = {s.table_id for s in keep}
        out = keep + [s for s in second if s.table_id not in seen]
        out = out[:depth]
        for i, s in enumerate(out, start=1):
            s.rank = i
        return out

    def _table_text(self, tid: str) -> str:
        t = self.catalog.get(tid)
        return f"{t.name} ({', '.join(c.name for c in t.columns)})"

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
