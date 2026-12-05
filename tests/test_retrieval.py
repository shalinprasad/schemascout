import pytest

from schemascout.catalog import TableDocBuilder
from schemascout.models import ScoredTable, State
from schemascout.retrieval import (
    BM25TableRetriever,
    ConcatEvidenceRetriever,
    CrossEncoderReranker,
    DenseTableRetriever,
    FKGraph,
    FKScorer,
    JoinPathExpander,
    RetrievalPipeline,
    StateAwareRetriever,
)
from schemascout.utils.config import Config, TableDocOpts


@pytest.fixture
def docs(tiny_catalog):
    return TableDocBuilder(tiny_catalog).build_all(TableDocOpts(layout="legacy"))


def test_bm25_finds_obvious_table(docs) -> None:
    r = BM25TableRetriever(docs).build()
    top = r.rank(State(question="vendor names"), 3)
    assert top[0].table_id == "erp.vend_mst" and top[0].rank == 1 and len(top) == 3


def test_dense_cache_roundtrip(docs, fake_encoder, tmp_path) -> None:
    a = DenseTableRetriever(docs, fake_encoder, tmp_path).build()
    b = DenseTableRetriever(docs, fake_encoder, tmp_path).build()  # loads from cache
    assert (a.matrix == b.matrix).all()
    assert a.rank(State(question="item master price"), 1)[0].table_id == "erp.inv_mst"


def test_state_aware_score_is_weighted_sum(docs, fake_encoder) -> None:
    r = StateAwareRetriever(docs, fake_encoder, beta=0.5, gamma=0.25)
    s = State(question="customer", evidence="tier gold silver", error_query="open dt")
    for t in r.score(s):
        assert t.score == pytest.approx(t.parts.q + 0.5 * t.parts.p + 0.25 * t.parts.e, abs=1e-5)
    # missing parts contribute 0
    only_q = r.score(State(question="customer"))
    assert all(t.parts.p == 0 and t.parts.e == 0 for t in only_q)


def test_concat_uses_one_string(docs, fake_encoder) -> None:
    r = ConcatEvidenceRetriever(docs, fake_encoder)
    assert r.query_text(State(question="a", evidence="b", error_query="c")) == "a b c"


def test_fk_scorer_adds_best_neighbour(tiny_catalog) -> None:
    g = FKGraph(tiny_catalog)
    ranking = [
        ScoredTable(table_id="erp.cust_mst", score=1.0),
        ScoredTable(table_id="erp.cust_tier", score=0.5),
        ScoredTable(table_id="erp.vend_mst", score=0.6),
    ]
    out = FKScorer(g, 0.2).rescore(ranking)
    tier = next(t for t in out if t.table_id == "erp.cust_tier")
    assert tier.fk_bonus == pytest.approx(0.2) and tier.score == pytest.approx(0.7)
    assert [t.table_id for t in out] == ["erp.cust_mst", "erp.cust_tier", "erp.vend_mst"]
    assert FKScorer(g, 0.0).rescore(ranking) is ranking


def test_join_path_adds_bridge_table(tiny_catalog) -> None:
    g = FKGraph(tiny_catalog)
    exp = JoinPathExpander(g, tiny_catalog, max_hops=3)
    top = [
        ScoredTable(table_id="erp.cust_mst", score=1, rank=1),
        ScoredTable(table_id="erp.sls_rep", score=0.9, rank=2),
    ]
    out = exp.expand(top)
    assert [t.table_id for t in out] == ["erp.cust_mst", "erp.sls_rep", "erp.cust_rep_xref"]
    assert out[-1].added_by_join_path
    # already connected -> nothing added
    connected = [
        ScoredTable(table_id="erp.cust_mst", score=1),
        ScoredTable(table_id="erp.so_hdr", score=1),
    ]
    assert len(exp.expand(connected)) == 2
    # path too long -> nothing added
    assert len(JoinPathExpander(g, tiny_catalog, max_hops=1).expand(top)) == 2


def test_pipeline_end_to_end(tiny_catalog, fake_encoder, tmp_path) -> None:
    cfg = Config.load(None, **{"k": 2, "m": 5, "paths.index_dir": str(tmp_path)})
    pipe = RetrievalPipeline(cfg, tiny_catalog, fake_encoder)
    out = pipe.run(State(question="customer sales rep", evidence="rep assignment"))
    assert len(out.ranking) == 5 and len(out.tables_sent) >= 2
    assert out.tables_sent[:2] == [s.table_id for s in out.ranking[:2]]


class _FakeCE:
    def predict(self, pairs, **kwargs):  # batch_size etc. as in CrossEncoder.predict
        return [float("vendor" in d.lower()) for _, d in pairs]


def test_cross_encoder_reranker(docs) -> None:
    rr = CrossEncoderReranker("fake", docs, depth=3)
    rr._model = _FakeCE()
    ranking = [
        ScoredTable(table_id=t, score=1.0 - i / 10, rank=i + 1)
        for i, t in enumerate(["erp.cust_mst", "erp.so_hdr", "erp.vend_mst", "erp.inv_mst"])
    ]
    out = rr.rerank(State(question="q"), ranking)
    assert out[0].table_id == "erp.vend_mst" and out[-1].table_id == "erp.inv_mst"
