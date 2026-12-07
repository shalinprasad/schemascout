import pytest

from schemascout.eval import (
    ExecutionMetrics,
    RecoveryMetrics,
    Reporter,
    RetrievalMetrics,
    Stats,
    Tuner,
)
from schemascout.eval.runner import evaluate_retrieval, summarize
from schemascout.eval.splits import make_splits
from schemascout.models import Example, State
from schemascout.retrieval import RetrievalPipeline
from schemascout.utils.config import Config


def test_retrieval_metrics() -> None:
    m = RetrievalMetrics.per_question(["a", "b"], ranking=["a", "x", "b"], sent=["a", "x"])
    assert m == {
        "recall": 0.5,
        "coverage": 0.0,
        "mrr": pytest.approx((1 + 1 / 3) / 2),
        "tables_sent": 2,
    }
    full = RetrievalMetrics.per_question(["a"], ["a"], ["a"])
    assert full["coverage"] == 1.0
    agg = RetrievalMetrics.compute([m, full])
    assert agg["coverage"] == 0.5 and agg["n"] == 2


def test_execution_match() -> None:
    assert ExecutionMetrics.match([[1], [2]], [[2], [1]], ordered=False)
    assert not ExecutionMetrics.match([[1], [2]], [[2], [1]], ordered=True)
    assert ExecutionMetrics.match([[0.1 + 0.2]], [[0.3]], ordered=False)
    assert not ExecutionMetrics.match([[1]], [[1], [1]], ordered=False)  # multiset
    assert ExecutionMetrics.has_order_by("SELECT a FROM t ORDER BY a")
    assert not ExecutionMetrics.has_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a)")


def test_recovery_metrics() -> None:
    t = {
        "qid": "q",
        "attempts": [
            {"result": {"error_type": "no_such_column"}, "tables_sent": ["a"]},
            {"result": {"error_type": "empty"}, "tables_sent": ["a", "b"]},
            {"result": {"error_type": "ok"}, "tables_sent": ["a", "b", "c"]},
        ],
    }
    # attempt 1 misses b,c -> next adds b (recovered); attempt 2 misses c -> next adds c
    assert RecoveryMetrics.events(t, ["a", "b", "c"]) == [True, True]
    out = RecoveryMetrics.compute([t], {"q": ["a", "b", "c"]})
    assert out["recovery_rate"] == 1.0 and out["eligible_failed_attempts"] == 2


def test_stats() -> None:
    ci = Stats.bootstrap([1, 1, 0, 1], n=200, seed=1)
    assert ci["lo"] <= ci["mean"] == 0.75 <= ci["hi"]
    d = Stats.bootstrap([1, 1, 1], [0, 0, 0], n=50)
    assert d["mean"] == d["lo"] == d["hi"] == 1.0
    mc = Stats.mcnemar([True] * 10 + [False], [False] * 10 + [False])
    assert mc["a_only"] == 10 and mc["p_value"] < 0.01
    assert Stats.mcnemar([True], [True])["p_value"] == 1.0


def _ex(i: int, n: int) -> Example:
    return Example(qid=f"bird-{i}", source="bird", db_id="d", question="q", gold_sql="", n_gold=n)


def test_splits_disjoint_stratified_and_seeded() -> None:
    exs = [_ex(i, 1 + i % 3) for i in range(100)]
    s = make_splits(exs, seed=7, sample_n=30, tune_frac=0.3)
    assert len(s["e2e_sample"]) == 30 and len(s["tune"]) == 21 and len(s["test"]) == 49
    assert not set(s["tune"]) & set(s["test"]) and not set(s["e2e_sample"]) & set(s["tune"])
    assert make_splits(exs, seed=7, sample_n=30, tune_frac=0.3) == s


def test_runner_and_tuner(tiny_catalog, fake_encoder, tmp_path) -> None:
    exs = [
        Example(
            qid="q1",
            source="erp",
            db_id="erp",
            question="customer tier gold",
            gold_sql="",
            gold_tables=["erp.cust_tier"],
            n_gold=1,
        ),
        Example(
            qid="q2",
            source="erp",
            db_id="erp",
            question="vendor names",
            gold_sql="",
            gold_tables=["erp.vend_mst"],
            n_gold=1,
        ),
    ]
    cfg = Config.load(None, **{"paths.index_dir": str(tmp_path), "k": 1, "m": 4})
    pipe = RetrievalPipeline(cfg, tiny_catalog, fake_encoder)
    rows = evaluate_retrieval(pipe, exs, lambda e: "", [1, 3])
    summ = summarize(rows)
    assert {"k=1", "k=3", "k=1|bucket=1"} <= set(summ)
    out = Tuner(cfg, tiny_catalog, fake_encoder, lambda e: "").search(
        exs, {"fusion.beta": [0.0, 1.0]}, 1
    )
    assert len(out["trials"]) == 2 and out["best"]["params"]["fusion.beta"] in (0.0, 1.0)


def test_reporter(tmp_path) -> None:
    rep = Reporter(tmp_path)
    p = rep.write_csv([{"method": "bm25", "c5": 0.5}, {"method": "dense", "c5": 0.75, "x": 1}])
    assert p.read_text().splitlines()[0] == "method,c5,x"
    md = rep.markdown_table([{"m": "bm25", "c": 0.5}], [("m", "Method"), ("c", "C@5")])
    assert md.splitlines()[2] == "| bm25 | 50.0 |"
    fig = rep.bar_plot(["1", "2"], {"a": [0.5, 0.6]}, "t", "y", "f.png")
    assert fig.exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"retriever": "state_aware", "structure.fk_lambda": 0.3, "structure.join_path": True},
        {"retriever": "append_tables", "append.n": 1},
    ],
)
def test_rank_once_matches_rank_per_k(tiny_catalog, fake_encoder, tmp_path, overrides) -> None:
    """Ranking each question once and reusing it for every k gives the same rows as
    ranking again per k (the old loop), FK rescoring and join paths included."""
    exs = [
        Example(qid="q1", source="erp", db_id="erp", question="customer sales rep",
                gold_sql="", gold_tables=["erp.cust_mst", "erp.sls_rep"], n_gold=2),
        Example(qid="q2", source="erp", db_id="erp", question="vendor names",
                gold_sql="", gold_tables=["erp.vend_mst"], n_gold=1),
    ]
    cfg = Config.load(None, **{"paths.index_dir": str(tmp_path), "m": 5, **overrides})
    pipe = RetrievalPipeline(cfg, tiny_catalog, fake_encoder)
    ks = [1, 3, 5]
    rows = evaluate_retrieval(pipe, exs, lambda e: "", ks)
    for row in rows:
        ex = next(e for e in exs if e.qid == row["qid"])
        out = pipe.run(State(question=ex.question, evidence=""), k=row["k"])
        ranking = [s.table_id for s in out.ranking]
        m = RetrievalMetrics.per_question(ex.gold_tables, ranking, out.tables_sent)
        assert {key: row[key] for key in m} == m
        assert row["ranking"] == [s.table_id for s in out.ranking][: max(ks) * 2]
