"""Tests for the course-proposal additions: BIRD train / Spider / SpiderUnion loading,
encoder prefix, retrieved evidence, per-database scope, B3 reranker query, B4, B5
(CRUSH), B6 (JAR), breakdowns, samples and the e2e helpers. Small fixtures only."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from schemascout.catalog import BirdLoader, SchemaCatalog, SpiderLoader, TableDocBuilder
from schemascout.eval.runner import evaluate_retrieval, pure_join_tables, summarize
from schemascout.eval.splits import gold_bucket, stratified_sample
from schemascout.models import Example, ScoredTable, State
from schemascout.retrieval import CrossEncoderReranker, RetrievalPipeline
from schemascout.retrieval.crush import CrushRetriever, greedy_select, parse_segments
from schemascout.retrieval.encoder import Encoder
from schemascout.retrieval.jar import (
    JarSelector,
    jar_ranking,
    load_decompositions,
    overlap_coefficient,
    type_class,
)
from schemascout.rules import EvidenceProvider, NearestEvidenceRetriever
from schemascout.utils.config import Config, JarCfg, TableDocOpts
from schemascout.workspace import split_path

ROOT = Path(__file__).resolve().parents[1]


# ---- data: BIRD train, Spider, SpiderUnion -------------------------------------------


def _make_db(path: Path, ddl: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    for d in ddl:
        conn.execute(d)
    conn.commit()
    conn.close()


def test_bird_train_loader_and_catalog(tmp_path) -> None:
    rows = [
        {"db_id": "shop", "question": "List items", "evidence": "", "SQL": "SELECT * FROM item"},
        {"db_id": "shop", "question": "bad", "evidence": "", "SQL": "SELEC nonsense FROM ("},
    ]
    (tmp_path / "train.json").write_text(json.dumps(rows))
    (tmp_path / "train_tables.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "shop",
                    "table_names_original": ["item"],
                    "column_names_original": [[-1, "*"], [0, "id"]],
                    "foreign_keys": [],
                }
            ]
        )
    )
    _make_db(
        tmp_path / "train_databases" / "shop" / "shop.sqlite",
        ["CREATE TABLE item (id INTEGER PRIMARY KEY)"],
    )
    loader = BirdLoader(tmp_path)
    ex = loader.load("train")
    assert [e.qid for e in ex] == ["bird-train-0"] and ex[0].gold_tables == ["shop.item"]
    assert loader.skipped == ["bird-train-1"]  # unparsable gold SQL is skipped, not fatal
    cat = SchemaCatalog.from_bird(tmp_path, split="train")
    assert cat.ids() == ["shop.item"]


def test_spider_loader_and_union_catalog(tmp_path) -> None:
    for db, ddl in {
        "pets": [
            "CREATE TABLE owner (owner_id INTEGER PRIMARY KEY, name TEXT)",
            "CREATE TABLE pet (pet_id INTEGER PRIMARY KEY, owner_id INTEGER)",
        ],
        "music": ["CREATE TABLE song (song_id INTEGER PRIMARY KEY, title TEXT)"],
        "unused": ["CREATE TABLE x (a INTEGER)"],
    }.items():
        _make_db(tmp_path / "database" / db / f"{db}.sqlite", ddl)
    (tmp_path / "tables.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "pets",
                    "table_names_original": ["owner", "pet"],
                    "column_names_original": [
                        [-1, "*"],
                        [0, "owner_id"],
                        [0, "name"],
                        [1, "pet_id"],
                        [1, "owner_id"],
                    ],
                    "foreign_keys": [[4, 1]],  # pet.owner_id -> owner.owner_id (undeclared)
                }
            ]
        )
    )
    union = tmp_path / "spider_UNION.txt"
    # "home town": a column name with a space (as in CRUSH4SQL's real list) must not
    # be read as a database named "town".
    union.write_text(
        "pets.owner.owner_id\npets.owner.home town\npets.pet.pet_id\nmusic.song.title\n"
    )
    cat = SchemaCatalog.from_spider_union(tmp_path, union)
    assert cat.ids() == ["music.song", "pets.owner", "pets.pet"]  # "unused" not in the union
    assert cat.fk_edges() == [("pets.owner", "pets.pet")]
    (tmp_path / "dev.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "pets",
                    "question": "Owner names with pets",
                    "query": "SELECT name FROM owner JOIN pet ON owner.owner_id = pet.owner_id",
                }
            ]
        )
    )
    ex = SpiderLoader(tmp_path).load("dev")
    assert ex[0].qid == "spider-dev-0" and ex[0].source == "spider"
    assert ex[0].gold_tables == ["pets.owner", "pets.pet"] and ex[0].evidence == ""


# ---- encoder, evidence, scope, reranker ----------------------------------------------


class _RecordingModel:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts, **_: object) -> np.ndarray:
        self.seen += list(texts)
        return np.ones((len(texts), 4), dtype=np.float32) / 2


def test_encoder_prefix_on_queries_only() -> None:
    enc = Encoder("fake", query_prefix="Q: ")
    enc._model = _RecordingModel()
    enc.encode(["table doc"])
    enc.query("which customers")
    enc.warm(["late orders"])
    assert enc._model.seen == ["table doc", "Q: which customers", "Q: late orders"]
    enc.query("which customers")  # cached by the raw text: no second encode
    assert len(enc._model.seen) == 3


def _ex(qid: str, question: str, evidence: str = "", source: str = "bird") -> Example:
    return Example(
        qid=qid, source=source, db_id="d", question=question, evidence=evidence, gold_sql="SELECT 1"
    )


def test_nearest_evidence_and_provider(fake_encoder) -> None:
    pool = [
        _ex("t1", "average math score of schools", "math = AvgScrMath"),
        _ex("t2", "number of players in a team", "players = count(player_id)"),
        _ex("t3", "no evidence here", ""),
    ]
    near = NearestEvidenceRetriever(pool, fake_encoder)
    assert [e.qid for e in near.pool] == ["t1", "t2"]  # questions without evidence dropped
    prov = EvidenceProvider(nearest=near)
    assert prov.get(_ex("d1", "schools with high math score", "gold hint")) == "math = AvgScrMath"
    assert EvidenceProvider().get(_ex("d1", "q", "gold hint")) == "gold hint"
    assert EvidenceProvider().get(_ex("s1", "q", "", source="spider")) == ""


@pytest.fixture
def docs(tiny_catalog):
    return TableDocBuilder(tiny_catalog).build_all(TableDocOpts(layout="legacy"))


def test_per_db_scope_filters_tables(tiny_catalog, fake_encoder, tmp_path) -> None:
    cat = SchemaCatalog()
    for t in tiny_catalog.tables():
        cat._tables[t.id] = t
    other = tiny_catalog.get("erp.vend_mst").model_copy(
        update={"id": "other.vend_mst", "db_id": "other"}
    )
    cat._tables[other.id] = other
    cfg = Config.load(
        None,
        **{
            "retriever": "dense",
            "structure.join_path": False,
            "structure.fk_lambda": 0.0,
            "k": 3,
            "paths.index_dir": str(tmp_path),
        },
    )
    pipe = RetrievalPipeline(cfg, cat, fake_encoder)
    pooled = pipe.run(State(question="vendor names"))
    scoped = pipe.run(State(question="vendor names", db_scope="erp"))
    assert any(t.startswith("other.") for t in [s.table_id for s in pooled.ranking])
    assert all(s.table_id.startswith("erp.") for s in scoped.ranking)


class _QueryEchoCE:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def predict(self, pairs, **kwargs):  # batch_size etc. as in CrossEncoder.predict
        self.queries += [q for q, _ in pairs]
        return [0.0 for _ in pairs]


def test_reranker_question_mode_ignores_evidence(docs) -> None:
    ranking = [ScoredTable(table_id="erp.cust_mst", score=1.0, rank=1)]
    for mode, expected in (("question", "q"), ("state", "q p e")):
        rr = CrossEncoderReranker("fake", docs, depth=3, query=mode)
        rr._model = _QueryEchoCE()
        rr.rerank(State(question="q", evidence="p", error_query="e"), list(ranking))
        assert rr._model.queries == [expected]


# ---- B4 -------------------------------------------------------------------------------


def test_b4_append_keeps_first_pass_top_n(tiny_catalog, fake_encoder, tmp_path) -> None:
    cfg = Config.load(
        None,
        **{
            "retriever": "append_tables",
            "append.n": 2,
            "k": 3,
            "m": 6,
            "structure.join_path": False,
            "structure.fk_lambda": 0.0,
            "paths.index_dir": str(tmp_path),
        },
    )
    pipe = RetrievalPipeline(cfg, tiny_catalog, fake_encoder)
    first = pipe._one_pass(State(question="sales order lines"), 6)
    out = pipe.rank(State(question="sales order lines"))
    ids = [s.table_id for s in out]
    assert ids[:2] == [s.table_id for s in first[:2]]
    assert len(ids) == len(set(ids)) == 6 and [s.rank for s in out] == list(range(1, 7))


# ---- B5 CRUSH ---------------------------------------------------------------------------


def test_parse_segments_reads_first_block_only() -> None:
    text = (
        "1:customer(name, tier code)\n2:sales_rep(rep id)\n3:region\n\n"
        "Example 8:\n\nQuestion: x\n\nTables:\n1:other(a)"
    )
    assert parse_segments(text) == ["customer name", "customer tier code", "sales rep rep id"]


def test_greedy_select_covers_each_segment() -> None:
    # Two segments; elements 0,1 belong to table A, element 2 to table B.
    cos = np.array([[0.9, 0.8, 0.1], [0.1, 0.2, 0.7]])
    assert greedy_select(cos, 2, ["A", "A", "B"]) == ["A", "B"]
    assert greedy_select(cos, 1, ["A", "A", "B"]) == ["A"]


class _FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


def test_crush_retriever_ranks_k_then_rest(tiny_catalog, fake_encoder) -> None:
    llm = _FakeLLM("1:vendor(vend nm)\n2:item(item desc, list prc)")
    r = CrushRetriever(tiny_catalog, fake_encoder, llm, top_elements=100)
    out = r.rank(State(question="vendors and item prices", evidence="ignored"), 2, depth=5)
    assert "Question: vendors and item prices" in llm.prompts[0]  # question only
    assert {s.table_id for s in out[:2]} == {"erp.vend_mst", "erp.inv_mst"}
    assert len(out) == 5 and [s.rank for s in out] == [1, 2, 3, 4, 5]
    assert CrushRetriever(tiny_catalog, fake_encoder, _FakeLLM("no schema")).segments("q x") == [
        "q x"
    ]


# ---- B6 JAR -----------------------------------------------------------------------------


def test_jar_helpers() -> None:
    assert overlap_coefficient("erp cust_mst cust_id", "erp so_hdr cust_id") == pytest.approx(
        3 / 4
    )  # {erp, cust, id} shared; min(4, 5) words
    assert type_class("INTEGER") == type_class("real") == "number"
    assert type_class("DATETIME") == "time" and type_class("varchar(20)") == "text"


def test_jar_pair_scores_find_join_column(tiny_catalog, fake_encoder) -> None:
    sel = JarSelector(tiny_catalog, fake_encoder, JarCfg())
    pairs = sel.pair_scores("erp.cust_mst", "erp.so_hdr")
    cust = [c.name for c in tiny_catalog.get("erp.cust_mst").columns]
    so = [c.name for c in tiny_catalog.get("erp.so_hdr").columns]
    best = pairs[0]
    assert (cust[best[0]], so[best[1]]) == ("cust_id", "cust_id") and best[2] > 0
    rev = sel.pair_scores("erp.so_hdr", "erp.cust_mst")  # symmetric, indexes swapped
    assert rev[0] == (best[1], best[0], best[2])


def test_jar_selects_connected_tables(tiny_catalog, fake_encoder) -> None:
    sel = JarSelector(tiny_catalog, fake_encoder, JarCfg(candidates=6, time_limit_s=20))
    cands = [
        ScoredTable(table_id=t, score=s)
        for t, s in [
            ("erp.cust_mst", 0.9),
            ("erp.vend_mst", 0.8),
            ("erp.so_hdr", 0.7),
            ("erp.inv_mst", 0.3),
            ("erp.sls_rep", 0.2),
            ("erp.cust_tier", 0.1),
        ]
    ]
    chosen = sel.select(State(question="customer orders total amount"), cands, 2)
    assert chosen is not None and len(chosen) == 2
    # Connectedness: the two chosen tables share at least one compatible join column.
    # (JAR's value-overlap score can also link small integer ids across unrelated tables.)
    assert sel.pair_scores(*sorted(chosen))
    out = jar_ranking(sel, State(question="customer orders total amount"), cands, 2)
    assert {s.table_id for s in out[:2]} == set(chosen) and len(out) == 6
    assert sel.select(State(question="q"), cands, 6) is None  # k >= candidates: no program


def test_load_decompositions(tmp_path) -> None:
    jar = tmp_path / "jar" / "bird"
    jar.mkdir(parents=True)
    (jar / "dev.json").write_text(json.dumps([{"question": "How  many Schools?"}]))
    (jar / "decomp.json").write_text(json.dumps([["schools", "count"]]))
    cfg = Config.load(None, **{"paths.jar_dir": str(tmp_path / "jar")})
    assert load_decompositions(cfg) == {"how many schools?": ["schools", "count"]}
    assert load_decompositions(Config.load(None, dataset="bird_train_pooled")) == {}


# ---- evaluation ---------------------------------------------------------------------------


def test_pure_join_tables_and_breakdowns(tiny_catalog, fake_encoder, tmp_path) -> None:
    e = Example(
        qid="q1",
        source="bird",
        db_id="erp",
        question="Which customers have a sales person?",
        gold_sql="SELECT 1",
        gold_tables=["erp.cust_mst", "erp.cust_rep_xref", "erp.sls_rep"],
        n_gold=3,
        difficulty="simple",
    )
    # No question word matches cust/mst, cust/rep/xref or sls/rep ("customers" folds to
    # "customer", which is not "cust").
    assert pure_join_tables(e) == ["erp.cust_mst", "erp.cust_rep_xref", "erp.sls_rep"]
    with_rep = e.model_copy(update={"question": "Which customers have a rep?"})
    assert pure_join_tables(with_rep) == ["erp.cust_mst"]
    single = e.model_copy(update={"gold_tables": ["erp.vend_mst"], "n_gold": 1})
    assert pure_join_tables(single) == []
    cfg = Config.load(None, **{"k": 3, "m": 5, "paths.index_dir": str(tmp_path)})
    rows = evaluate_retrieval(
        RetrievalPipeline(cfg, tiny_catalog, fake_encoder), [e], lambda x: "", [3]
    )
    keys = set(summarize(rows))
    assert {"k=3", "k=3|bucket=3+", "k=3|join=yes", "k=3|difficulty=simple"} <= keys


def test_stratified_sample_seeded() -> None:
    exs = [
        Example(
            qid=f"bird-{i}", source="bird", db_id="d", question="q", gold_sql="s", n_gold=1 + i % 3
        )
        for i in range(60)
    ]
    a = stratified_sample(exs, 30, 42)
    assert a == stratified_sample(exs, 30, 42) and a != stratified_sample(exs, 30, 43)
    by = {e.qid: e for e in exs}
    assert sorted(gold_bucket(by[q].n_gold) for q in a).count("1") == 10
    assert len(stratified_sample(exs, 100, 42)) == 60  # asking for more returns all


def test_split_paths() -> None:
    dev = Config.load(None, seed=43)
    assert split_path(dev, "e2e_sample").name == "bird_dev_e2e_500_s43.txt"
    train = Config.load(None, dataset="bird_train_pooled")
    assert split_path(train, "tune").name == "bird_train_tune.txt"
    with pytest.raises(ValueError):
        split_path(dev, "tune")  # dev is never used for tuning


def test_ablation_configs_load() -> None:
    for name in ("b3", "b3_evidence", "b4", "b5_crush", "b6_jar", "state_aware_join"):
        Config.load(
            ROOT / "configs" / "default.yaml", ROOT / "configs" / "ablations" / f"{name}.yaml"
        )
    b3 = Config.load(None, ROOT / "configs" / "ablations" / "b3.yaml")
    assert b3.rerank.enabled and b3.rerank.query == "question" and b3.retriever == "dense"
    spider = Config.load(ROOT / "configs" / "spider_union.yaml")
    assert spider.jar.weights == [2, 8, 1, 10, 1]


def test_error_analysis_auto_label() -> None:
    spec = importlib.util.spec_from_file_location("ea", ROOT / "scripts" / "error_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def traj(sent: list[str], etype: str) -> dict:
        return {
            "gold_tables": ["d.a", "d.b"],
            "attempts": [{"tables_sent": sent, "result": {"error_type": etype}}],
        }

    assert mod.auto_label(traj(["d.a"], "ok")) == "missed_table"
    assert mod.auto_label(traj(["d.a", "d.b"], "no_such_column")) == "wrong_column"
    assert mod.auto_label(traj(["d.a", "d.b"], "syntax")) == "model_error"
    assert mod.auto_label(traj(["d.a", "d.b"], "ok")) == "wrong_logic_or_join"


def test_environment_device_override(monkeypatch) -> None:
    monkeypatch.setenv("SCHEMASCOUT_DEVICE", "cuda")
    cfg = Config.load(None)
    assert cfg.embed_device == "cuda" and cfg.rerank.device == "cuda"


def test_no_dev_tuned_file_left() -> None:
    # Tuning moved to BIRD train; a dev-tuned configs/tuned.yaml must not linger.
    tuned = ROOT / "configs" / "tuned.yaml"
    if tuned.exists():
        assert "BIRD train" in tuned.read_text()
