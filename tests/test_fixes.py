"""Tests for the 2026-12-05 fixes: explicit BM25 parameters, reranker batch size,
tuned weights required, encoder + index hash in run metadata, and bird_pooled."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest
import typer

from schemascout.catalog import SchemaCatalog
from schemascout.models import Example, ScoredTable, State
from schemascout.retrieval import CrossEncoderReranker, RetrievalPipeline
from schemascout.utils.config import Config
from schemascout.utils.text import tokenize
from schemascout.utils.tracer import run_metadata
from schemascout.workspace import build_catalog, check_gold_in_index, load_examples

ROOT = Path(__file__).resolve().parents[1]


def _db(path: Path, ddl: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    for d in ddl:
        conn.execute(d)
    conn.commit()
    conn.close()
    return path


def test_bm25_params_come_from_config(tiny_catalog) -> None:
    cfg = Config.load(retriever="bm25", **{"bm25.k1": 1.2, "bm25.b": 0.3})
    bm25 = RetrievalPipeline(cfg, tiny_catalog).retriever._bm25
    assert (bm25.k1, bm25.b, bm25.method) == (1.2, 0.3, "lucene")
    default = Config.load()
    assert (default.bm25.k1, default.bm25.b, default.bm25.method) == (0.9, 0.4, "lucene")
    assert Config.load(ROOT / "configs/erp.yaml").bm25.k1 == 1.5  # ERP pinned as run


def test_tokenizer_splits_identifiers() -> None:
    assert tokenize("column AvgScrMath (x)") == ["column", "avg", "scr", "math", "x"]


def test_reranker_passes_batch_size() -> None:
    seen = {}

    class Model:
        def predict(self, pairs, batch_size, show_progress_bar):  # noqa: ANN001,ANN201
            seen["batch_size"] = batch_size
            return [0.0] * len(pairs)

    r = CrossEncoderReranker("m", {"a.t": "doc"}, batch_size=7)
    r._model = Model()
    r.rerank(State(question="q"), [ScoredTable(table_id="a.t", score=1.0, rank=1)])
    assert seen["batch_size"] == 7
    assert Config.load().rerank.batch_size == 32


def test_run_retrieval_requires_tuned_weights(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("rr", ROOT / "scripts/run_retrieval.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    with pytest.raises(typer.BadParameter, match="allow-untuned"):
        rr.main(
            config="configs/bird.yaml",
            tuned=str(tmp_path / "missing.yaml"),
            methods="bm25",
            scope="pooled",
            evidence="gold",
            tag="",
            allow_untuned=False,
            doc_layout="",
            overwrite=False,
        )


def test_run_metadata_has_encoder_and_index_hash() -> None:
    cfg = Config.load()
    m = run_metadata(cfg, kind="x")
    assert m["encoder"] == cfg.embed_model and m["index_hash"] == cfg.index_hash()


def _bird_split(root: Path, split: str, dbs: dict[str, list[str]]) -> None:
    import json

    meta = []
    for db, ddl in dbs.items():
        _db(root / f"{split}_databases" / db / f"{db}.sqlite", ddl)
        meta.append(
            {
                "db_id": db,
                "table_names_original": [],
                "column_names_original": [[-1, "*"]],
                "foreign_keys": [],
            }
        )
    (root / f"{split}_tables.json").write_text(json.dumps(meta))


def test_bird_pooled_catalog_and_questions(tmp_path) -> None:
    import json

    dev, train = tmp_path / "bird", tmp_path / "bird_train"
    _bird_split(
        dev,
        "dev",
        {
            "shop": [
                "CREATE TABLE cust (id INTEGER PRIMARY KEY)",
                "CREATE TABLE ord (id INTEGER, cust_id INTEGER REFERENCES cust(id))",
            ]
        },
    )
    _bird_split(train, "train", {"zoo": ["CREATE TABLE animal (id INTEGER PRIMARY KEY)"]})
    (dev / "dev.json").write_text(
        json.dumps(
            [
                {
                    "question_id": 0,
                    "db_id": "shop",
                    "question": "orders per customer",
                    "evidence": "",
                    "SQL": "SELECT count(*) FROM ord JOIN cust ON ord.cust_id = cust.id",
                    "difficulty": "simple",
                }
            ]
        )
    )
    (train / "train.json").write_text(
        json.dumps([{"db_id": "zoo", "question": "x", "SQL": "SELECT 1"}])
    )
    cfg = Config.load(
        ROOT / "configs/bird_pooled.yaml",
        **{"paths.bird_dir": str(dev), "paths.bird_train_dir": str(train)},
    )
    cat = build_catalog(cfg)
    assert sorted(cat.db_paths) == ["shop", "zoo"]
    assert cat.ids() == ["shop.cust", "shop.ord", "zoo.animal"]
    assert cat.fk_edges() == [("shop.cust", "shop.ord")]  # per database only
    ex = load_examples(cfg, "all")
    assert [e.qid for e in ex] == ["bird-0"]  # dev questions only, never train
    check_gold_in_index(ex, cat)
    assert cfg.eval.ks == [3, 5, 10, 20]


def test_merged_rejects_repeated_databases(tiny_catalog) -> None:
    with pytest.raises(ValueError, match="more than one catalog"):
        SchemaCatalog.merged(tiny_catalog, tiny_catalog)


def test_gold_check_fails_loudly(tiny_catalog) -> None:
    ex = Example(
        qid="q1", source="bird", db_id="erp", question="q", gold_sql="", gold_tables=["erp.nope"]
    )
    with pytest.raises(ValueError, match="not in the index"):
        check_gold_in_index([ex], tiny_catalog)


# ---- budget document layout (truncation fix) ---------------------------------------


def _words(text: str) -> int:
    """Fake token counter: whitespace words + 2 special tokens."""
    return len(text.split()) + 2


def test_budget_layout_order_and_all_names(tiny_catalog) -> None:
    from schemascout.catalog.table_doc import TableDocBuilder
    from schemascout.utils.config import TableDocOpts

    doc = TableDocBuilder(tiny_catalog, _words).build("erp.cust_mst", TableDocOpts())
    lines = doc.splitlines()
    assert lines[0] == "table cust_mst (cust mst)"
    assert lines[1].startswith("related tables: cust_tier")  # FK neighbours second
    assert lines[2].startswith("columns: ") and "open_dt (open dt)" in lines[2]
    for c in tiny_catalog.get("erp.cust_mst").columns:
        assert c.name in lines[2]  # every column name before any description
    assert any("Account open date" in x for x in lines[3:])  # enrichment after the names


def test_budget_layout_drops_split_names_when_over_budget(tiny_catalog) -> None:
    from schemascout.catalog.table_doc import TableDocBuilder
    from schemascout.utils.config import TableDocOpts

    doc = TableDocBuilder(tiny_catalog, _words).build("erp.cust_mst", TableDocOpts(max_tokens=8))
    names = doc.splitlines()[2]
    assert "(open dt)" not in names and "open_dt" in names  # one form per name

    b = TableDocBuilder(tiny_catalog, _words)
    b.build("erp.cust_mst", TableDocOpts(max_tokens=3))
    assert "erp.cust_mst" in b.names_over_limit  # names alone do not fit: recorded


def test_budget_layout_needs_a_counter(tiny_catalog) -> None:
    from schemascout.catalog.table_doc import TableDocBuilder
    from schemascout.utils.config import TableDocOpts

    with pytest.raises(ValueError, match="count_tokens"):
        TableDocBuilder(tiny_catalog).build("erp.cust_mst", TableDocOpts())


def test_doc_length_stats() -> None:
    from schemascout.catalog.table_doc import doc_length_stats

    s = doc_length_stats({"a.x": "one two", "a.y": "w " * 20}, _words, limit=10)
    assert (s["n_over_limit"], s["max_tokens"], s["over_limit"][0]["table"]) == (1, 22, "a.y")


def test_legacy_layout_keeps_old_index_hash() -> None:
    cfg = Config.load(
        ROOT / "configs/bird.yaml",
        **{"table_doc.layout": "legacy", "embed_model": "BAAI/bge-small-en-v1.5"},
    )
    assert cfg.index_hash() == "3d75034ddad4"  # the existing bge-small BIRD dev index
    assert Config.load(ROOT / "configs/erp.yaml").table_doc.layout == "legacy"


def test_completed_run_checks_hash_and_rows(tmp_path) -> None:
    import json

    from schemascout.utils.tracer import completed_run

    cfg = Config.load()
    out = tmp_path / "r.jsonl"
    out.write_text('{"a": 1}\n{"a": 2}\n')
    out.with_suffix(".meta.json").write_text(json.dumps({"config_hash": cfg.hash()}))
    assert completed_run(out, cfg, 2)
    assert not completed_run(out, cfg, 3)  # cut short
    assert not completed_run(out, Config.load(seed=7), 2)  # other config
