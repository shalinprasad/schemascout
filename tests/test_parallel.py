"""Parallel, resumable evaluation (used for B6 JAR) gives the same rows as the plain loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import FakeEncoder
from schemascout.catalog import SchemaCatalog
from schemascout.eval.parallel import evaluate_retrieval_parallel, read_checkpoint, set_pipeline
from schemascout.eval.runner import evaluate_retrieval
from schemascout.models import Example
from schemascout.retrieval import RetrievalPipeline
from schemascout.utils.config import Config

QUESTIONS = [
    ("q1", "customer orders total amount", ["erp.cust_mst", "erp.so_hdr"]),
    ("q2", "which sales rep serves each customer", ["erp.cust_mst", "erp.cust_rep_xref"]),
    ("q3", "item list price", ["erp.inv_mst"]),
    ("q4", "vendor names", ["erp.vend_mst"]),
]


def _cfg(tmp: Path) -> Config:
    over = {"retriever": "jar", "k": 2, "m": 6, "paths.index_dir": str(tmp)}
    return Config.load(None, **over).model_copy(
        update={"jar": Config.load(None).jar.model_copy(update={"candidates": 6})}
    )


def _pipe(db: str, tmp: str) -> RetrievalPipeline:
    cat = SchemaCatalog()
    cat.add_sqlite("erp", Path(db))
    return RetrievalPipeline(_cfg(Path(tmp)), cat, FakeEncoder())


def _init(db: str, tmp: str) -> None:  # runs in each spawned worker
    set_pipeline(_pipe(db, tmp))


def test_parallel_matches_plain_loop_and_resumes(tiny_db, tmp_path) -> None:
    exs = [
        Example(
            qid=q,
            source="bird",
            db_id="erp",
            question=t,
            gold_sql="s",
            gold_tables=g,
            n_gold=len(g),
        )
        for q, t, g in QUESTIONS
    ]
    ev = {e.qid: "" for e in exs}
    ks = [2, 4]
    plain = evaluate_retrieval(_pipe(str(tiny_db), str(tmp_path)), exs, lambda e: "", ks)

    ckpt = tmp_path / "run.jsonl.partial"
    init = (_init, (str(tiny_db), str(tmp_path)))
    cfg = _cfg(tmp_path)
    par = evaluate_retrieval_parallel(cfg, exs, ev, ks, ckpt, workers=2, init=init)
    assert json.loads(json.dumps(par)) == json.loads(json.dumps(plain))

    # Resume: keep q1 complete, q2 with only one of its two k rows and a torn last line.
    lines = ckpt.read_text().splitlines()
    by_q = {}
    for line in lines:
        by_q.setdefault(json.loads(line)["qid"], []).append(line)
    ckpt.write_text("\n".join(by_q["q1"] + by_q["q2"][:1]) + '\n{"qid": "q3", "k"')
    assert set(read_checkpoint(ckpt, len(ks))) == {"q1"}
    again = evaluate_retrieval_parallel(cfg, exs, ev, ks, ckpt, workers=2, init=init)
    assert json.loads(json.dumps(again)) == json.loads(json.dumps(plain))
    assert set(read_checkpoint(ckpt, len(ks))) == {"q1", "q2", "q3", "q4"}


class _CrashingModel:
    """Stands in for a mip model whose CBC solve crashes the process."""

    def optimize(self, max_seconds: float) -> None:
        import os
        import signal

        os.kill(os.getpid(), signal.SIGSEGV)


def test_isolated_solve_same_result_and_crash_gives_fallback(tiny_catalog, monkeypatch) -> None:
    from schemascout.models import State
    from schemascout.retrieval.jar import JarSelector, _solve_isolated

    assert _solve_isolated(_CrashingModel(), [], 1.0) == ("CRASHED", None)
    if not sys.platform.startswith("linux"):
        pytest.skip("fork without exec is unreliable on macOS; checked on Linux (Colab)")
    cfg = Config.load(None).jar.model_copy(update={"candidates": 6})
    sel = JarSelector(tiny_catalog, FakeEncoder(), cfg)
    pipe = RetrievalPipeline(Config.load(None, retriever="dense"), tiny_catalog, FakeEncoder())
    for q, _, _ in QUESTIONS:
        state = State(question=q, db_id="erp")
        cands = pipe.rank(state, 6)
        monkeypatch.delenv("SCHEMASCOUT_JAR_ISOLATE", raising=False)
        monkeypatch.setattr("sys.platform", "darwin")
        plain = sel.select(state, cands, 2)
        monkeypatch.setenv("SCHEMASCOUT_JAR_ISOLATE", "1")
        assert sel.select(state, cands, 2) == plain


class _HangInChildModel:
    """Hangs when solved in a forked child, solves at once in the parent process."""

    def __init__(self) -> None:
        import os

        self.parent = os.getpid()

    def optimize(self, max_seconds: float):  # noqa: ANN201
        import os
        import time
        from types import SimpleNamespace

        if os.getpid() != self.parent:
            time.sleep(3600)
        return SimpleNamespace(name="OPTIMAL")


def test_hung_solver_child_is_retried_then_solved_in_process() -> None:
    from types import SimpleNamespace

    from schemascout.retrieval.jar import _solve_isolated

    xs = [SimpleNamespace(x=1.0), SimpleNamespace(x=0.0)]
    got = _solve_isolated(_HangInChildModel(), xs, 1.0, hang_s=0.5, tries=2)
    assert got == ("OPTIMAL", [1.0, 0.0])


def test_jar_column_values_with_non_utf8_text(tmp_path) -> None:
    import sqlite3

    from schemascout.retrieval.jar import JarSelector

    db = tmp_path / "latin.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, first_name TEXT)")
    conn.execute(
        "INSERT INTO people VALUES (1, CAST(? AS TEXT))", ("Selin G\xfclseren".encode("latin-1"),)
    )
    conn.execute("INSERT INTO people VALUES (2, 'Ann')")
    conn.commit()
    conn.close()
    cat = SchemaCatalog()
    cat.add_sqlite("latin", db)
    sel = JarSelector(cat, FakeEncoder(), Config.load(None).jar)
    vals, uniq = sel._column("latin.people", "first_name")
    assert vals == frozenset({"Selin Glseren", "Ann"}) and uniq == 1.0
