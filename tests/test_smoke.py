"""Phase 0 smoke tests: the environment is installed and wired up correctly.

Fast tests run offline on every `pytest -q`. Tests marked `slow` download the
embedding model or call Ollama; run them with `make test-slow`.
"""

import importlib
import sqlite3
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

PACKAGES = [
    "schemascout",
    "schemascout.catalog",
    "schemascout.retrieval",
    "schemascout.rules",
    "schemascout.agent",
    "schemascout.eval",
    "schemascout.app",
    "schemascout.utils",
]

LIBRARIES = [
    "bm25s",
    "sentence_transformers",
    "faiss",
    "sqlglot",
    "networkx",
    "langgraph",
    "langchain_ollama",
    "pydantic",
    "typer",
    "pandas",
    "scipy",
    "faker",
]


def load_default_config() -> dict:
    """Read configs/default.yaml as a plain dict (the Config class comes later)."""
    return yaml.safe_load(DEFAULT_CONFIG.read_text())


@pytest.mark.parametrize("name", PACKAGES + LIBRARIES)
def test_imports(name: str) -> None:
    importlib.import_module(name)


def test_default_config_has_spec_keys() -> None:
    cfg = load_default_config()
    expected = {
        "dataset",
        "retriever",
        "embed_model",
        "table_doc",
        "fusion",
        "structure",
        "rerank",
        "k",
        "m",
        "agent",
        "llm",
        "exec",
        "seed",
    }
    assert expected <= cfg.keys()
    assert cfg["llm"]["temperature"] == 0


def test_sqlglot_extracts_tables() -> None:
    import sqlglot
    from sqlglot import exp

    sql = "SELECT c.name FROM cust_mst AS c JOIN so_hdr s ON s.cust_id = c.id"
    tables = {t.name for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table)}
    assert tables == {"cust_mst", "so_hdr"}


def test_sqlite_read_only(tmp_path: Path) -> None:
    db = tmp_path / "tiny.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")

    # Same way SQLExecutor will open databases: read-only URI with a timeout.
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    try:
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (2)")
    finally:
        conn.close()


@pytest.mark.slow
def test_embed_five_strings() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(load_default_config()["embed_model"], device="cpu")
    texts = ["customer master", "sales order header", "invoice line", "vendor", "payment"]
    vecs = model.encode(texts, normalize_embeddings=True)
    assert vecs.shape[0] == 5
    # Normalized vectors: self-similarity is 1.
    assert abs(float(vecs[0] @ vecs[0]) - 1.0) < 1e-4


@pytest.mark.slow
@pytest.mark.needs_ollama
def test_ollama_answers() -> None:
    from langchain_ollama import ChatOllama

    llm_cfg = load_default_config()["llm"]
    llm = ChatOllama(model=llm_cfg["model"], temperature=llm_cfg["temperature"])
    try:
        reply = llm.invoke("Reply with only this SQL: SELECT 1")
    except Exception as err:  # server not running or model not pulled
        pytest.skip(f"Ollama not available: {err}")
    assert "select" in str(reply.content).lower()
