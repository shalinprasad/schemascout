"""Shared small fixtures: a tiny ERP-like SQLite DB and a fake encoder (no downloads)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from schemascout.catalog import SchemaCatalog
from schemascout.utils.text import tokenize


class FakeEncoder:
    """Bag-of-words hashing encoder with the same interface as retrieval.Encoder."""

    model_name = "fake-hash-64"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    def warm(self, texts: list[str]) -> None:
        pass

    def query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


TINY_DDL = [
    "CREATE TABLE cust_mst (cust_id INTEGER PRIMARY KEY, cust_nm TEXT, cust_tier_cd TEXT "
    "REFERENCES cust_tier(cust_tier_cd), open_dt TEXT)",
    "CREATE TABLE cust_tier (cust_tier_cd TEXT PRIMARY KEY, tier_desc TEXT)",
    "CREATE TABLE so_hdr (so_id INTEGER PRIMARY KEY, cust_id INTEGER REFERENCES cust_mst(cust_id), "
    "ord_dt TEXT, tot_amt REAL)",
    "CREATE TABLE so_line (so_id INTEGER REFERENCES so_hdr(so_id), line_no INTEGER, "
    "item_id INTEGER "
    "REFERENCES inv_mst(item_id), qty INTEGER, PRIMARY KEY (so_id, line_no))",
    "CREATE TABLE inv_mst (item_id INTEGER PRIMARY KEY, item_desc TEXT, list_prc REAL)",
    "CREATE TABLE cust_rep_xref (cust_id INTEGER REFERENCES cust_mst(cust_id), rep_id INTEGER "
    "REFERENCES sls_rep(rep_id))",
    "CREATE TABLE sls_rep (rep_id INTEGER PRIMARY KEY, rep_nm TEXT)",
    "CREATE TABLE vend_mst (vend_id INTEGER PRIMARY KEY, vend_nm TEXT)",
]
TINY_ROWS = {
    "cust_tier": [("GLD", "Gold"), ("SLV", "Silver")],
    "cust_mst": [(1, "Acme", "GLD", "2020-01-01"), (2, "Beta", "SLV", "2025-05-01")],
    "so_hdr": [(10, 1, "2026-01-02", 500.0), (11, 2, "2026-02-03", 50.0)],
    "so_line": [(10, 1, 100, 5), (11, 1, 101, 1)],
    "inv_mst": [(100, "Hex bolt", 1.5), (101, "Ball valve", 30.0)],
    "cust_rep_xref": [(1, 7), (2, 7)],
    "sls_rep": [(7, "Pat")],
    "vend_mst": [(1, "Bolt Supply")],
}


@pytest.fixture
def tiny_db(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.sqlite"
    conn = sqlite3.connect(path)
    for ddl in TINY_DDL:
        conn.execute(ddl)
    for table, rows in TINY_ROWS.items():
        marks = ",".join("?" * len(rows[0]))
        conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def tiny_catalog(tiny_db: Path) -> SchemaCatalog:
    cat = SchemaCatalog()
    descriptions = {
        "cust_mst": {"description": "Customer master", "columns": {"open_dt": "Account open date"}},
        "cust_tier": {"description": "Customer tiers Gold Silver", "columns": {}},
        "so_hdr": {"description": "Sales order header", "columns": {}},
        "so_line": {"description": "Sales order lines", "columns": {}},
        "inv_mst": {"description": "Item master", "columns": {}},
        "cust_rep_xref": {"description": "Customer to sales rep assignment", "columns": {}},
        "sls_rep": {"description": "Sales representatives", "columns": {}},
        "vend_mst": {"description": "Vendor master", "columns": {}},
    }
    cat.add_sqlite("erp", tiny_db, descriptions=descriptions)
    return cat


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()
