"""scripts/jar_analysis.py on two tiny run files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jar_analysis", ROOT / "scripts" / "jar_analysis.py")
ja = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ja)


def _row(qid: str, k: int, gold: str, ranking: list[str]) -> dict:
    return {
        "qid": qid,
        "k": k,
        "gold": [gold],
        "ranking": ranking,
        "coverage": float(gold in ranking[:k]),
    }


def test_small_database_split_and_dense_order(tmp_path) -> None:
    dense_rank = ["small.a", "small.b", "big.a", "big.b", "big.c"]
    jar_rank = ["big.a", "big.b", "big.c", "small.a", "small.b"]  # JAR picked 3 big tables
    jar = [_row("q1", 3, "small.a", jar_rank), _row("q2", 3, "big.a", dense_rank)]
    dense = [_row("q1", 3, "small.a", dense_rank), _row("q2", 3, "big.a", dense_rank)]
    for name, rows in (("b6_jar", jar), ("dense", dense)):
        with (tmp_path / f"retrieval__d__{name}.jsonl").open("w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    sizes = ja.db_sizes(tmp_path, "d", "-")
    assert sizes == {"small": 2, "big": 3}
    (s,) = ja.analyse(
        ja.load_rows(tmp_path / "retrieval__d__b6_jar.jsonl"),
        ja.load_rows(tmp_path / "retrieval__d__dense.jsonl"),
        sizes,
    )
    assert s["n"] == 2 and s["dense_order"] == 1 and s["small_db"] == 1
    assert s["small_db_jar"] == 0.0 and s["small_db_dense"] == 100.0 and s["other_jar"] == 100.0
