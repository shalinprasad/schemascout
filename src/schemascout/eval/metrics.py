"""Retrieval, execution and recovery metrics (docs/spec.md section 9.1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import sqlglot
from sqlglot import exp


class RetrievalMetrics:
    """Per-question and mean recall@k, coverage@k, MRR and tables sent.

    - recall: share of gold tables among the tables sent
    - coverage: 1 if every gold table was sent, else 0 (main retrieval metric)
    - mrr: mean over gold tables of 1/rank in the full ranking (0 if not ranked)
    - tables_sent: number of tables in the prompt (k plus join-path additions)
    """

    @staticmethod
    def per_question(gold: Sequence[str], ranking: Sequence[str], sent: Sequence[str]) -> dict:
        gold_set = set(gold)
        if not gold_set:
            return {"recall": 0.0, "coverage": 0.0, "mrr": 0.0, "tables_sent": len(sent)}
        hit = gold_set & set(sent)
        pos = {t: i + 1 for i, t in enumerate(ranking)}
        rr = [1.0 / pos[g] if g in pos else 0.0 for g in gold_set]
        return {
            "recall": len(hit) / len(gold_set),
            "coverage": float(hit == gold_set),
            "mrr": sum(rr) / len(rr),
            "tables_sent": len(sent),
        }

    @staticmethod
    def compute(rows: Sequence[dict]) -> dict[str, float]:
        """Mean of the per-question dicts."""
        if not rows:
            return {}
        keys = ["recall", "coverage", "mrr", "tables_sent"]
        return {k: sum(r[k] for r in rows) / len(rows) for k in keys} | {"n": len(rows)}


class ExecutionMetrics:
    """EX: predicted result set equals gold result set.

    Rows compare as multisets (order-insensitive) unless the gold SQL has a top-level
    ORDER BY, then as ordered lists. Column names are ignored, as in BIRD.
    """

    @staticmethod
    def has_order_by(sql: str) -> bool:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError:
            return "order by" in sql.lower()
        return tree.args.get("order") is not None

    @staticmethod
    def _norm(row: Sequence[Any]) -> tuple:
        out = []
        for v in row:
            if isinstance(v, float):
                v = round(v, 6)  # avoid 0.1+0.2 style mismatches
            out.append(v)
        return tuple(out)

    @classmethod
    def match(
        cls, pred_rows: Sequence[Sequence], gold_rows: Sequence[Sequence], ordered: bool
    ) -> bool:
        pred = [cls._norm(r) for r in pred_rows]
        gold = [cls._norm(r) for r in gold_rows]
        if ordered:
            return pred == gold
        return Counter(pred) == Counter(gold)

    @staticmethod
    def compute(flags: Sequence[bool]) -> dict[str, float]:
        return {"ex": sum(flags) / len(flags) if flags else 0.0, "n": len(flags)}


class RecoveryMetrics:
    """Share of failed attempts where re-retrieval added a missing gold table.

    A trajectory contributes one event per failed attempt that was followed by another
    attempt and had at least one gold table missing from its tables sent.
    """

    @staticmethod
    def events(trajectory: dict, gold: Sequence[str]) -> list[bool]:
        gold_set = set(gold)
        out = []
        attempts = trajectory["attempts"]
        for prev, nxt in zip(attempts, attempts[1:], strict=False):
            if prev["result"]["error_type"] == "ok":
                continue
            missing = gold_set - set(prev["tables_sent"])
            if not missing:
                continue
            out.append(bool(missing & set(nxt["tables_sent"])))
        return out

    @classmethod
    def compute(cls, trajectories: Sequence[dict], gold_by_qid: dict[str, Sequence[str]]) -> dict:
        ev = [e for t in trajectories for e in cls.events(t, gold_by_qid[t["qid"]])]
        return {
            "recovery_rate": sum(ev) / len(ev) if ev else 0.0,
            "recovered": sum(ev),
            "eligible_failed_attempts": len(ev),
        }


def tables_in_sql(sql: str) -> set[str]:
    """Lowercase table names in a SQL string (empty set if it does not parse)."""
    try:
        return {t.name.lower() for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table)}
    except sqlglot.errors.ParseError:
        return set()
