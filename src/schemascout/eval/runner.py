"""Shared retrieval-evaluation loop used by run_retrieval.py and the Tuner."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from schemascout.eval.metrics import RetrievalMetrics
from schemascout.eval.splits import gold_bucket
from schemascout.models import Example, State
from schemascout.retrieval.pipeline import RetrievalPipeline
from schemascout.utils.text import tokenize


def _stem(word: str) -> str:
    """Very light plural folding so "schools" matches "school"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def pure_join_tables(example: Example) -> list[str]:
    """Gold tables that share no word with the question (proposal: "a pure join table,
    no question-word overlap"). Only multi-table questions can have one; the table
    name is split into words (`cust_rep_xref` -> cust, rep, xref)."""
    if example.n_gold < 2:
        return []
    q = {_stem(w) for w in tokenize(example.question)}
    out = []
    for tid in example.gold_tables:
        name = tid.split(".", 1)[1]
        if not {_stem(w) for w in tokenize(name)} & q:
            out.append(tid)
    return out


def evaluate_retrieval(
    pipeline: RetrievalPipeline,
    examples: Sequence[Example],
    evidence_of: Callable[[Example], str],
    ks: Sequence[int],
) -> list[dict]:
    """One row per (question, k) with per-question metrics and the ranking."""
    per_db = pipeline.cfg.scope == "per_db"
    states = [
        State(
            question=e.question,
            evidence=evidence_of(e),
            db_scope=e.db_id if per_db else "",
        )
        for e in examples
    ]
    if pipeline.encoder is not None:  # batch-encode all queries once
        pipeline.encoder.warm([s.question for s in states] + [s.evidence for s in states])
        pipeline.encoder.warm([" ".join(p for p in (s.question, s.evidence) if p) for s in states])
    # The ranking step does not depend on k when every k <= m (it always ranks the top
    # max(m, k) = m tables), except for B5/B6, which pick k tables. So rank each question
    # once and run only the structure step per k: same output, the reranker runs once
    # instead of once per k.
    rank_once = pipeline.cfg.retriever not in ("crush", "jar") and max(ks) <= pipeline.cfg.m
    rows = []
    for ex, state in zip(examples, states, strict=True):
        ranked = pipeline.rank(state, max(ks)) if rank_once else None
        for k in ks:
            if ranked is not None:  # copies: the structure step rescores in place
                out = pipeline.structure([s.model_copy(deep=True) for s in ranked], k)
            else:
                out = pipeline.run(state, k=k)
            ranking = [s.table_id for s in out.ranking]
            m = RetrievalMetrics.per_question(ex.gold_tables, ranking, out.tables_sent)
            rows.append(
                {
                    "qid": ex.qid,
                    "k": k,
                    "n_gold": ex.n_gold,
                    "bucket": gold_bucket(ex.n_gold),
                    "join_table": bool(pure_join_tables(ex)),
                    "difficulty": ex.difficulty,
                    "gold": ex.gold_tables,
                    "tables_sent": out.tables_sent,
                    "ranking": ranking[: max(ks) * 2],
                    **m,
                }
            )
    return rows


def summarize(rows: Sequence[dict]) -> dict[str, dict]:
    """Mean metrics per k: overall, per gold-table bucket, by whether the gold set has a
    pure join table, and per BIRD difficulty.

    Keys look like "k=5", "k=5|bucket=3+", "k=5|join=yes", "k=5|difficulty=simple".
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        k = f"k={r['k']}"
        groups.setdefault(k, []).append(r)
        groups.setdefault(f"{k}|bucket={r['bucket']}", []).append(r)
        if "join_table" in r:
            groups.setdefault(f"{k}|join={'yes' if r['join_table'] else 'no'}", []).append(r)
        if r.get("difficulty"):
            groups.setdefault(f"{k}|difficulty={r['difficulty']}", []).append(r)
    return {key: RetrievalMetrics.compute(v) for key, v in sorted(groups.items())}
