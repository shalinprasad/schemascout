"""Shared retrieval-evaluation loop used by run_retrieval.py and the Tuner."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from schemascout.eval.metrics import RetrievalMetrics
from schemascout.eval.splits import gold_bucket
from schemascout.models import Example, State
from schemascout.retrieval.pipeline import RetrievalPipeline


def evaluate_retrieval(
    pipeline: RetrievalPipeline,
    examples: Sequence[Example],
    evidence_of: Callable[[Example], str],
    ks: Sequence[int],
) -> list[dict]:
    """One row per (question, k) with per-question metrics and the ranking."""
    states = [State(question=e.question, evidence=evidence_of(e)) for e in examples]
    if pipeline.encoder is not None:  # batch-encode all queries once
        pipeline.encoder.warm([s.question for s in states] + [s.evidence for s in states])
        pipeline.encoder.warm([" ".join(p for p in (s.question, s.evidence) if p) for s in states])
    rows = []
    for ex, state in zip(examples, states, strict=True):
        for k in ks:
            out = pipeline.run(state, k=k)
            ranking = [s.table_id for s in out.ranking]
            m = RetrievalMetrics.per_question(ex.gold_tables, ranking, out.tables_sent)
            rows.append(
                {
                    "qid": ex.qid,
                    "k": k,
                    "n_gold": ex.n_gold,
                    "bucket": gold_bucket(ex.n_gold),
                    "gold": ex.gold_tables,
                    "tables_sent": out.tables_sent,
                    "ranking": ranking[: max(ks) * 2],
                    **m,
                }
            )
    return rows


def summarize(rows: Sequence[dict]) -> dict[str, dict]:
    """Mean metrics per k, overall and per gold-table bucket.

    Keys look like "k=5" and "k=5|bucket=3+".
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(f"k={r['k']}", []).append(r)
        groups.setdefault(f"k={r['k']}|bucket={r['bucket']}", []).append(r)
    return {key: RetrievalMetrics.compute(v) for key, v in sorted(groups.items())}
