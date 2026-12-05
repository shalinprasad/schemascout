"""Agent (end-to-end) runs shared by scripts/run_e2e.py and scripts/tune_e2e.py."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from schemascout.agent import SQLExecutor
from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.eval.metrics import ExecutionMetrics, RecoveryMetrics
from schemascout.models import Example
from schemascout.utils.config import Config
from schemascout.utils.tracer import Tracer, run_metadata


def gold_results(examples: Sequence[Example], catalog: SchemaCatalog) -> dict[str, tuple]:
    """qid -> (gold rows, gold has ORDER BY, gold error type); computed once per sample."""
    ex = SQLExecutor(timeout_s=120, max_rows=10**7)
    out = {}
    for e in examples:
        r = ex.execute(e.gold_sql, catalog.db_paths[e.db_id])
        out[e.qid] = (r.rows, ExecutionMetrics.has_order_by(e.gold_sql), r.error_type)
    return out


def run_agent(
    agent,  # noqa: ANN001 - AgentGraph
    examples: Sequence[Example],
    gold: dict[str, tuple],
    mode: str,
    log: Callable[[str], None] = print,
) -> tuple[list[dict], dict]:
    """Run the agent on every example; return (trajectory records, summary).

    EX: the last attempt's rows equal the gold rows (multiset unless gold has ORDER BY).
    """
    trajs, flags = [], []
    for i, e in enumerate(examples, 1):
        t = agent.run(e, mode)
        g_rows, ordered, g_err = gold[e.qid]
        last = t.attempts[-1].result
        t.ex = (
            last.error_type in ("ok", "empty")
            and g_err in ("ok", "empty")
            and ExecutionMetrics.match(last.rows, g_rows, ordered)
        )
        rec = t.model_dump(mode="json") | {
            "gold_tables": e.gold_tables,
            "n_gold": e.n_gold,
            "difficulty": e.difficulty,
            "evidence_ids": agent.evidence_ids(e),
        }
        trajs.append(rec)
        flags.append(bool(t.ex))
        log(f"{i}/{len(examples)} {e.qid} ex={t.ex} calls={t.n_calls} {t.total_ms / 1000:.1f}s")
    summary = ExecutionMetrics.compute(flags) | RecoveryMetrics.compute(
        trajs, {e.qid: e.gold_tables for e in examples}
    )
    lat = sorted(t["total_ms"] / 1000 for t in trajs)
    summary |= {
        "latency_p50_s": lat[len(lat) // 2],
        "latency_p95_s": lat[int(0.95 * (len(lat) - 1))],
        "avg_calls": sum(t["n_calls"] for t in trajs) / len(trajs),
        "first_attempt_ok": sum(t["attempts"][0]["result"]["error_type"] == "ok" for t in trajs)
        / len(trajs),
    }
    return trajs, summary


def save_run(path: Path, cfg: Config, trajs: list[dict], **meta: object) -> None:
    """Write `<path>.jsonl` and `<path>.meta.json` (config, hash, git commit, summary)."""
    with Tracer(path, run_metadata(cfg, kind="e2e", **meta)) as tr:
        for rec in trajs:
            tr.write(rec)
