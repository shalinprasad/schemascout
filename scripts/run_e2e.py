"""End-to-end evaluation (experiments X4, X5): agent runs with EX and recovery rate.

Runs are "method:mode" pairs; each merges dataset config -> tuned.yaml -> ablation.
BIRD uses the saved 150-question e2e sample; ERP all 60 questions. Every LLM call is
cached on disk, so an interrupted run restarts quickly.
"""

from pathlib import Path

import typer

from schemascout.agent import SQLExecutor
from schemascout.eval import ExecutionMetrics, RecoveryMetrics
from schemascout.retrieval import Encoder
from schemascout.utils.config import Config
from schemascout.utils.tracer import Tracer, run_metadata
from schemascout.workspace import load_catalog, load_examples, make_agent

DEFAULT_RUNS = "dense:frozen,full:frozen,full:re_retrieve"


def main(
    config: str = typer.Option("configs/erp.yaml"),
    tuned: str = typer.Option("configs/tuned.yaml"),
    runs: str = typer.Option(DEFAULT_RUNS, help="Comma list of method:mode"),
    limit: int = typer.Option(0, help="Only the first N questions (pilot)"),
    tag: str = typer.Option("", help="Suffix for output file names"),
) -> None:
    base = Config.load(config)
    tuned_path = base.resolve(tuned) if Path(base.resolve(tuned)).exists() else None
    split = "all" if base.dataset == "erp" else "e2e_sample"
    examples = load_examples(base, split)
    if limit:
        examples = examples[:limit]
    catalog = load_catalog(base)
    gold_exec = SQLExecutor(timeout_s=120, max_rows=10**7)
    gold = {}
    for e in examples:  # gold results once, shared by all runs
        r = gold_exec.execute(e.gold_sql, catalog.db_paths[e.db_id])
        gold[e.qid] = (r.rows, ExecutionMetrics.has_order_by(e.gold_sql), r.error_type)
    encoder = Encoder(base.embed_model)

    for run in runs.split(","):
        method, mode = run.split(":")
        cfg = Config.load(
            config, tuned_path, f"configs/ablations/{method}.yaml", **{"agent.mode": mode}
        )
        agent = make_agent(cfg, method, encoder)
        name = f"e2e__{cfg.dataset}__{method}__{mode}{'__' + tag if tag else ''}.jsonl"
        out = cfg.resolve(cfg.paths.results_dir) / "runs" / name
        trajs, flags = [], []
        with Tracer(out, {}) as tr:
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
                    "evidence_ids": agent.evidence_ids(e),
                }
                tr.write(rec)
                trajs.append(rec)
                flags.append(bool(t.ex))
                typer.echo(
                    f"[{run}] {i}/{len(examples)} {e.qid} ex={t.ex} calls={t.n_calls} "
                    f"{t.total_ms / 1000:.1f}s llm_calls={agent.generator.llm.calls}"
                )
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
        meta = run_metadata(
            cfg,
            kind="e2e",
            method=method,
            mode=mode,
            split=split,
            n=len(examples),
            limit=limit,
            tuned_file=str(tuned_path) if tuned_path else None,
            summary=summary,
        )
        Tracer(out.with_suffix(".tmp.jsonl"), meta).close()  # writes the .meta.json next to it
        out.with_suffix(".tmp.meta.json").replace(out.with_suffix(".meta.json"))
        out.with_suffix(".tmp.jsonl").unlink()
        typer.echo(
            f"== {run}: EX={summary['ex']:.3f} recovery={summary['recovery_rate']:.3f} "
            f"({summary['recovered']}/{summary['eligible_failed_attempts']})"
        )


if __name__ == "__main__":
    typer.run(main)
