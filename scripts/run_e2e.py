"""End-to-end experiments E3 (RQ2) and E5 (course proposal) on BIRD dev.

Runs are "method:mode" pairs; `full` means the tuned full SchemaScout (cfg.full_method:
full or full_rerank). Each run merges dataset config -> tuned.yaml -> ablation. Uses the
fixed dev e2e sample for --sample-seed (eval.e2e_sample questions). Every LLM call is
cached on disk, so an interrupted run restarts quickly.
"""

from pathlib import Path

import typer

from schemascout.eval.e2e import gold_results, run_agent, save_run
from schemascout.utils.config import Config
from schemascout.utils.tracer import completed_run
from schemascout.workspace import load_catalog, load_examples, make_agent, make_encoder

# E5: full vs B3 (same calls budget, B3 regenerates with its tables); E3: frozen vs
# re-retrieve for full SchemaScout.
DEFAULT_RUNS = "b3:frozen,full:frozen,full:re_retrieve"


def main(
    config: str = typer.Option("configs/bird.yaml"),
    tuned: str = typer.Option("configs/tuned.yaml"),
    runs: str = typer.Option(DEFAULT_RUNS, help="Comma list of method:mode"),
    sample_seed: int = typer.Option(42, help="Which saved dev e2e sample (42, 43, 44)"),
    limit: int = typer.Option(0, help="Only the first N questions (pilot)"),
    tag: str = typer.Option("", help="Suffix for output file names"),
    overwrite: bool = typer.Option(False, help="Re-run runs whose finished output exists"),
) -> None:
    base = Config.load(config, seed=sample_seed)
    tuned_path = base.resolve(tuned) if Path(base.resolve(tuned)).exists() else None
    if tuned_path is None:
        raise typer.BadParameter("run scripts/tune.py (and tune_e2e.py) first")
    split = "all" if base.dataset == "erp" else "e2e_sample"
    examples = load_examples(base, split)
    if limit:
        examples = examples[:limit]
    catalog = load_catalog(base)
    gold = gold_results(examples, catalog)
    encoder = make_encoder(base)
    full_method = Config.load(config, tuned_path).full_method

    for run in runs.split(","):
        method, mode = run.split(":")
        ablation = full_method if method == "full" else method
        # The LLM seed stays at the config default: only the question sample varies.
        cfg = Config.load(
            config, tuned_path, f"configs/ablations/{ablation}.yaml", **{"agent.mode": mode}
        )
        seed_part = "" if sample_seed == 42 else f"__s{sample_seed}"
        name = f"e2e__{cfg.dataset}__{method}__{mode}{seed_part}{'__' + tag if tag else ''}.jsonl"
        out = cfg.resolve(cfg.paths.results_dir) / "runs" / name
        if not overwrite and completed_run(out, cfg, len(examples)):
            typer.echo(f"== {run}: done already -> {name} (skipped)")
            continue
        agent = make_agent(cfg, ablation, encoder)
        prefix = f"[{run}] "
        trajs, summary = run_agent(
            agent, examples, gold, mode, lambda s, p=prefix: typer.echo(p + s)
        )
        save_run(
            out,
            cfg,
            trajs,
            method=method,
            ablation=ablation,
            mode=mode,
            split=split,
            sample_seed=sample_seed,
            n=len(examples),
            limit=limit,
            tuned_file=str(tuned_path),
            summary=summary,
        )
        typer.echo(
            f"== {run}: EX={summary['ex']:.3f} recovery={summary['recovery_rate']:.3f} "
            f"({summary['recovered']}/{summary['eligible_failed_attempts']})"
        )


if __name__ == "__main__":
    typer.run(main)
