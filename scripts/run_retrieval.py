"""Retrieval experiments E1, E2, E4 (course proposal) for one dataset config.

For each method in configs/ablations/, merges: dataset config -> tuned.yaml
(required unless --allow-untuned) -> ablation config, then writes per-question rows to
results/runs/retrieval__<dataset>[__per_db][__<tag>]__<method>.jsonl with a .meta.json.
BIRD dev, bird_pooled (dev questions over dev + train tables) and SpiderUnion are
evaluated on all their questions; BIRD train is only for tuning (scripts/tune.py) and
is refused here. On BIRD, every gold table must be in the index or the run stops.
"""

import fcntl
import os
from pathlib import Path

import typer

from schemascout.eval.parallel import evaluate_retrieval_parallel
from schemascout.eval.runner import evaluate_retrieval, summarize
from schemascout.utils.config import Config
from schemascout.utils.tracer import Tracer, completed_run, run_metadata
from schemascout.workspace import (
    check_gold_in_index,
    load_catalog,
    load_examples,
    make_encoder,
    make_evidence,
    make_llm,
    make_pipeline,
)

# B1 bm25, B2 dense, B3 dense+rerank, E2 controls and ours, E4 structure ablations.
# B5/B6 are run separately (b5_crush needs the LLM on a GPU; b6_jar is slow).
DEFAULT_METHODS = (
    "bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware,"
    "state_aware_fk,state_aware_join,full,full_rerank"
)


def main(
    config: str = typer.Option("configs/bird.yaml"),
    tuned: str = typer.Option("configs/tuned.yaml", help="Tuned weights (required)"),
    methods: str = typer.Option(DEFAULT_METHODS, help="Comma list of configs/ablations names"),
    scope: str = typer.Option("pooled", help="pooled, or per_db (harness check)"),
    evidence: str = typer.Option("gold", help="gold, or retrieved (BIRD train top-1)"),
    tag: str = typer.Option("", help="Suffix for output names"),
    allow_untuned: bool = typer.Option(
        False, help="Run without tuned.yaml on purpose (config defaults; recorded in metadata)"
    ),
    doc_layout: str = typer.Option("", help="Override table_doc.layout (budget or legacy)"),
    overwrite: bool = typer.Option(False, help="Re-run methods whose finished output exists"),
) -> None:
    over = {"scope": scope, "evidence.source": evidence}
    if doc_layout:
        over["table_doc.layout"] = doc_layout
    base = Config.load(config, **over)
    if base.dataset == "bird_train_pooled":
        raise typer.BadParameter("BIRD train is for tuning only; report on dev")
    tuned_path = base.resolve(tuned) if Path(base.resolve(tuned)).exists() else None
    # A failed tuning step must not silently fall back to the default weights.
    if tuned_path is None and not allow_untuned:
        raise typer.BadParameter(
            f"{tuned} not found: run scripts/tune.py first, or pass --allow-untuned"
        )
    encoder = make_encoder(base)
    examples = load_examples(base, "all")
    if base.dataset in ("bird_dev_pooled", "bird_pooled"):
        check_gold_in_index(examples, load_catalog(base))
    ev = make_evidence(base, encoder)
    ev_cache = {e.qid: ev.get(e) for e in examples}  # same P for every method
    llm = None
    suffix = (
        ("__per_db" if scope == "per_db" else "")
        + ("__retrieved_evidence" if evidence == "retrieved" else "")
        + (f"__{doc_layout}_docs" if doc_layout == "legacy" else "")
        + (f"__{tag}" if tag else "")
    )

    for method in methods.split(","):
        cfg = Config.load(
            config,
            tuned_path,
            f"configs/ablations/{method}.yaml",
            **over,
        )
        out = (
            cfg.resolve(cfg.paths.results_dir)
            / "runs"
            / f"retrieval__{cfg.dataset}{suffix}__{method}.jsonl"
        )
        n_rows = len(examples) * len(cfg.eval.ks)
        if not overwrite and completed_run(out, cfg, n_rows):
            typer.echo(f"{cfg.dataset}{suffix} {method:16s} done already -> {out.name} (skipped)")
            continue
        lock = None
        if cfg.retriever == "jar":
            # B6 is slow: one process at a time per output (a second one waits here and
            # then finds the run done), several workers, and a checkpoint to resume from.
            lock = open(f"/tmp/{out.name}.lock", "w")  # noqa: SIM115 - held until written
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not overwrite and completed_run(out, cfg, n_rows):
                typer.echo(f"{cfg.dataset}{suffix} {method:16s} done already -> {out.name}")
                lock.close()
                continue
            workers = int(os.environ.get("SCHEMASCOUT_JAR_WORKERS", "1"))
            ckpt = out.with_name(out.name + ".partial")
            rows = evaluate_retrieval_parallel(cfg, examples, ev_cache, cfg.eval.ks, ckpt, workers)
        else:
            if cfg.retriever == "crush" and llm is None:
                llm = make_llm(cfg)
            catalog = load_catalog(cfg)
            pipe = make_pipeline(cfg, catalog, encoder, llm)
            rows = evaluate_retrieval(pipe, examples, lambda e: ev_cache[e.qid], cfg.eval.ks)
        summary = summarize(rows)
        meta = run_metadata(
            cfg,
            kind="retrieval",
            method=method,
            split="all",
            n=len(examples),
            tuned_file=str(tuned_path) if tuned_path else None,
            untuned=tuned_path is None,
            summary=summary,
        )
        with Tracer(out, meta) as tr:
            for r in rows:
                tr.write(r)
        if lock is not None:
            out.with_name(out.name + ".partial").unlink(missing_ok=True)
            lock.close()
        line = " ".join(f"C@{k}={summary[f'k={k}']['coverage']:.3f}" for k in cfg.eval.ks)
        typer.echo(f"{cfg.dataset}{suffix} {method:16s} {line}  -> {out.name}")


if __name__ == "__main__":
    typer.run(main)
