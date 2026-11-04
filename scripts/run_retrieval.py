"""Retrieval evaluation (experiments X1-X3, X6) for one dataset config.

For each method in configs/ablations/, merges: dataset config -> tuned.yaml (if
present) -> ablation config, then writes per-question rows to
results/runs/retrieval__<dataset>__<method>.jsonl with a .meta.json next to it.
BIRD is evaluated on the test split (never the tune split); ERP on all 60 questions.
"""

from pathlib import Path

import typer

from schemascout.eval.runner import evaluate_retrieval, summarize
from schemascout.retrieval import Encoder, RetrievalPipeline
from schemascout.utils.config import Config
from schemascout.utils.tracer import Tracer, run_metadata
from schemascout.workspace import load_catalog, load_examples, make_evidence

DEFAULT_METHODS = (
    "bm25,bm25_nodesc,dense,dense_nodesc,concat_evidence,state_aware,state_aware_fk,full"
)


def main(
    config: str = typer.Option("configs/bird.yaml"),
    tuned: str = typer.Option("configs/tuned.yaml", help="Merged if the file exists"),
    methods: str = typer.Option(DEFAULT_METHODS, help="Comma list of configs/ablations names"),
    split: str = typer.Option("", help="Default: test for BIRD, all for ERP"),
    rerank_device: str = typer.Option("", help="cuda to run the cross-encoder on a GPU"),
) -> None:
    base = Config.load(config)
    split = split or ("all" if base.dataset == "erp" else "test")
    if split == "tune":
        raise typer.BadParameter("report results on test, not on the tune split")
    tuned_path = base.resolve(tuned) if Path(base.resolve(tuned)).exists() else None
    encoder = Encoder(base.embed_model)
    evidence = make_evidence(base, encoder)
    examples = load_examples(base, split)
    ev_cache = {e.qid: evidence.get(e) for e in examples}  # same P for every method

    for method in methods.split(","):
        extra = {"rerank.device": rerank_device} if rerank_device else {}
        cfg = Config.load(config, tuned_path, f"configs/ablations/{method}.yaml", **extra)
        catalog = load_catalog(cfg)
        pipe = RetrievalPipeline(cfg, catalog, encoder)
        rows = evaluate_retrieval(pipe, examples, lambda e: ev_cache[e.qid], cfg.eval.ks)
        summary = summarize(rows)
        out = (
            cfg.resolve(cfg.paths.results_dir)
            / "runs"
            / f"retrieval__{cfg.dataset}__{method}.jsonl"
        )
        meta = run_metadata(
            cfg,
            kind="retrieval",
            method=method,
            split=split,
            n=len(examples),
            tuned_file=str(tuned_path) if tuned_path else None,
            summary=summary,
        )
        with Tracer(out, meta) as tr:
            for r in rows:
                tr.write(r)
        line = " ".join(f"C@{k}={summary[f'k={k}']['coverage']:.3f}" for k in cfg.eval.ks)
        typer.echo(f"{cfg.dataset} {method:16s} {line}  -> {out.name}")


if __name__ == "__main__":
    typer.run(main)
