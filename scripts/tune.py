"""Tune on the BIRD train tune split only (course proposal: never on dev).

Step 1: beta (state-aware fusion, no structure).
Step 2: lambda and the join-path depth (max_path_hops), full structure, chosen beta.
Step 3: keep the cross-encoder reranker in full SchemaScout only if it raises
        coverage (full vs full_rerank with the chosen values).
gamma and the agent's k need SQL errors, so they are tuned by scripts/tune_e2e.py
(agent runs on a GPU). Writes results/tuning/bird_train_tune.json and configs/tuned.yaml
(keeping any gamma/k already written by tune_e2e.py).
"""

import json

import typer
import yaml

from schemascout.eval import Tuner
from schemascout.eval.runner import evaluate_retrieval, summarize
from schemascout.utils.config import Config, deep_merge
from schemascout.utils.tracer import run_metadata
from schemascout.workspace import load_catalog, load_examples, make_encoder, make_pipeline

GRID_FILE = "configs/tuning_grid.yaml"


def main(
    config: str = typer.Option("configs/bird_train.yaml"),
    out_config: str = typer.Option("configs/tuned.yaml"),
) -> None:
    base = Config.load(config)
    if base.dataset != "bird_train_pooled":
        raise typer.BadParameter("tuning runs on the BIRD train tune split only")
    grid = yaml.safe_load(base.resolve(GRID_FILE).read_text())
    examples = load_examples(base, "tune")
    catalog = load_catalog(base)
    encoder = make_encoder(base)
    k = base.k

    def ablation(name: str, **over: object) -> Config:
        return Config.load(config, f"configs/ablations/{name}.yaml", **over)

    s1 = Tuner(ablation("state_aware"), catalog, encoder, lambda e: e.evidence).search(
        examples, {"fusion.beta": grid["beta"]}, k
    )
    beta = s1["best"]["params"]["fusion.beta"]
    typer.echo(f"beta: {[(t['params'], round(t['coverage'], 4)) for t in s1['trials']]}")

    s2 = Tuner(ablation("full", **{"fusion.beta": beta}), catalog, encoder, lambda e: e.evidence)
    s2 = s2.search(
        examples,
        {
            "structure.fk_lambda": grid["fk_lambda"],
            "structure.max_path_hops": grid["max_path_hops"],
        },
        k,
    )
    lam = s2["best"]["params"]["structure.fk_lambda"]
    hops = s2["best"]["params"]["structure.max_path_hops"]
    typer.echo(f"lambda/hops: {[(t['params'], round(t['coverage'], 4)) for t in s2['trials']]}")

    chosen = {"fusion.beta": beta, "structure.fk_lambda": lam, "structure.max_path_hops": hops}
    s3 = {}
    for name in ("full", "full_rerank"):
        cfg = ablation(name, **chosen)
        rows = evaluate_retrieval(
            make_pipeline(cfg, catalog, encoder), examples, lambda e: e.evidence, [k]
        )
        s3[name] = summarize(rows)[f"k={k}"]
    better = s3["full_rerank"]["coverage"] > s3["full"]["coverage"]
    full_method = "full_rerank" if better else "full"
    typer.echo(
        f"rerank: full={s3['full']['coverage']:.4f} "
        f"full_rerank={s3['full_rerank']['coverage']:.4f} -> {full_method}"
    )

    out = base.resolve(base.paths.results_dir) / "tuning" / "bird_train_tune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "meta": run_metadata(
                    base, split="tune", n=len(examples), metric=f"coverage@{k}", grid=grid
                ),
                "beta_search": s1,
                "structure_search": s2,
                "rerank_check": s3,
                "chosen": {
                    "beta": beta,
                    "fk_lambda": lam,
                    "max_path_hops": hops,
                    "full_method": full_method,
                },
            },
            indent=1,
        )
    )

    path = base.resolve(out_config)
    old = yaml.safe_load(path.read_text()) if path.exists() else {}
    keep = {"fusion": {"gamma": old["fusion"]["gamma"]}} if "gamma" in old.get("fusion", {}) else {}
    if "k" in old:
        keep["k"] = old["k"]
    new = deep_merge(
        keep,
        {
            "fusion": {"beta": beta},
            "structure": {"fk_lambda": lam, "max_path_hops": hops},
            "full_method": full_method,
        },
    )
    path.write_text(
        "# Written by scripts/tune.py (beta, lambda, hops, reranker) and scripts/tune_e2e.py\n"
        "# (gamma, k) from the BIRD train tune split. Trials: results/tuning/.\n"
        + yaml.safe_dump(new, sort_keys=True)
    )
    typer.echo(f"chosen {new} -> {out_config}")


if __name__ == "__main__":
    typer.run(main)
