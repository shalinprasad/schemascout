"""Tune β then λ on the BIRD tune split only (docs/spec.md Phase 2).

Writes results/tuning/<name>.json (all trials + run metadata) and configs/tuned.yaml.
γ (error weight) cannot be tuned here: retrieval-only runs have no SQL error ê, so
γ keeps its configured value. Grid values come from the config file.
"""

import json

import typer
import yaml

from schemascout.eval import Tuner
from schemascout.retrieval import Encoder
from schemascout.utils.config import Config
from schemascout.utils.tracer import run_metadata
from schemascout.workspace import load_catalog, load_examples

GRID_FILE = "configs/tuning_grid.yaml"


def main(
    config: str = typer.Option("configs/bird.yaml"),
    out_config: str = typer.Option("configs/tuned.yaml"),
) -> None:
    base = Config.load(config)
    if base.dataset != "bird_dev_pooled":
        raise typer.BadParameter("tuning runs on the BIRD tune split only")
    grid = yaml.safe_load(base.resolve(GRID_FILE).read_text())
    examples = load_examples(base, "tune")
    catalog = load_catalog(base)
    encoder = Encoder(base.embed_model)
    k = base.k

    # Step 1: β for state-aware fusion, without FK structure.
    step1_cfg = Config.load(config, "configs/ablations/state_aware.yaml")
    tuner = Tuner(step1_cfg, catalog, encoder, lambda e: e.evidence)
    s1 = tuner.search(examples, {"fusion.beta": grid["beta"]}, k)
    beta = s1["best"]["params"]["fusion.beta"]
    typer.echo(f"beta grid: {[(t['params'], round(t['coverage'], 4)) for t in s1['trials']]}")

    # Step 2: λ with the chosen β, full structure (FK bonus + join path).
    step2_cfg = Config.load(config, "configs/ablations/full.yaml", **{"fusion.beta": beta})
    tuner = Tuner(step2_cfg, catalog, encoder, lambda e: e.evidence)
    s2 = tuner.search(examples, {"structure.fk_lambda": grid["fk_lambda"]}, k)
    lam = s2["best"]["params"]["structure.fk_lambda"]
    typer.echo(f"lambda grid: {[(t['params'], round(t['coverage'], 4)) for t in s2['trials']]}")

    out = base.resolve(base.paths.results_dir) / "tuning" / "bird_tune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "meta": run_metadata(
                    base, split="tune", n=len(examples), metric=f"coverage@{k}", grid=grid
                ),
                "beta_search": s1,
                "lambda_search": s2,
                "chosen": {"beta": beta, "fk_lambda": lam},
            },
            indent=1,
        )
    )
    base.resolve(out_config).write_text(
        "# Written by scripts/tune.py from the BIRD tune split.\n"
        "# All trials: results/tuning/bird_tune.json.\n"
        "# gamma is not tuned (no SQL errors in retrieval-only runs).\n"
        + yaml.safe_dump({"fusion": {"beta": beta}, "structure": {"fk_lambda": lam}})
    )
    typer.echo(f"chosen beta={beta}, fk_lambda={lam} -> {out_config}")


if __name__ == "__main__":
    typer.run(main)
