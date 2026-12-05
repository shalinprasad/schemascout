"""Tune gamma (error weight) and the agent's k on BIRD train (course proposal), GPU.

gamma only matters after a failed SQL attempt, so it needs agent runs: full
SchemaScout in re_retrieve mode on the BIRD train `tune_e2e` sample, for every
(gamma, k) in configs/tuning_grid.yaml. Best EX wins (ties: recovery rate, then the
smaller values). Run scripts/tune.py first; this adds fusion.gamma and k to tuned.yaml.
"""

import itertools
import json

import typer
import yaml

from schemascout.eval.e2e import gold_results, run_agent
from schemascout.utils.config import Config
from schemascout.utils.tracer import run_metadata
from schemascout.workspace import load_catalog, load_examples, make_agent, make_encoder


def main(
    config: str = typer.Option("configs/bird_train.yaml"),
    tuned: str = typer.Option("configs/tuned.yaml"),
) -> None:
    base = Config.load(config)
    if base.dataset != "bird_train_pooled":
        raise typer.BadParameter("gamma/k are tuned on BIRD train only")
    tuned_path = base.resolve(tuned)
    if not tuned_path.exists():
        raise typer.BadParameter("run scripts/tune.py first")
    grid = yaml.safe_load(base.resolve("configs/tuning_grid.yaml").read_text())
    examples = load_examples(base, "tune_e2e")
    catalog = load_catalog(base)
    gold = gold_results(examples, catalog)
    encoder = make_encoder(base)
    full_method = Config.load(config, tuned_path).full_method

    trials = []
    for gamma, k in itertools.product(grid["gamma"], grid["k"]):
        cfg = Config.load(
            config,
            tuned_path,
            f"configs/ablations/{full_method}.yaml",
            **{"fusion.gamma": gamma, "k": k, "agent.mode": "re_retrieve"},
        )
        agent = make_agent(cfg, full_method, encoder)
        _, summary = run_agent(agent, examples, gold, "re_retrieve", lambda s: None)
        trials.append({"gamma": gamma, "k": k, **summary})
        typer.echo(
            f"gamma={gamma} k={k}: EX={summary['ex']:.3f} recovery={summary['recovery_rate']:.3f}"
        )
    best = max(trials, key=lambda t: (t["ex"], t["recovery_rate"], -t["gamma"], -t["k"]))

    out = base.resolve(base.paths.results_dir) / "tuning" / "bird_train_tune_e2e.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "meta": run_metadata(
                    base,
                    split="tune_e2e",
                    n=len(examples),
                    metric="EX",
                    grid=grid,
                    full_method=full_method,
                ),
                "trials": trials,
                "chosen": {"gamma": best["gamma"], "k": best["k"]},
            },
            indent=1,
        )
    )
    data = yaml.safe_load(tuned_path.read_text()) or {}
    data.setdefault("fusion", {})["gamma"] = best["gamma"]
    data["k"] = best["k"]
    header = "".join(
        line + "\n" for line in tuned_path.read_text().splitlines() if line.startswith("#")
    )
    tuned_path.write_text(header + yaml.safe_dump(data, sort_keys=True))
    typer.echo(f"chosen gamma={best['gamma']} k={best['k']} -> {tuned}")


if __name__ == "__main__":
    typer.run(main)
