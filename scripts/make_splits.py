"""Save the seeded samples the course proposal needs (stratified by 1/2/3+ gold tables).

- BIRD train `tune`: eval.train_tune_n questions for tuning (never dev).
- BIRD train `tune_e2e`: eval.train_e2e_n of those, for agent-based tuning (gamma, k).
- BIRD dev `e2e_sample`: eval.e2e_sample questions for the agent runs, one file per
  seed in --seeds (the proposal reports mean and std over 3 seeds).
Existing files are never overwritten with different ids.
"""

import json

import typer

from schemascout.eval.splits import gold_bucket, save_ids, stratified_sample
from schemascout.utils.config import Config
from schemascout.workspace import all_examples, split_path


def _save(cfg: Config, name: str, ids: list[str], by_id: dict) -> None:
    path = split_path(cfg, name)
    if path.exists() and path.read_text().split() != ids:
        raise typer.BadParameter(f"{path} exists with different ids; delete it on purpose first")
    save_ids(path, ids)
    mix = {b: sum(gold_bucket(by_id[i].n_gold) == b for i in ids) for b in ("1", "2", "3+")}
    typer.echo(f"{cfg.dataset} {name}: {len(ids)} questions {json.dumps(mix)} -> {path}")


def main(
    dev_config: str = typer.Option("configs/bird.yaml"),
    train_config: str = typer.Option("configs/bird_train.yaml"),
    seeds: str = typer.Option("42,43,44", help="Seeds for the dev e2e samples"),
) -> None:
    train = Config.load(train_config)
    examples = all_examples(train)
    by_id = {e.qid: e for e in examples}
    tune = stratified_sample(examples, train.eval.train_tune_n, train.seed)
    _save(train, "tune", tune, by_id)
    tune_ex = [by_id[i] for i in tune]
    _save(train, "tune_e2e", stratified_sample(tune_ex, train.eval.train_e2e_n, train.seed), by_id)

    for seed in (int(s) for s in seeds.split(",")):
        dev = Config.load(dev_config, seed=seed)
        dev_ex = all_examples(dev)
        dev_by_id = {e.qid: e for e in dev_ex}
        _save(dev, "e2e_sample", stratified_sample(dev_ex, dev.eval.e2e_sample, seed), dev_by_id)


if __name__ == "__main__":
    typer.run(main)
