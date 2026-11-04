"""Save the seeded BIRD splits: 150-question e2e sample, then tune 30% / test 70%."""

import json

import typer

from schemascout.eval.splits import gold_bucket, make_splits, save_ids
from schemascout.utils.config import Config
from schemascout.workspace import load_examples, split_path


def main(config: str = typer.Option("configs/bird.yaml")) -> None:
    cfg = Config.load(config)
    examples = load_examples(cfg)
    splits = make_splits(examples, cfg.seed, cfg.eval.e2e_sample, cfg.eval.tune_frac)
    by_id = {e.qid: e for e in examples}
    for name, ids in splits.items():
        path = split_path(cfg, name)
        if path.exists() and path.read_text().split() != ids:
            raise typer.BadParameter(
                f"{path} exists with different ids; delete it on purpose first"
            )
        save_ids(path, ids)
        mix = {b: sum(gold_bucket(by_id[i].n_gold) == b for i in ids) for b in ("1", "2", "3+")}
        typer.echo(f"{name}: {len(ids)} questions {json.dumps(mix)} -> {path}")


if __name__ == "__main__":
    typer.run(main)
