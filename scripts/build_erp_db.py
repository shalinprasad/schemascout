"""Build the synthetic ERP SQLite database and data dictionary (docs/spec.md 4.2)."""

import typer

from schemascout.catalog.erp_generator import ERPGenerator
from schemascout.utils.config import Config


def main(config: str = typer.Option("configs/erp.yaml", help="YAML config")) -> None:
    cfg = Config.load(config)
    db = cfg.resolve(cfg.paths.erp_db)
    info = ERPGenerator().build(db, cfg.seed, cfg.resolve(cfg.paths.erp_dictionary))
    typer.echo(f"Built {info['tables']} tables at {db}")


if __name__ == "__main__":
    typer.run(main)
