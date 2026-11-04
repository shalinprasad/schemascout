"""Build the catalog cache and table vectors for a config (docs/spec.md section 3)."""

import time

import typer

from schemascout.catalog import TableDocBuilder
from schemascout.retrieval import DenseTableRetriever, Encoder
from schemascout.utils.config import Config
from schemascout.workspace import build_catalog, index_dir


def main(config: str = typer.Option("configs/default.yaml", help="YAML config")) -> None:
    cfg = Config.load(config)
    out = index_dir(cfg)
    t0 = time.time()
    catalog = build_catalog(cfg)
    catalog.save(out / "catalog.json")
    docs = TableDocBuilder(catalog).build_all(cfg.table_doc)
    DenseTableRetriever(docs, Encoder(cfg.embed_model), out).build()
    typer.echo(
        f"{cfg.dataset}: {len(catalog)} tables, {len(catalog.fk_edges())} FK edges "
        f"-> {out} ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    typer.run(main)
