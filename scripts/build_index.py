"""Build the catalog cache and table vectors for a config (docs/spec.md section 3).

Prints and saves (indexes/<hash>/index_meta.json): tables, databases, FK edges,
cross-database FK edges, and how many documents exceed the encoder's token limit.
"""

import json
import time

import typer

from schemascout.catalog import TableDocBuilder
from schemascout.catalog.table_doc import doc_length_stats, token_counter
from schemascout.retrieval import DenseTableRetriever
from schemascout.utils.config import Config
from schemascout.utils.tracer import git_commit
from schemascout.workspace import build_catalog, index_dir, make_encoder


def main(
    config: str = typer.Option("configs/default.yaml", help="YAML config"),
    doc_layout: str = typer.Option("", help="Override table_doc.layout (budget or legacy)"),
    overwrite: bool = typer.Option(False, help="Rebuild even if this index is complete"),
) -> None:
    cfg = Config.load(config, **({"table_doc.layout": doc_layout} if doc_layout else {}))
    out = index_dir(cfg)
    done = out / "index_meta.json"
    if done.exists() and (out / "table_vectors.npy").exists() and not overwrite:
        m = json.loads(done.read_text())
        typer.echo(f"{m['dataset']} [{cfg.table_doc.layout} docs]: built already -> {out}")
        return
    t0 = time.time()
    catalog = build_catalog(cfg)
    catalog.save(out / "catalog.json")
    count = token_counter(cfg.embed_model)
    budget = cfg.table_doc.layout == "budget"
    builder = TableDocBuilder(catalog, count if budget else None)
    docs = builder.build_all(cfg.table_doc)
    DenseTableRetriever(docs, make_encoder(cfg), out).build()

    edges = catalog.fk_edges()
    cross = [(a, b) for a, b in edges if a.split(".")[0] != b.split(".")[0]]
    stats = doc_length_stats(docs, count, cfg.table_doc.max_tokens)
    meta = {
        "dataset": cfg.dataset,
        "index_hash": cfg.index_hash(),
        "encoder": cfg.embed_model,
        "table_doc": cfg.table_doc.model_dump(),
        "n_tables": len(catalog),
        "n_databases": len(catalog.db_paths),
        "n_fk_edges": len(edges),
        "n_cross_db_fk_edges": len(cross),
        **stats,
        # budget layout only: tables whose column names alone exceed the limit
        "names_over_limit": builder.names_over_limit,
        "git_commit": git_commit(),
    }
    (out / "index_meta.json").write_text(json.dumps(meta, indent=2))
    typer.echo(
        f"{cfg.dataset} [{cfg.table_doc.layout} docs]: {meta['n_tables']} tables, "
        f"{meta['n_databases']} databases, {meta['n_fk_edges']} FK edges "
        f"({meta['n_cross_db_fk_edges']} cross-database), "
        f"{stats['n_over_limit']} docs > {stats['limit']} tokens, "
        f"max {stats['max_tokens']} -> {out} ({time.time() - t0:.0f}s)"
    )
    for d in stats["over_limit"]:
        typer.echo(f"  over limit: {d['tokens']:5d}  {d['table']}")
    for tid, n in builder.names_over_limit.items():
        typer.echo(f"  column names alone over limit: {n:5d}  {tid}")


if __name__ == "__main__":
    typer.run(main)
