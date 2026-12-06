"""How often foreign keys are missing (course proposal, anticipated challenges).

For each dataset config: databases and tables without any declared FK, and the share
of multi-table questions whose gold tables are not connected by declared FKs (where
the FK score and join-path expansion cannot help). Writes results/fk_stats.json.
"""

import json

import networkx as nx
import typer

from schemascout.retrieval import FKGraph
from schemascout.utils.config import Config
from schemascout.workspace import load_catalog, load_examples


def main(configs: str = typer.Option("configs/bird.yaml,configs/spider_union.yaml")) -> None:
    out = {}
    for path in configs.split(","):
        cfg = Config.load(path)
        catalog = load_catalog(cfg)
        graph = FKGraph(catalog).graph
        dbs = sorted({t.db_id for t in catalog.tables()})
        no_fk_dbs = [d for d in dbs if not graph.subgraph(t.id for t in catalog.tables(d)).edges]
        isolated = [t for t in catalog.ids() if graph.degree(t) == 0]
        multi = [e for e in load_examples(cfg, "all") if e.n_gold >= 2]
        unconnected = [
            e.qid
            for e in multi
            if not nx.is_connected(graph.subgraph(e.gold_tables))
            or len(set(e.gold_tables) & set(graph.nodes)) < len(e.gold_tables)
        ]
        out[cfg.dataset] = {
            "databases": len(dbs),
            "databases_without_fk": len(no_fk_dbs),
            "tables": len(catalog),
            "tables_without_fk": len(isolated),
            "fk_edges": len(catalog.fk_edges()),
            "multi_table_questions": len(multi),
            "gold_not_fk_connected": len(unconnected),
            "gold_not_fk_connected_share": len(unconnected) / len(multi) if multi else 0.0,
            "examples": unconnected[:20],
        }
        shown = {k: v for k, v in out[cfg.dataset].items() if k != "examples"}
        typer.echo(f"{cfg.dataset}: {json.dumps(shown)}")
    path = Config.load().resolve("results") / "fk_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    typer.echo(f"-> {path}")


if __name__ == "__main__":
    typer.run(main)
