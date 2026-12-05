"""Checks and printouts between the steps of scripts/course_run.sh.

Every number is read from files the pipeline wrote (index_meta.json, run .meta.json,
configs/tuned.yaml); nothing is computed from scratch here. A failed check exits with
an error, which stops course_run.sh (and the Colab cell running it).

    python scripts/course_checks.py indexes       # step 1: counts + bird_pooled asserts
    python scripts/course_checks.py tuned         # step 2: tuned.yaml complete?
    python scripts/course_checks.py breakdown     # step 3: R/C at every k, 1/2/3+ gold
    python scripts/course_checks.py miss10        # step 4: 1 - coverage@10
    python scripts/course_checks.py legacy-delta  # budget vs legacy documents
"""

import json
from pathlib import Path

import typer
import yaml

from schemascout.utils.config import Config
from schemascout.workspace import index_dir

app = typer.Typer(add_completion=False)

INDEXES = [  # (config, document layout)
    ("configs/bird.yaml", "budget"),
    ("configs/bird.yaml", "legacy"),
    ("configs/bird_train.yaml", "budget"),
    ("configs/spider_union.yaml", "budget"),
    ("configs/bird_pooled.yaml", "budget"),
    ("configs/bird_pooled.yaml", "legacy"),
]
STEP3 = {
    "bird_dev_pooled": [
        "bm25",
        "dense",
        "b3",
        "concat_evidence",
        "b3_evidence",
        "b4",
        "state_aware",
    ],
    "bird_pooled": ["bm25", "dense", "b3", "concat_evidence", "b3_evidence", "b4", "state_aware"],
    "spider_union": ["bm25", "dense", "b3", "b4", "state_aware"],
}
BUCKETS = ["1", "2", "3+"]


def _runs() -> Path:
    cfg = Config.load()
    return cfg.resolve(cfg.paths.results_dir) / "runs"


def _summary(dataset: str, method: str, suffix: str = "") -> dict | None:
    path = _runs() / f"retrieval__{dataset}{suffix}__{method}.meta.json"
    return json.loads(path.read_text())["summary"] if path.exists() else None


@app.command()
def indexes() -> None:
    """Print each index's counts; assert bird_pooled = 80 DBs, no cross-DB FK edges."""
    for config, layout in INDEXES:
        cfg = Config.load(config, **{"table_doc.layout": layout})
        m = json.loads((index_dir(cfg) / "index_meta.json").read_text())
        typer.echo(
            f"{m['dataset']:18s} {layout:6s} tables {m['n_tables']:4d}  databases "
            f"{m['n_databases']:3d}  FK edges {m['n_fk_edges']:4d}  cross-DB "
            f"{m['n_cross_db_fk_edges']}  docs > {m['limit']} tokens {m['n_over_limit']:3d}  "
            f"max {m['max_tokens']}  names alone > limit {len(m.get('names_over_limit', {}))}"
        )
        if m["dataset"] == "bird_pooled":
            if m["n_databases"] != 80 or m["n_cross_db_fk_edges"] != 0:
                raise SystemExit(
                    f"bird_pooled check failed: {m['n_databases']} databases, "
                    f"{m['n_cross_db_fk_edges']} cross-database FK edges (want 80 and 0)"
                )
    typer.echo("bird_pooled: 80 databases, 0 cross-database FK edges (checked)")


@app.command()
def tuned() -> None:
    """Fail unless configs/tuned.yaml holds every tuned value."""
    cfg = Config.load()
    path = cfg.resolve("configs/tuned.yaml")
    if not path.exists():
        raise SystemExit("TUNING FAILED: configs/tuned.yaml was not written")
    t = yaml.safe_load(path.read_text()) or {}
    need = {
        "fusion.beta": t.get("fusion", {}).get("beta"),
        "fusion.gamma": t.get("fusion", {}).get("gamma"),
        "structure.fk_lambda": t.get("structure", {}).get("fk_lambda"),
        "structure.max_path_hops": t.get("structure", {}).get("max_path_hops"),
        "full_method (rerank on/off)": t.get("full_method"),
        "k": t.get("k"),
    }
    missing = [key for key, v in need.items() if v is None]
    if missing:
        raise SystemExit(f"TUNING FAILED: tuned.yaml lacks {missing}")
    for key, v in need.items():
        typer.echo(f"{key:28s} {v}")


@app.command()
def breakdown() -> None:
    """Recall and coverage at every k, overall and by 1 / 2 / 3+ gold tables."""
    for ds, methods in STEP3.items():
        for m in methods:
            s = _summary(ds, m)
            if s is None:
                typer.echo(f"{ds} {m}: no run")
                continue
            ks = sorted(int(key[2:]) for key in s if "|" not in key)
            for group in ["all", *BUCKETS]:
                cells = []
                for k in ks:
                    key = f"k={k}" if group == "all" else f"k={k}|bucket={group}"
                    if key in s:
                        cells.append(f"R@{k} {s[key]['recall']:.3f} C@{k} {s[key]['coverage']:.3f}")
                typer.echo(f"{ds:16s} {m:16s} gold {group:3s}  " + "  ".join(cells))


@app.command()
def miss10() -> None:
    """1 - coverage@10 for every step-3 method on each dataset."""
    for ds, methods in STEP3.items():
        cells = []
        for m in methods:
            s = _summary(ds, m)
            cells.append(f"{m} {1 - s['k=10']['coverage']:.3f}" if s else f"{m} no run")
        typer.echo(f"{ds:16s} " + "  ".join(cells))


@app.command(name="legacy-delta")
def legacy_delta() -> None:
    """Coverage@k with budget vs legacy documents, same methods (bird, bird_pooled)."""
    for ds in ["bird_dev_pooled", "bird_pooled"]:
        for m in STEP3[ds]:
            new, old = _summary(ds, m), _summary(ds, m, "__legacy_docs")
            if new is None or old is None:
                typer.echo(f"{ds} {m}: missing run")
                continue
            ks = sorted(int(key[2:]) for key in new if "|" not in key)
            cells = [
                f"C@{k} {old[f'k={k}']['coverage']:.3f}->{new[f'k={k}']['coverage']:.3f}"
                for k in ks
            ]
            typer.echo(f"{ds:16s} {m:16s} legacy->budget  " + "  ".join(cells))


if __name__ == "__main__":
    app()
