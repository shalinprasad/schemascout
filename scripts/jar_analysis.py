"""B6 JAR analysis from saved run files only (no model, no database rows).

For each k, prints JAR's full coverage, and:
- how many rows keep the plain dense order (the program had no answer, k >= the number
  of candidates, or it chose exactly dense's own top k: the files cannot tell these apart);
- coverage split by whether the question's database has fewer than k tables. JAR must
  choose exactly k connected tables, and tables only connect within one database, so it
  can never choose a database with fewer than k tables.

Database sizes come from a BIRD/Spider tables.json, or with "-" from every table id seen
in that dataset's run files (an undercount when some tables never appear).

Usage: python scripts/jar_analysis.py RUNS_DIR BIRD_TABLES_JSON SPIDER_TABLES_JSON_OR_-
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import typer


def load_rows(path: Path) -> dict[tuple[str, int], dict]:
    """Rows of one run file keyed by (question id, k)."""
    out = {}
    for line in path.open():
        r = json.loads(line)
        out[(r["qid"], r["k"])] = r
    return out


def db_sizes(runs: Path, dataset: str, tables_json: str) -> dict[str, int]:
    """Number of tables per database id (lowercase)."""
    if tables_json != "-":
        dbs = json.loads(Path(tables_json).read_text())
        return {d["db_id"].lower(): len(d["table_names_original"]) for d in dbs}
    seen: dict[str, set[str]] = collections.defaultdict(set)
    for f in runs.glob(f"retrieval__{dataset}__*.jsonl"):
        for r in load_rows(f).values():
            for t in r["ranking"] + r["gold"]:
                seen[t.split(".")[0]].add(t)
    return {d: len(v) for d, v in seen.items()}


def analyse(jar: dict, dense: dict, sizes: dict[str, int]) -> list[dict]:
    """Per k: coverage, rows equal to the dense order, and the small-database split."""

    def cov(rows: list[dict]) -> float:
        return 100 * sum(r["coverage"] for r in rows) / len(rows) if rows else float("nan")

    out = []
    for k in sorted({k for _, k in jar}):
        keys = [key for key in jar if key[1] == k]
        small = {key for key in keys if sizes[jar[key]["gold"][0].split(".")[0]] < k}
        out.append(
            {
                "k": k,
                "n": len(keys),
                "coverage": cov([jar[x] for x in keys]),
                "dense_order": sum(
                    jar[x]["ranking"][:20] == dense[x]["ranking"][:20] for x in keys
                ),
                "small_db": len(small),
                "small_db_jar": cov([jar[x] for x in small]),
                "small_db_dense": cov([dense[x] for x in small]),
                "other_jar": cov([jar[x] for x in keys if x not in small]),
            }
        )
    return out


def main(runs_dir: str, bird_tables: str, spider_tables: str = typer.Argument("-")) -> None:
    runs = Path(runs_dir)
    for dataset, tables in (("bird_dev_pooled", bird_tables), ("spider_union", spider_tables)):
        jar = load_rows(runs / f"retrieval__{dataset}__b6_jar.jsonl")
        dense = load_rows(runs / f"retrieval__{dataset}__dense.jsonl")
        typer.echo(f"== {dataset}: {len({q for q, _ in jar})} questions")
        for s in analyse(jar, dense, db_sizes(runs, dataset, tables)):
            typer.echo(
                f"k={s['k']:2d}: C={s['coverage']:5.1f}  rows in dense order: "
                f"{s['dense_order']:4d}/{s['n']}  gold DB has < k tables: {s['small_db']:4d} "
                f"(JAR C={s['small_db_jar']:5.1f}, dense C={s['small_db_dense']:5.1f}); "
                f"other questions JAR C={s['other_jar']:5.1f}"
            )


if __name__ == "__main__":
    typer.run(main)
