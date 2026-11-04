"""Check the ERP question set (docs/spec.md 4.4): every gold SQL runs and returns a
non-empty, non-NULL result; rule ids exist; the question mix matches the spec."""

from collections import Counter

import typer

from schemascout.catalog import ErpLoader, connect_ro
from schemascout.rules import RuleChunker
from schemascout.utils.config import Config


def main(config: str = typer.Option("configs/erp.yaml"), show: bool = False) -> None:
    cfg = Config.load(config)
    examples = ErpLoader(cfg.resolve(cfg.paths.erp_questions)).load()
    rule_ids = {
        c.rule_id for c in RuleChunker().chunk(cfg.resolve(cfg.paths.rules_dir).glob("*.md"))
    }
    conn = connect_ro(cfg.resolve(cfg.paths.erp_db))
    problems = []
    for e in examples:
        rows = conn.execute(e.gold_sql).fetchall()
        if not rows or all(v is None for v in rows[0]):
            problems.append(f"{e.qid}: empty or NULL result")
        problems += [f"{e.qid}: unknown rule id {r}" for r in e.gold_rule_ids if r not in rule_ids]
        if show:
            typer.echo(
                f"{e.qid} n_gold={e.n_gold} rows={len(rows)} first={rows[0] if rows else None}"
            )
    buckets = Counter("3+" if e.n_gold >= 3 else str(e.n_gold) for e in examples)
    n_rule = sum(bool(e.gold_rule_ids) for e in examples)
    n_join = sum(e.has_join_table for e in examples)
    typer.echo(
        f"{len(examples)} questions, tables {dict(buckets)}, "
        f"need rule: {n_rule}, join table: {n_join}"
    )
    if buckets != Counter({"1": 20, "2": 25, "3+": 15}):
        problems.append(f"bucket mix {dict(buckets)} != 20/25/15")
    if n_rule < 20 or n_join < 10:
        problems.append("need >= 20 rule questions and >= 10 join-table questions")
    for p in problems:
        typer.echo("PROBLEM " + p)
    raise typer.Exit(1 if problems else 0)


if __name__ == "__main__":
    typer.run(main)
