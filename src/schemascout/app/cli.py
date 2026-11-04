"""Command line: `schemascout ask "..." --db erp --method state_aware`."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table as RichTable

from schemascout.models import Example, Trajectory
from schemascout.utils.config import Config

app = typer.Typer(add_completion=False, help="SchemaScout: state-aware text-to-SQL.")
console = Console()

# Method names shown to users -> ablation config files.
METHODS = {
    "bm25": "bm25",
    "dense": "dense",
    "state_aware": "full",
    "schemascout": "full",
}


def method_config(db: str, method: str, root: Path | None = None, **overrides: object) -> Config:
    """Dataset config -> tuned.yaml (if present) -> method ablation."""
    if method not in METHODS:
        raise typer.BadParameter(f"method must be one of {sorted(METHODS)}")
    base = Config.load()
    dataset = base.resolve("configs/erp.yaml" if db == "erp" else "configs/bird.yaml")
    tuned = base.resolve("configs/tuned.yaml")
    ablation = base.resolve(f"configs/ablations/{METHODS[method]}.yaml")
    return Config.load(dataset, tuned if tuned.exists() else None, ablation, **overrides)


def print_trajectory(t: Trajectory, catalog_gold: list[str] | None = None) -> None:
    """Readable trace: tables per attempt, SQL, errors and the final rows."""
    gold = set(catalog_gold or [])
    for a in t.attempts:
        console.rule(f"Attempt {a.step + 1}")
        if a.state.error_query:
            console.print(f"[yellow]error query ê:[/] {a.state.error_query}")
        tbl = RichTable("rank", "table", "score", "q", "P", "ê", "FK bonus")
        sent = set(a.tables_sent)
        for s in a.ranking[: max(len(a.tables_sent), 5)]:
            name = s.table_id + (" ★" if s.table_id in gold else "")
            style = "bold green" if s.table_id in sent else "dim"
            tbl.add_row(
                str(s.rank),
                name,
                f"{s.score:.3f}",
                f"{s.parts.q:.3f}",
                f"{s.parts.p:.3f}",
                f"{s.parts.e:.3f}",
                f"{s.fk_bonus:.3f}",
                style=style,
            )
        console.print(tbl)
        extra = [x for x in a.tables_sent if x not in {s.table_id for s in a.ranking[: len(sent)]}]
        if extra:
            console.print(f"[cyan]added by join path:[/] {', '.join(extra)}")
        console.print(f"[bold]SQL:[/]\n{a.sql}")
        r = a.result
        if r.error_type == "ok":
            console.print(f"[green]ok[/] {len(r.rows)} rows, columns {r.columns}")
            for row in r.rows[:10]:
                console.print(f"  {row}")
        else:
            console.print(f"[red]{r.error_type}[/] {r.error_msg}")
    console.print(f"\n{t.n_calls} generator call(s), {t.total_ms / 1000:.1f}s")


@app.command()
def ask(
    question: str,
    db: str = typer.Option("erp", help="erp or bird"),
    db_id: str = typer.Option("", help="BIRD database to run SQL on (e.g. california_schools)"),
    method: str = typer.Option("state_aware", help="bm25 | dense | state_aware"),
    mode: str = typer.Option("re_retrieve", help="re_retrieve | frozen"),
    k: int = typer.Option(0, help="Tables to send (default from config)"),
    evidence: str = typer.Option("", help="BIRD only: evidence text"),
) -> None:
    """Answer one question and print the agent's trace."""
    from schemascout.workspace import make_agent

    overrides = {"k": k} if k else {}
    cfg = method_config(db, method, **overrides)
    if db != "erp" and not db_id:
        raise typer.BadParameter("--db-id is required for BIRD")
    agent = make_agent(cfg, method)
    ex = Example(
        qid="cli",
        source="erp" if db == "erp" else "bird",
        db_id="erp" if db == "erp" else db_id.lower(),
        question=question,
        evidence=evidence,
        gold_sql="",
    )
    ids = agent.evidence_ids(ex)
    if ids:
        console.print(f"[magenta]evidence:[/] {', '.join(ids)}")
    print_trajectory(agent.run(ex, mode))


@app.command()
def methods() -> None:
    """List method names."""
    for name, cfg in METHODS.items():
        console.print(f"{name:12s} -> configs/ablations/{cfg}.yaml")


if __name__ == "__main__":
    app()
