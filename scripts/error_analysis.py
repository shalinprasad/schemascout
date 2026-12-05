"""Error analysis of the end-to-end runs (proposal E5 analysis + grader feedback).

For each e2e run file:
- every wrong final answer gets an automatic first label:
  missed_table (a gold table was not among the tables sent), wrong_column
  (no such column with all gold tables sent), model_error (syntax / timeout / other),
  or wrong_logic_or_join (ran, but the rows differ; needs a human look);
- "missing tables as a cause": share of failures, and of first attempts that failed,
  where a gold table was missing from the prompt;
- a seeded sample of 30 failures goes to results/error_analysis/<run>__sample30.csv
  with an empty `manual_label` column for hand labelling.
Writes results/error_analysis/summary.json.
"""

import csv
import json
import random
from pathlib import Path

import typer

from schemascout.utils.config import Config
from schemascout.utils.tracer import read_jsonl


def auto_label(t: dict) -> str:
    last = t["attempts"][-1]
    if set(t["gold_tables"]) - set(last["tables_sent"]):
        return "missed_table"
    etype = last["result"]["error_type"]
    if etype in ("no_such_column", "no_such_table"):
        return "wrong_column"
    if etype in ("syntax", "timeout", "other"):
        return "model_error"
    return "wrong_logic_or_join"


def main(
    pattern: str = typer.Option("e2e__*.jsonl"),
    n_sample: int = 30,
    results_dir: str = typer.Option("", help="Default: the config's results folder"),
) -> None:
    cfg = Config.load()
    results = Path(results_dir) if results_dir else cfg.resolve(cfg.paths.results_dir)
    runs_dir = results / "runs"
    out_dir = results / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in sorted(runs_dir.glob(pattern)):
        if path.name.endswith(".meta.json"):
            continue
        trajs = read_jsonl(path)
        fails = [t for t in trajs if not t.get("ex")]
        labels = {t["qid"]: auto_label(t) for t in fails}
        first_err = [t for t in trajs if t["attempts"][0]["result"]["error_type"] != "ok"]
        first_missing = [
            t for t in first_err if set(t["gold_tables"]) - set(t["attempts"][0]["tables_sent"])
        ]
        counts = {lab: list(labels.values()).count(lab) for lab in sorted(set(labels.values()))}
        summary[path.stem] = {
            "n": len(trajs),
            "failures": len(fails),
            "auto_labels": counts,
            "failures_with_missing_gold_table": counts.get("missed_table", 0),
            "missing_table_share_of_failures": counts.get("missed_table", 0) / len(fails)
            if fails
            else 0.0,
            "first_attempt_errors": len(first_err),
            "first_attempt_errors_with_missing_gold_table": len(first_missing),
        }
        sample = random.Random(cfg.seed).sample(fails, min(n_sample, len(fails)))
        with (out_dir / f"{path.stem}__sample30.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "qid",
                    "auto_label",
                    "manual_label",
                    "gold_tables",
                    "tables_sent",
                    "error_type",
                    "final_sql",
                ]
            )
            for t in sorted(sample, key=lambda t: t["qid"]):
                last = t["attempts"][-1]
                w.writerow(
                    [
                        t["qid"],
                        labels[t["qid"]],
                        "",
                        " ".join(t["gold_tables"]),
                        " ".join(last["tables_sent"]),
                        last["result"]["error_type"],
                        t["final_sql"],
                    ]
                )
        typer.echo(f"{path.stem}: {json.dumps(summary[path.stem])}")
    Path(out_dir / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    typer.run(main)
