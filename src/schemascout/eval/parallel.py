"""Parallel, resumable retrieval evaluation for slow methods (B6 JAR).

JAR solves a mixed-integer program per question and k on one CPU core, so pooled BIRD
takes many hours, and a crash used to lose all of it. This module runs the same
per-question evaluation (`evaluate_retrieval` on one question at a time) in several
worker processes and appends each finished question's rows to a checkpoint file, so a
restart skips the questions already done. The rows are the same as a single-process
run: every question is evaluated independently by the same code.

- Workers use the "spawn" start method (the encoder may be on CUDA, which cannot fork).
- Each worker is replaced after `max_tasks` questions, which frees JAR's column-value
  caches and keeps memory bounded (only speed, not results, depends on the caches).
- Questions are sent grouped by database, so a worker's caches are reused more.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from collections.abc import Sequence
from pathlib import Path

from schemascout.eval.runner import evaluate_retrieval
from schemascout.models import Example
from schemascout.utils.config import Config

_PIPE = None  # the worker's own pipeline, built once per worker process


def _init_worker(cfg: Config) -> None:
    """Build the retrieval pipeline once in each worker (encoder, catalog, JAR data)."""
    global _PIPE
    from schemascout.workspace import load_catalog, make_encoder, make_pipeline

    _PIPE = make_pipeline(cfg, load_catalog(cfg), make_encoder(cfg))


def set_pipeline(pipe) -> None:  # noqa: ANN001
    """Set the worker's pipeline directly (used by test worker initialisers)."""
    global _PIPE
    _PIPE = pipe


def _one(task: tuple[Example, str, list[int]]) -> tuple[str, list[dict]]:
    ex, evidence, ks = task
    return ex.qid, evaluate_retrieval(_PIPE, [ex], lambda e: evidence, ks)


def read_checkpoint(path: Path, n_ks: int) -> dict[str, list[dict]]:
    """Rows per question id from a checkpoint; only questions with all k rows count."""
    done: dict[str, list[dict]] = {}
    if not path.exists():
        return done
    with path.open() as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a half-written last line after a crash
                continue
            done.setdefault(row["qid"], []).append(row)
    return {q: rows for q, rows in done.items() if len(rows) == n_ks}


def evaluate_retrieval_parallel(
    cfg: Config,
    examples: Sequence[Example],
    evidence_of: dict[str, str],
    ks: Sequence[int],
    checkpoint: Path,
    workers: int,
    max_tasks: int = 50,
    init=None,  # noqa: ANN001 - (function, args) building the worker pipeline; tests only
) -> list[dict]:
    """Rows in `examples` order, as `evaluate_retrieval` would give; resumes from and
    appends to `checkpoint` (one JSON row per line)."""
    init_fn, init_args = init or (_init_worker, (cfg,))
    ks = list(ks)
    done = read_checkpoint(checkpoint, len(ks))
    todo = [e for e in examples if e.qid not in done]
    todo.sort(key=lambda e: e.db_id)  # cache locality only; output order is restored
    print(
        f"[parallel] {len(done)} questions from the checkpoint, {len(todo)} to run, "
        f"{workers} workers",
        flush=True,
    )
    if todo:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        # Rewrite the checkpoint with only complete questions (drops a partial tail).
        with checkpoint.open("w") as fh:
            for rows in done.values():
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        tasks = [(e, evidence_of[e.qid], ks) for e in todo]
        ctx = mp.get_context("spawn")
        with (
            ctx.Pool(workers, init_fn, init_args, maxtasksperchild=max_tasks) as pool,
            checkpoint.open("a") as fh,
        ):
            for n, (qid, rows) in enumerate(pool.imap_unordered(_one, tasks), start=1):
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                done[qid] = rows
                if n % 25 == 0 or n == len(tasks):
                    print(f"[parallel] {len(done)}/{len(examples)} questions", flush=True)
    return [r for e in examples for r in done[e.qid]]
