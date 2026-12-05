"""Seeded samples stratified by number of gold tables (1 / 2 / 3+).

Current protocol (course proposal): tune on a held-out sample of BIRD train, report on
all of BIRD dev, and run the agent on a fixed e2e sample of dev. `make_splits` is the
older dev-only protocol (e2e sample, then tune / test), kept for the ERP-era runs.
"""

from __future__ import annotations

import random
from pathlib import Path

from schemascout.models import Example


def gold_bucket(n_gold: int) -> str:
    """Stratum by number of gold tables: 1 / 2 / 3+."""
    return "3+" if n_gold >= 3 else str(n_gold)


def _stratified_take(examples: list[Example], n: int, rng: random.Random) -> list[Example]:
    """Take n examples keeping the 1/2/3+ proportions (largest-remainder rounding)."""
    strata: dict[str, list[Example]] = {}
    for e in examples:
        strata.setdefault(gold_bucket(e.n_gold), []).append(e)
    total = len(examples)
    quotas = {s: n * len(v) / total for s, v in strata.items()}
    counts = {s: int(q) for s, q in quotas.items()}
    for s in sorted(quotas, key=lambda s: quotas[s] - counts[s], reverse=True)[
        : n - sum(counts.values())
    ]:
        counts[s] += 1
    out = []
    for s in sorted(strata):
        pool = sorted(strata[s], key=lambda e: e.qid)
        rng.shuffle(pool)
        out.extend(pool[: counts[s]])
    return out


def stratified_sample(examples: list[Example], n: int, seed: int) -> list[str]:
    """Seeded sample of n qids keeping the 1/2/3+ gold-table proportions (sorted)."""
    if n >= len(examples):
        return sorted((e.qid for e in examples), key=_qid_key)
    picked = _stratified_take(examples, n, random.Random(seed))
    return sorted((e.qid for e in picked), key=_qid_key)


def make_splits(
    examples: list[Example], seed: int, sample_n: int, tune_frac: float
) -> dict[str, list[str]]:
    """Return qid lists for `e2e_sample`, `tune` and `test` (disjoint)."""
    rng = random.Random(seed)
    sample = _stratified_take(examples, sample_n, rng)
    sample_ids = {e.qid for e in sample}
    rest = [e for e in examples if e.qid not in sample_ids]
    tune = _stratified_take(rest, round(tune_frac * len(rest)), rng)
    tune_ids = {e.qid for e in tune}
    test = [e for e in rest if e.qid not in tune_ids]
    return {
        "e2e_sample": sorted(sample_ids, key=_qid_key),
        "tune": sorted(tune_ids, key=_qid_key),
        "test": sorted((e.qid for e in test), key=_qid_key),
    }


def save_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n")


def load_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _qid_key(qid: str) -> tuple:
    head, _, num = qid.rpartition("-")
    return (head, int(num)) if num.isdigit() else (qid, 0)
