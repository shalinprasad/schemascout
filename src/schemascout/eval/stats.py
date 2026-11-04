"""Paired bootstrap confidence intervals and McNemar's exact test."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest


class Stats:
    """Significance helpers for paired per-question scores."""

    @staticmethod
    def bootstrap(
        a: Sequence[float],
        b: Sequence[float] | None = None,
        n: int = 1000,
        seed: int = 42,
        alpha: float = 0.05,
    ) -> dict[str, float]:
        """95% CI of mean(a), or of mean(a - b) when b is given (paired resampling)."""
        x = np.asarray(a, dtype=float)
        if b is not None:
            x = x - np.asarray(b, dtype=float)
        if len(x) == 0:
            return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(x), size=(n, len(x)))
        means = x[idx].mean(axis=1)
        return {
            "mean": float(x.mean()),
            "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)),
        }

    @staticmethod
    def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
        """Exact McNemar test on paired binary outcomes (two-sided)."""
        a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
        b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
        n = a_only + b_only
        p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
        return {"a_only": a_only, "b_only": b_only, "p_value": float(p)}
