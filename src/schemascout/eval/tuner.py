"""Grid search of fusion and structure weights on the tune split only."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.eval.runner import evaluate_retrieval, summarize
from schemascout.models import Example
from schemascout.retrieval.encoder import Encoder
from schemascout.retrieval.pipeline import RetrievalPipeline
from schemascout.utils.config import Config


class Tuner:
    """Pick the grid point with the best coverage@k (ties: smaller weights win).

    Only ever call this with tune-split examples.
    """

    def __init__(
        self,
        base_cfg: Config,
        catalog: SchemaCatalog,
        encoder: Encoder,
        evidence_of: Callable[[Example], str],
        docs: dict[str, str] | None = None,
    ) -> None:
        self.base_cfg = base_cfg
        self.catalog = catalog
        self.encoder = encoder
        self.evidence_of = evidence_of
        self.docs = docs

    def search(
        self, examples: Sequence[Example], grid: dict[str, Sequence[float]], metric_k: int
    ) -> dict:
        """`grid` maps dotted config keys (e.g. "fusion.beta") to candidate values."""
        keys = sorted(grid)
        trials = []
        for values in itertools.product(*(grid[k] for k in keys)):
            overrides = dict(zip(keys, values, strict=True))
            data = self.base_cfg.model_dump()
            for key, value in overrides.items():
                node = data
                *head, last = key.split(".")
                for part in head:
                    node = node[part]
                node[last] = value
            cfg = Config.model_validate(data)
            pipe = RetrievalPipeline(cfg, self.catalog, self.encoder, self.docs)
            rows = evaluate_retrieval(pipe, examples, self.evidence_of, [metric_k])
            summary = summarize(rows)[f"k={metric_k}"]
            trials.append({"params": overrides, **summary})
        best = max(
            trials,
            key=lambda t: (t["coverage"], t["recall"], -sum(t["params"].values())),
        )
        return {"best": best, "trials": trials}
