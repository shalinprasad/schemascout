"""Load everything a script needs for one config: catalog, questions, evidence.

The catalog is cached as JSON under `indexes/<index hash>/` by build_index.py.
"""

from __future__ import annotations

from pathlib import Path

from schemascout.catalog import BirdLoader, ErpLoader, SchemaCatalog
from schemascout.eval.splits import load_ids
from schemascout.models import Example
from schemascout.retrieval.encoder import Encoder
from schemascout.rules import EvidenceProvider, RuleChunker, RuleRetriever
from schemascout.utils.config import Config


def index_dir(cfg: Config) -> Path:
    return cfg.resolve(cfg.paths.index_dir) / cfg.index_hash()


def build_catalog(cfg: Config) -> SchemaCatalog:
    """Read the catalog from the source databases (slow for BIRD)."""
    n = cfg.table_doc.samples
    if cfg.dataset == "erp":
        return SchemaCatalog.from_erp(
            cfg.resolve(cfg.paths.erp_db), cfg.resolve(cfg.paths.erp_dictionary), n
        )
    return SchemaCatalog.from_bird(cfg.resolve(cfg.paths.bird_dir), n)


def load_catalog(cfg: Config) -> SchemaCatalog:
    """Cached catalog if build_index.py has run, otherwise build and cache it."""
    path = index_dir(cfg) / "catalog.json"
    if path.exists():
        return SchemaCatalog.load(path)
    cat = build_catalog(cfg)
    cat.save(path)
    return cat


def load_examples(cfg: Config, split: str | None = None) -> list[Example]:
    """All questions of the dataset, or only those of a saved split
    (`tune`, `test`, `e2e_sample`; BIRD only)."""
    if cfg.dataset == "erp":
        examples = ErpLoader(cfg.resolve(cfg.paths.erp_questions)).load()
        if split not in (None, "all"):
            raise ValueError("ERP has no splits; it is never used for tuning")
        return examples
    examples = BirdLoader(cfg.resolve(cfg.paths.bird_dir)).load("dev")
    if split in (None, "all"):
        return examples
    ids = set(load_ids(split_path(cfg, split)))
    return [e for e in examples if e.qid in ids]


def split_path(cfg: Config, split: str) -> Path:
    if split == "e2e_sample":
        return cfg.resolve(cfg.paths.samples_dir) / "bird_e2e_sample.txt"
    return cfg.resolve(cfg.paths.splits_dir) / f"bird_{split}.txt"


def make_evidence(cfg: Config, encoder: Encoder) -> EvidenceProvider:
    """BIRD: the dataset's own evidence. ERP: top-k retrieved rule chunks."""
    if cfg.dataset != "erp":
        return EvidenceProvider()
    chunks = RuleChunker().chunk(sorted(cfg.resolve(cfg.paths.rules_dir).glob("*.md")))
    return EvidenceProvider(RuleRetriever(chunks, encoder), cfg.rules.k)


def db_path(cfg: Config, catalog: SchemaCatalog, db_id: str) -> Path:
    return catalog.db_paths[db_id]


def make_agent(cfg: Config, method: str, encoder: Encoder | None = None):  # noqa: ANN201
    """Full agent for a config: catalog, retrieval pipeline, evidence, LLM, executor."""
    from schemascout.agent import AgentGraph, LLMClient, SQLExecutor, SQLGenerator, db_resolver
    from schemascout.retrieval import RetrievalPipeline

    encoder = encoder or Encoder(cfg.embed_model)
    catalog = load_catalog(cfg)
    pipeline = RetrievalPipeline(cfg, catalog, encoder)
    llm = LLMClient(cfg.llm, cfg.resolve(cfg.paths.cache_dir), cfg.seed)
    return AgentGraph(
        pipeline=pipeline,
        evidence=make_evidence(cfg, encoder),
        generator=SQLGenerator(llm, catalog),
        executor=SQLExecutor(cfg.exec.timeout_s, cfg.exec.max_rows),
        db_path_of=db_resolver(catalog.db_paths),
        max_calls=cfg.agent.max_calls,
        method=method,
    )
