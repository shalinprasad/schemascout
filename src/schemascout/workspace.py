"""Load everything a script needs for one config: catalog, questions, evidence, agent.

The catalog is cached as JSON under `indexes/<index hash>/` by build_index.py.

Datasets and their splits (course proposal protocol):
- bird_dev_pooled: `all` / `test` = all 1,534 dev questions (reported results);
  `e2e_sample` = the fixed agent sample (eval.e2e_sample questions).
- bird_pooled: tables of all 80 BIRD databases (11 dev + 69 train) in one index;
  `all` / `test` = the same 1,534 dev questions. Train questions are never loaded.
- bird_train_pooled: `tune` = held-out tuning sample; `tune_e2e` = smaller sample of
  it for the agent-based tuning of gamma and k. Never reported.
- spider_union: `all` / `test` = all Spider dev questions over the 876-table pool.
- erp: all questions, no splits.
"""

from __future__ import annotations

from pathlib import Path

from schemascout.catalog import BirdLoader, ErpLoader, SchemaCatalog, SpiderLoader
from schemascout.eval.splits import load_ids
from schemascout.models import Example
from schemascout.retrieval.encoder import Encoder
from schemascout.rules import EvidenceProvider, NearestEvidenceRetriever, RuleChunker, RuleRetriever
from schemascout.utils.config import Config

# Splits that hold every question of the dataset.
ALL_SPLITS = (None, "all", "test")


def index_dir(cfg: Config) -> Path:
    return cfg.resolve(cfg.paths.index_dir) / cfg.index_hash()


def make_encoder(cfg: Config) -> Encoder:
    """The bi-encoder every method shares (same model, prefix and device)."""
    return Encoder(cfg.embed_model, query_prefix=cfg.embed_query_prefix, device=cfg.embed_device)


def build_catalog(cfg: Config) -> SchemaCatalog:
    """Read the catalog from the source databases (slow for BIRD)."""
    n = cfg.table_doc.samples
    if cfg.dataset == "erp":
        return SchemaCatalog.from_erp(
            cfg.resolve(cfg.paths.erp_db), cfg.resolve(cfg.paths.erp_dictionary), n
        )
    if cfg.dataset == "spider_union":
        return SchemaCatalog.from_spider_union(
            cfg.resolve(cfg.paths.spider_dir), cfg.resolve(cfg.paths.spider_union_list), n
        )
    if cfg.dataset == "bird_train_pooled":
        return SchemaCatalog.from_bird(cfg.resolve(cfg.paths.bird_train_dir), n, split="train")
    dev = SchemaCatalog.from_bird(cfg.resolve(cfg.paths.bird_dir), n)
    if cfg.dataset == "bird_pooled":
        train = SchemaCatalog.from_bird(cfg.resolve(cfg.paths.bird_train_dir), n, split="train")
        return SchemaCatalog.merged(dev, train)
    return dev


def load_catalog(cfg: Config) -> SchemaCatalog:
    """Cached catalog if build_index.py has run, otherwise build and cache it."""
    path = index_dir(cfg) / "catalog.json"
    if path.exists():
        return SchemaCatalog.load(path)
    cat = build_catalog(cfg)
    cat.save(path)
    return cat


def all_examples(cfg: Config) -> list[Example]:
    """Every question of the config's dataset."""
    if cfg.dataset == "erp":
        return ErpLoader(cfg.resolve(cfg.paths.erp_questions)).load()
    if cfg.dataset == "spider_union":
        return SpiderLoader(cfg.resolve(cfg.paths.spider_dir)).load("dev")
    if cfg.dataset == "bird_train_pooled":
        return BirdLoader(cfg.resolve(cfg.paths.bird_train_dir)).load("train")
    return BirdLoader(cfg.resolve(cfg.paths.bird_dir)).load("dev")


def check_gold_in_index(examples: list[Example], catalog: SchemaCatalog) -> None:
    """Raise if any question has a gold table the index does not contain."""
    known = set(catalog.ids())
    missing = {e.qid: [t for t in e.gold_tables if t not in known] for e in examples}
    missing = {q: m for q, m in missing.items() if m}
    if missing:
        first = list(missing.items())[:3]
        raise ValueError(f"{len(missing)} questions have gold tables not in the index: {first}")


def load_examples(cfg: Config, split: str | None = None) -> list[Example]:
    """All questions of the dataset, or only those of a saved split."""
    examples = all_examples(cfg)
    if split in ALL_SPLITS:
        if cfg.dataset == "bird_train_pooled":
            raise ValueError("BIRD train is only used through its `tune` split")
        return examples
    if cfg.dataset in ("erp", "spider_union", "bird_pooled"):
        raise ValueError(f"{cfg.dataset} has no `{split}` split")
    ids = set(load_ids(split_path(cfg, split)))
    return [e for e in examples if e.qid in ids]


def split_path(cfg: Config, split: str) -> Path:
    """Saved qid list of a split (written by scripts/make_splits.py)."""
    if cfg.dataset == "bird_train_pooled" and split in ("tune", "tune_e2e"):
        return cfg.resolve(cfg.paths.splits_dir) / f"bird_train_{split}.txt"
    if cfg.dataset == "bird_dev_pooled" and split == "e2e_sample":
        name = f"bird_dev_e2e_{cfg.eval.e2e_sample}_s{cfg.seed}.txt"
        return cfg.resolve(cfg.paths.samples_dir) / name
    raise ValueError(f"no split `{split}` for {cfg.dataset}")


def make_evidence(cfg: Config, encoder: Encoder) -> EvidenceProvider:
    """P_i for a config.

    BIRD: the dataset's own evidence, or (evidence.source=retrieved) the evidence of
    the most similar BIRD train question. Spider: none. ERP: top-k rule chunks.
    """
    if cfg.dataset == "erp":
        chunks = RuleChunker().chunk(sorted(cfg.resolve(cfg.paths.rules_dir).glob("*.md")))
        return EvidenceProvider(RuleRetriever(chunks, encoder), cfg.rules.k)
    if cfg.evidence.source == "retrieved":
        if cfg.dataset != "bird_dev_pooled":
            raise ValueError("retrieved evidence is defined for BIRD dev only")
        train = BirdLoader(cfg.resolve(cfg.paths.bird_train_dir)).load("train")
        return EvidenceProvider(nearest=NearestEvidenceRetriever(train, encoder))
    return EvidenceProvider()


def db_path(cfg: Config, catalog: SchemaCatalog, db_id: str) -> Path:
    return catalog.db_paths[db_id]


def make_llm(cfg: Config):  # noqa: ANN201 - LLMClient
    from schemascout.agent import LLMClient

    return LLMClient(cfg.llm, cfg.resolve(cfg.paths.cache_dir), cfg.seed)


def make_pipeline(cfg: Config, catalog: SchemaCatalog, encoder: Encoder, llm=None):  # noqa: ANN001,ANN201
    """Retrieval pipeline for a config. B5 (crush) needs the LLM; B6 (jar) the JAR
    decompositions; both are built here so scripts never special-case them."""
    from schemascout.retrieval import RetrievalPipeline

    extra = {}
    if cfg.retriever == "crush":
        extra["llm"] = llm or make_llm(cfg)
    if cfg.retriever == "jar":
        from schemascout.retrieval.jar import load_decompositions

        extra["decompositions"] = load_decompositions(cfg)
    return RetrievalPipeline(cfg, catalog, encoder, **extra)


def make_agent(cfg: Config, method: str, encoder: Encoder | None = None):  # noqa: ANN201
    """Full agent for a config: catalog, retrieval pipeline, evidence, LLM, executor."""
    from schemascout.agent import AgentGraph, SQLExecutor, SQLGenerator, db_resolver

    encoder = encoder or make_encoder(cfg)
    catalog = load_catalog(cfg)
    llm = make_llm(cfg)
    pipeline = make_pipeline(cfg, catalog, encoder, llm)
    return AgentGraph(
        pipeline=pipeline,
        evidence=make_evidence(cfg, encoder),
        generator=SQLGenerator(llm, catalog),
        executor=SQLExecutor(cfg.exec.timeout_s, cfg.exec.max_rows),
        db_path_of=db_resolver(catalog.db_paths),
        max_calls=cfg.agent.max_calls,
        method=method,
    )
