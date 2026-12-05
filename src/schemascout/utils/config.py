"""Typed config loaded from YAML, with a stable hash (docs/spec.md section 7.3).

Every config file is deep-merged over `configs/default.yaml`, so dataset configs only
list what they change.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


class TableDocOpts(BaseModel):
    descriptions: bool = True
    samples: int = 3
    fk_neighbors: bool = True
    # Cap on FK neighbours listed in a table document (outgoing first).
    max_neighbors: int = 8
    # "budget": name, FK neighbours, all column names, then descriptions/samples (what
    # the encoder's 512-token truncation cuts). "legacy": the earlier per-column layout.
    layout: Literal["budget", "legacy"] = "budget"
    # Encoder input limit in tokens (bge-base and bge-reranker-base: 512).
    max_tokens: int = 512


class FusionCfg(BaseModel):
    beta: float = 0.5
    gamma: float = 0.5


class StructureCfg(BaseModel):
    fk_lambda: float = 0.2
    join_path: bool = True
    # Longest FK path (in hops) the JoinPathExpander may add between two top tables.
    max_path_hops: int = 3


class BM25Cfg(BaseModel):
    """BM25 (B1) parameters, passed to bm25s.BM25 explicitly so runs record them."""

    k1: float = 0.9
    b: float = 0.4
    method: Literal["lucene", "robertson", "atire", "bm25l", "bm25+"] = "lucene"


class RerankCfg(BaseModel):
    enabled: bool = False
    model: str = "BAAI/bge-reranker-base"
    depth: int = 20
    # Pairs per CrossEncoder.predict call (32 = the library default used before).
    batch_size: int = 32
    # "cuda" on a GPU machine (or set SCHEMASCOUT_DEVICE=cuda).
    device: str = "cpu"
    # What the cross-encoder reads: "question" (B3: question only) or "state"
    # (q + P + ê joined, used when the reranker sits on top of evidence-aware retrieval).
    query: Literal["question", "state"] = "state"


class AppendCfg(BaseModel):
    """B4 (MURRE-style supplement): append the top-n tables of a first pass to the query."""

    n: int = 3


class CrushCfg(BaseModel):
    """B5 (CRUSH4SQL, reimplemented): LLM-hallucinated schema + collective selection."""

    # Schema elements (columns) kept for greedy selection, as in the CRUSH code (TOPK).
    top_elements: int = 100


class JarCfg(BaseModel):
    """B6 (JAR): mixed-integer program over the dense top candidates."""

    candidates: int = 20  # t_num in the JAR code
    # Objective weights w1..w5 from the JAR code (BIRD with a dense coarse retriever).
    weights: list[float] = Field(default_factory=lambda: [3.0, 8.0, 1.0, 3.0, 1.0])
    # Keep only the strongest column pairs per table pair (keeps the MIP solvable).
    max_col_pairs: int = 5
    time_limit_s: int = 60
    # Distinct values read per column for the value-overlap (Jaccard) score.
    max_values: int = 100_000


class AgentCfg(BaseModel):
    max_calls: int = 3
    mode: Literal["re_retrieve", "frozen"] = "re_retrieve"


class LLMCfg(BaseModel):
    model: str = "qwen2.5:7b-instruct"
    temperature: float = 0.0
    timeout_s: int = 120
    # Ollama's default context is too small for 5+ tables of DDL plus evidence.
    num_ctx: int = 8192
    max_tokens: int = 512


class ExecCfg(BaseModel):
    timeout_s: float = 10
    max_rows: int = 1000


class RulesCfg(BaseModel):
    k: int = 3


class EvidenceCfg(BaseModel):
    # "gold": BIRD's hand-written evidence. "retrieved": the evidence of the most similar
    # BIRD train question (proposal: check that results hold without hand-written P).
    source: Literal["gold", "retrieved"] = "gold"


class PathsCfg(BaseModel):
    bird_dir: str = "data/bird"
    bird_train_dir: str = "data/bird_train"
    spider_dir: str = "data/spider"
    # Column list that defines SpiderUnion (from the CRUSH4SQL repository).
    spider_union_list: str = "data/spider/spider_UNION.txt"
    # JAR's published query decompositions (data/<dataset>/decomp.json + dev.json).
    jar_dir: str = "data/jar"
    erp_db: str = "data/erp/erp.sqlite"
    erp_dictionary: str = "data/erp/data_dictionary.json"
    rules_dir: str = "data/rules"
    erp_questions: str = "eval/erp_questions.jsonl"
    splits_dir: str = "eval/splits"
    samples_dir: str = "eval/samples"
    index_dir: str = "indexes"
    results_dir: str = "results"
    cache_dir: str = ".cache"


class EvalCfg(BaseModel):
    ks: list[int] = Field(default_factory=lambda: [5, 10, 20])
    # Held-out tuning split drawn from BIRD train (never from dev).
    train_tune_n: int = 1500
    # Smaller BIRD-train sample for the GPU tuning of gamma and k (agent runs).
    train_e2e_n: int = 100
    e2e_sample: int = 500
    bootstrap: int = 1000
    # Method every other method is compared against (proposal: B3).
    reference: str = "b3"


class Config(BaseModel):
    """All settings for one run. Use `Config.load(path)`."""

    # bird_pooled: tables of all BIRD dev + train databases in one index; only the dev
    # questions are evaluated (train schemas are distractors).
    dataset: Literal[
        "bird_dev_pooled", "bird_pooled", "bird_train_pooled", "spider_union", "erp"
    ] = "bird_dev_pooled"
    retriever: Literal[
        "bm25", "dense", "concat_evidence", "state_aware", "append_tables", "crush", "jar"
    ] = "state_aware"
    embed_model: str = "BAAI/bge-base-en-v1.5"
    # BGE v1.5 query instruction (added to queries only, never to table documents).
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    # "cuda" on a GPU machine (or set SCHEMASCOUT_DEVICE=cuda).
    embed_device: str = "cpu"
    # "pooled": search all tables of the dataset; "per_db": only the question's database.
    scope: Literal["pooled", "per_db"] = "pooled"
    table_doc: TableDocOpts = Field(default_factory=TableDocOpts)
    bm25: BM25Cfg = Field(default_factory=BM25Cfg)
    fusion: FusionCfg = Field(default_factory=FusionCfg)
    structure: StructureCfg = Field(default_factory=StructureCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    append: AppendCfg = Field(default_factory=AppendCfg)
    crush: CrushCfg = Field(default_factory=CrushCfg)
    jar: JarCfg = Field(default_factory=JarCfg)
    evidence: EvidenceCfg = Field(default_factory=EvidenceCfg)
    # Which ablation is "full SchemaScout" ("full" or "full_rerank"): chosen on BIRD
    # train by scripts/tune.py (the reranker stays only if it helps there).
    full_method: str = "full"
    k: int = 5
    m: int = 20
    agent: AgentCfg = Field(default_factory=AgentCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    exec: ExecCfg = Field(default_factory=ExecCfg)
    rules: RulesCfg = Field(default_factory=RulesCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)
    seed: int = 42

    @classmethod
    def load(cls, *paths: str | Path | None, **overrides: Any) -> Config:
        """Merge default.yaml, then each of `paths` in order (later wins), then
        `overrides` (dotted keys, e.g. `**{"fusion.beta": 0.25}`)."""
        data = yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}
        for path in paths:
            if path is not None and Path(path).resolve() != DEFAULT_CONFIG:
                data = deep_merge(data, yaml.safe_load(Path(path).read_text()) or {})
        for key, value in overrides.items():
            set_dotted(data, key, value)
        # One switch for a GPU machine (Colab): both neural models move to that device.
        if device := os.environ.get("SCHEMASCOUT_DEVICE"):
            data["embed_device"] = device
            data.setdefault("rerank", {})["device"] = device
        return cls.model_validate(data)

    def hash(self) -> str:
        """Short stable hash of the full config."""
        return _hash(self.model_dump(mode="json"))

    def index_hash(self) -> str:
        """Hash of only the settings that change built indexes."""
        return _hash(
            {
                "dataset": self.dataset,
                "embed_model": self.embed_model,
                # Legacy documents hash as before the layout option existed, so indexes
                # built with them stay valid.
                "table_doc": self.table_doc.model_dump(
                    exclude={"layout", "max_tokens"} if self.table_doc.layout == "legacy" else None
                ),
            }
        )

    def resolve(self, path: str) -> Path:
        """Turn a config path into an absolute path under the repo root."""
        p = Path(path)
        return p if p.is_absolute() else DEFAULT_CONFIG.parents[1] / p


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def set_dotted(data: dict, key: str, value: Any) -> None:
    """Set `data["a"]["b"] = value` for key "a.b" (or "a__b" from keyword args)."""
    parts = key.replace("__", ".").split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]
