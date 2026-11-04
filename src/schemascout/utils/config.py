"""Typed config loaded from YAML, with a stable hash (docs/spec.md section 7.3).

Every config file is deep-merged over `configs/default.yaml`, so dataset configs only
list what they change.
"""

from __future__ import annotations

import hashlib
import json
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


class FusionCfg(BaseModel):
    beta: float = 0.5
    gamma: float = 0.5


class StructureCfg(BaseModel):
    fk_lambda: float = 0.2
    join_path: bool = True
    # Longest FK path (in hops) the JoinPathExpander may add between two top tables.
    max_path_hops: int = 3


class RerankCfg(BaseModel):
    enabled: bool = False
    model: str = "BAAI/bge-reranker-base"
    depth: int = 20
    # "cuda" on a GPU machine; the bi-encoder always stays on CPU so rankings match.
    device: str = "cpu"


class AgentCfg(BaseModel):
    max_calls: int = 3
    mode: Literal["re_retrieve", "frozen"] = "re_retrieve"


class LLMCfg(BaseModel):
    model: str = "qwen2.5-coder:3b"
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


class PathsCfg(BaseModel):
    bird_dir: str = "data/bird"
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
    ks: list[int] = Field(default_factory=lambda: [5, 10])
    tune_frac: float = 0.3
    e2e_sample: int = 150
    bootstrap: int = 1000


class Config(BaseModel):
    """All settings for one run. Use `Config.load(path)`."""

    dataset: Literal["bird_dev_pooled", "erp"] = "bird_dev_pooled"
    retriever: Literal["bm25", "dense", "concat_evidence", "state_aware"] = "state_aware"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    table_doc: TableDocOpts = Field(default_factory=TableDocOpts)
    fusion: FusionCfg = Field(default_factory=FusionCfg)
    structure: StructureCfg = Field(default_factory=StructureCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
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
                "table_doc": self.table_doc.model_dump(),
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
