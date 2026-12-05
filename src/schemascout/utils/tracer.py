"""JSONL trace writer: one line per question, plus run metadata (config, hash, git)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from schemascout.utils.config import Config


def git_commit() -> str:
    """Current git commit, with `-dirty` if the tree has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_metadata(cfg: Config, **extra: Any) -> dict[str, Any]:
    """Config, its hash, the git commit, the encoder and the index hash, saved next to
    every result (encoder and index are also inside `config`; top level for audits)."""
    return {
        "config": cfg.model_dump(mode="json"),
        "config_hash": cfg.hash(),
        "git_commit": git_commit(),
        "encoder": cfg.embed_model,
        "index_hash": cfg.index_hash(),
        **extra,
    }


def completed_run(path: str | Path, cfg: Config, n_rows: int) -> bool:
    """True if `path` already holds a finished run of this exact config: its meta has
    the same config hash and the .jsonl has all `n_rows` rows. Runs from other configs
    (e.g. an earlier encoder) or cut short are not "done" and are run again."""
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    if not (path.exists() and meta_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    with path.open() as fh:
        rows = sum(1 for line in fh if line.strip())
    return meta.get("config_hash") == cfg.hash() and rows == n_rows


class Tracer:
    """Writes `<run>.jsonl` (one record per question) and `<run>.meta.json`."""

    def __init__(self, path: str | Path, meta: dict[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        self._fh = self.path.open("w")

    def write(self, record: BaseModel | dict[str, Any]) -> None:
        data = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
        self._fh.write(json.dumps(data) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> Tracer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all records of a JSONL file."""
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]
