"""Load BIRD, Spider and ERP questions as `Example` objects."""

from __future__ import annotations

import json
from pathlib import Path

import sqlglot

from schemascout.catalog.gold import GoldTableExtractor
from schemascout.models import Example


class BirdLoader:
    """Load BIRD questions, gold SQL and evidence.

    `split="dev"` reads `<bird_dir>/dev.json`; `split="train"` reads
    `<bird_dir>/train.json` (pass the BIRD train folder as `bird_dir`). Train rows have
    no question_id, so their qid is `bird-train-<row index>`.
    """

    def __init__(self, bird_dir: str | Path) -> None:
        self.bird_dir = Path(bird_dir)
        self.extractor = GoldTableExtractor()
        self.skipped: list[str] = []  # qids whose gold SQL does not parse

    def load(self, split: str = "dev") -> list[Example]:
        rows = json.loads((self.bird_dir / f"{split}.json").read_text())
        out = []
        for i, r in enumerate(rows):
            qid = f"bird-{r['question_id']}" if "question_id" in r else f"bird-{split}-{i}"
            try:
                gold = sorted(self.extractor.extract(r["SQL"], r["db_id"]))
            except sqlglot.errors.ParseError:
                self.skipped.append(qid)  # a few train queries are not valid SQLite
                continue
            out.append(
                Example(
                    qid=qid,
                    source="bird",
                    db_id=r["db_id"].lower(),
                    question=r["question"],
                    evidence=r.get("evidence", "") or "",
                    gold_sql=r["SQL"],
                    gold_tables=gold,
                    n_gold=len(gold),
                    difficulty=r.get("difficulty", ""),
                )
            )
        return out

    def db_path(self, db_id: str, split: str = "dev") -> Path:
        return self.bird_dir / f"{split}_databases" / db_id / f"{db_id}.sqlite"


class SpiderLoader:
    """Load Spider questions (no evidence; Spider has none).

    `split="dev"` reads `dev.json` (the questions used for SpiderUnion, as in
    CRUSH4SQL). qid is `spider-<split>-<row index>`.
    """

    def __init__(self, spider_dir: str | Path) -> None:
        self.spider_dir = Path(spider_dir)
        self.extractor = GoldTableExtractor()
        self.skipped: list[str] = []

    def load(self, split: str = "dev") -> list[Example]:
        rows = json.loads((self.spider_dir / f"{split}.json").read_text())
        out = []
        for i, r in enumerate(rows):
            qid = f"spider-{split}-{i}"
            try:
                gold = sorted(self.extractor.extract(r["query"], r["db_id"]))
            except sqlglot.errors.ParseError:
                self.skipped.append(qid)
                continue
            out.append(
                Example(
                    qid=qid,
                    source="spider",
                    db_id=r["db_id"].lower(),
                    question=r["question"],
                    gold_sql=r["query"],
                    gold_tables=gold,
                    n_gold=len(gold),
                )
            )
        return out


class ErpLoader:
    """Load the hand-written ERP question set (JSONL)."""

    def __init__(self, questions_path: str | Path) -> None:
        self.path = Path(questions_path)
        self.extractor = GoldTableExtractor()

    def load(self) -> list[Example]:
        """Gold tables are always re-extracted from gold SQL, never trusted from the file."""
        out = []
        for line in self.path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            gold = sorted(self.extractor.extract(r["gold_sql"], "erp"))
            out.append(
                Example(
                    qid=r["qid"],
                    source="erp",
                    db_id="erp",
                    question=r["question"],
                    evidence="",  # filled by EvidenceProvider from retrieved rules
                    gold_sql=r["gold_sql"],
                    gold_tables=gold,
                    gold_rule_ids=r.get("gold_rule_ids", []),
                    n_gold=len(gold),
                    has_join_table=r.get("has_join_table", False),
                    difficulty=r.get("difficulty", ""),
                    notes=r.get("notes", ""),
                )
            )
        return out
