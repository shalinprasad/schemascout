"""Load BIRD and ERP questions as `Example` objects."""

from __future__ import annotations

import json
from pathlib import Path

from schemascout.catalog.gold import GoldTableExtractor
from schemascout.models import Example


class BirdLoader:
    """Load BIRD dev questions, gold SQL, evidence and DB paths."""

    def __init__(self, bird_dir: str | Path) -> None:
        self.bird_dir = Path(bird_dir)
        self.extractor = GoldTableExtractor()

    def load(self, split: str = "dev") -> list[Example]:
        """Load all questions of `split` (only "dev" is downloaded)."""
        rows = json.loads((self.bird_dir / f"{split}.json").read_text())
        out = []
        for r in rows:
            gold = sorted(self.extractor.extract(r["SQL"], r["db_id"]))
            out.append(
                Example(
                    qid=f"bird-{r['question_id']}",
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

    def db_path(self, db_id: str) -> Path:
        return self.bird_dir / "dev_databases" / db_id / f"{db_id}.sqlite"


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
