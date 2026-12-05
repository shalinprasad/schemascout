"""Pydantic data models passed between components (docs/spec.md section 7.1).

Everything is keyed by `qid` so retrieval runs, agent traces and metrics join cleanly.
Table ids are always lowercase `db_id.table_name`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Example(BaseModel):
    """One evaluation question with its gold SQL and gold tables."""

    qid: str
    source: Literal["bird", "spider", "erp"]
    db_id: str
    question: str
    evidence: str = ""
    gold_sql: str
    gold_tables: list[str] = Field(default_factory=list)
    gold_rule_ids: list[str] = Field(default_factory=list)
    n_gold: int = 0
    has_join_table: bool = False
    difficulty: str = ""
    notes: str = ""


class Column(BaseModel):
    """One column of a table, with optional description and sample values."""

    name: str
    type: str = ""
    desc: str = ""
    samples: list[str] = Field(default_factory=list)


class ForeignKey(BaseModel):
    """A foreign key `column -> ref_table.ref_column` (ref_table is a table id)."""

    column: str
    ref_table: str
    ref_column: str


class Table(BaseModel):
    """A table in the pooled catalog. `name` keeps the original casing for DDL."""

    id: str
    db_id: str
    name: str
    columns: list[Column] = Field(default_factory=list)
    pk: list[str] = Field(default_factory=list)
    fks: list[ForeignKey] = Field(default_factory=list)
    description: str = ""
    doc: str = ""


class RuleChunk(BaseModel):
    """One heading-level chunk of a business-rule Markdown document."""

    rule_id: str
    title: str
    text: str
    source_file: str


class State(BaseModel):
    """What the retriever sees: question q, evidence P, rewritten error ê, step."""

    question: str
    evidence: str = ""
    error_query: str = ""
    step: int = 0
    # Per-database setting only: restrict retrieval to this database ("" = pooled).
    db_scope: str = ""


class ScoreParts(BaseModel):
    """Per-signal scores of a table (0 when the signal is missing)."""

    q: float = 0.0
    p: float = 0.0
    e: float = 0.0


class ScoredTable(BaseModel):
    """A ranked table with its score breakdown."""

    table_id: str
    score: float
    parts: ScoreParts = Field(default_factory=ScoreParts)
    fk_bonus: float = 0.0
    rank: int = 0
    added_by_join_path: bool = False


ErrorType = Literal["ok", "no_such_column", "no_such_table", "empty", "syntax", "timeout", "other"]


class ExecResult(BaseModel):
    """Result of running one SQL statement."""

    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list] = Field(default_factory=list)
    error_type: ErrorType = "ok"
    error_msg: str = ""
    ms: float = 0.0


class Attempt(BaseModel):
    """One generate-and-execute step of the agent."""

    step: int
    state: State
    ranking: list[ScoredTable]
    tables_sent: list[str]
    sql: str
    result: ExecResult


class Trajectory(BaseModel):
    """Full agent run for one question."""

    qid: str
    method: str
    mode: str
    attempts: list[Attempt] = Field(default_factory=list)
    final_sql: str = ""
    ex: bool | None = None
    n_calls: int = 0
    total_ms: float = 0.0
