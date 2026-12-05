"""Common interface for every table retriever."""

from __future__ import annotations

from abc import ABC, abstractmethod

from schemascout.models import ScoredTable, State


class BaseTableRetriever(ABC):
    """All methods score every table in the catalog; `rank` keeps the top k.

    Subclasses implement `score(state)`, returning one ScoredTable per table.
    """

    name: str = "base"

    @abstractmethod
    def score(self, state: State) -> list[ScoredTable]:
        """Score all tables for this state (any order)."""

    def rank(self, state: State, k: int) -> list[ScoredTable]:
        """Top-k tables, highest score first, with 1-based ranks.

        Ties break on table id so runs are deterministic.
        """
        scored = scope_filter(self.score(state), state)
        scored = sorted(scored, key=lambda s: (-s.score, s.table_id))[:k]
        for i, s in enumerate(scored, start=1):
            s.rank = i
        return scored


def rerank_in_place(tables: list[ScoredTable]) -> list[ScoredTable]:
    """Sort by score (ties by id) and renumber ranks."""
    tables.sort(key=lambda s: (-s.score, s.table_id))
    for i, s in enumerate(tables, start=1):
        s.rank = i
    return tables


def scope_filter(tables: list[ScoredTable], state: State) -> list[ScoredTable]:
    """Per-database setting: keep only tables of `state.db_scope` (no-op when pooled)."""
    if not state.db_scope:
        return tables
    prefix = state.db_scope.lower() + "."
    return [t for t in tables if t.table_id.startswith(prefix)]
