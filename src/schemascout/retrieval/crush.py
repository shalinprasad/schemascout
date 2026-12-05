"""B5: CRUSH4SQL (Kothyari et al., EMNLP 2023), reimplemented.

The published code (github.com/iMayK/CRUSH4SQL) calls the paid OpenAI API with
models that are now retired, so, as the proposal allows, its core is reimplemented
here inside our pipeline. What is kept from the published code:

- the exact few-shot "hallucinate the minimal schema" prompt (`HALLUCINATE_PROMPT`);
- retrieval of schema elements (columns, `db table column`) for every hallucinated
  segment, aggregated with max over segments, keeping the top `top_elements` (TOPK=100);
- the greedy collective selection: each segment is weighted by
  sigmoid(mean entropy - its entropy), an element's gain is weight * (cos + 1) / 2,
  the best uncovered segment is covered each round, and coverage resets once every
  segment is covered. The published edge rewards are all 0, so they are left out.

What differs (same rules as every other method in this project):
- the LLM is our generator (Qwen via Ollama, temperature 0, cached), not GPT-3;
- the encoder is our BGE bi-encoder, not OpenAI/SGPT embeddings;
- the budget is in tables: selection runs until k distinct tables are chosen, and
  the remaining tables follow in order of their best element score (for MRR/depth).
"""

from __future__ import annotations

import math
import re

import numpy as np

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.models import ScoredTable, ScoreParts, State
from schemascout.retrieval.base import BaseTableRetriever, scope_filter
from schemascout.utils.text import split_identifier

# Copied verbatim from CRUSH4SQL demo/utils/openai_main.py (PROMPT["hallucinate_schema"]).
HALLUCINATE_PROMPT = (
    "Hallucinate the minimal schema of a relational database that can be used to answer the natural language question. Here are some examples:\n\n"  # noqa: E501
    "Example 1:\n\nQuestion: What are the names of all stations with a latitude smaller than 37.5?\n\nTables:\n1:station(name, latitude)\n\n"  # noqa: E501
    "Example 2:\n\nQuestion: Count the number of members in club Bootup Balitmore whose age is above 18.\n\nTables:\n1:club(name, club id, club description, location)\n2:member_of_club(club id, student id)\n3:student(student id, age)\n\n"  # noqa: E501
    "Example 3:\n\nQuestion: Show the season, the player, and the name of the team that players belong to.\n\nTables:\n1:match_season(season, team, player)\n2:team(name, team identifier)\n\n"  # noqa: E501
    "Example 4:\n\nQuestion: Find the first name and age of the students who are playing both Football and Lacrosse.\n\nTables:\n1:student(first name, age, student id)\n2:sportsinfo(student id, sportname)\n\n"  # noqa: E501
    "Example 5:\n\nQuestion: What are the names of tourist attractions that can be reached by bus or is at address 254 Ottilie Junction?\n\nTables:\n1:locations(address, location id)\n2:tourist_attractions(location id, name, how to get there)\n\n"  # noqa: E501
    "Example 6:\n\nQuestion: Give the name of the highest paid instructor.\n\nTables:\n1:instructor(name, salary)\n\n"  # noqa: E501
    "Example 7:\n\nQuestion: {0}\n\nTables:"
)

_LINE = re.compile(r"^\s*\d+\s*[:.)]\s*([^()]+?)\s*\(([^)]*)\)")


def parse_segments(text: str) -> list[str]:
    """Hallucinated schema lines `1:table(col a, col b)` -> segments "table col a", ...

    Only the first block is read: parsing stops at a line that starts a new example or
    question (small models sometimes continue the few-shot pattern).
    """
    segments: list[str] = []
    for line in text.splitlines():
        if re.match(r"^\s*(example|question)\b", line, re.I):
            break
        m = _LINE.match(line)
        if not m:
            continue
        table = split_identifier(m.group(1))
        cols = [split_identifier(c) for c in m.group(2).split(",") if c.strip()]
        segments += [f"{table} {c}" for c in cols] or [table]
    return list(dict.fromkeys(s for s in segments if s.strip()))


def _entropy(cos_row: np.ndarray) -> float:
    """Entropy of a segment's (cos+1)/2 scores over the kept elements (CRUSH code)."""
    p = (cos_row + 1) / 2
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def greedy_select(cos: np.ndarray, budget_tables: int, table_of: list[str]) -> list[str]:
    """CRUSH greedy collective selection over elements until `budget_tables` distinct
    tables are chosen. `cos` is segments x elements. Returns tables in pick order."""
    n_seg, n_el = cos.shape
    entropies = [_entropy(cos[i]) for i in range(n_seg)]
    mean_entropy = sum(entropies) / n_seg
    weights = [1 / (1 + math.exp(-(mean_entropy - h))) for h in entropies]
    gain = np.stack([w * (cos[i] + 1) / 2 for i, w in enumerate(weights)])  # seg x el

    covered = [False] * n_seg
    selected_el: set[int] = set()
    tables: list[str] = []
    while len(tables) < budget_tables and len(selected_el) < n_el:
        if all(covered):
            covered = [False] * n_seg  # reset, as in the published code
        best = None  # (gain, segment, element); ties -> first segment, first element
        for i in range(n_seg):
            if covered[i]:
                continue
            row = gain[i].copy()
            if selected_el:
                row[list(selected_el)] = 0.0  # snm = 0 for already selected elements
            j = int(np.argmax(row))
            if best is None or row[j] > best[0]:
                best = (float(row[j]), i, j)
        _, i, j = best
        covered[i] = True
        selected_el.add(j)
        if table_of[j] not in tables:
            tables.append(table_of[j])
    return tables


class CrushRetriever(BaseTableRetriever):
    """B5. `rank(state, k)` hallucinates a schema from the question (question only, as
    in CRUSH), retrieves columns per segment and greedily selects k tables."""

    name = "crush"

    def __init__(
        self,
        catalog: SchemaCatalog,
        encoder,
        llm,
        top_elements: int = 100,  # noqa: ANN001
    ) -> None:
        self.catalog = catalog
        self.encoder = encoder
        self.llm = llm
        self.top_elements = top_elements
        self.el_table: list[str] = []
        texts: list[str] = []
        for t in catalog.tables():
            for c in t.columns:  # element text follows the UNION files: db table column
                self.el_table.append(t.id)
                texts.append(
                    f"{split_identifier(t.db_id)} {split_identifier(t.name)} "
                    f"{split_identifier(c.name)}"
                )
        self.el_matrix = encoder.encode(texts)
        self.last_segments: list[str] = []  # for traces and tests

    def segments(self, question: str) -> list[str]:
        out = parse_segments(self.llm.complete(HALLUCINATE_PROMPT.format(question)))
        return out or [question]  # unparsable answer: fall back to the question itself

    def score(self, state: State) -> list[ScoredTable]:
        """Best element cosine per table (used for the order after the greedy picks)."""
        return self._scores(state)[0]

    def _scores(self, state: State) -> tuple[list[ScoredTable], np.ndarray]:
        self.last_segments = self.segments(state.question)
        seg = np.stack([self.encoder.query(s) for s in self.last_segments])
        cos = seg @ self.el_matrix.T  # segments x elements
        best: dict[str, float] = {}
        for j, tid in enumerate(self.el_table):
            v = float(cos[:, j].max())
            best[tid] = max(best.get(tid, -1.0), v)
        tables = [ScoredTable(table_id=t, score=v, parts=ScoreParts(q=v)) for t, v in best.items()]
        return tables, cos

    def rank(self, state: State, k: int, depth: int | None = None) -> list[ScoredTable]:
        """Greedy-pick k tables, then the rest by best element score, `depth` in all."""
        tables, cos = self._scores(state)
        allowed = {t.table_id for t in scope_filter(tables, state)}
        keep = [j for j, t in enumerate(self.el_table) if t in allowed]
        aggr = cos[:, keep].max(axis=0)
        order = sorted(range(len(keep)), key=lambda x: -aggr[x])[: self.top_elements]
        el_idx = [keep[x] for x in order]
        picked = greedy_select(cos[:, el_idx], k, [self.el_table[j] for j in el_idx])
        by_id = {t.table_id: t for t in tables if t.table_id in allowed}
        rest = sorted((t for t in by_id if t not in picked), key=lambda t: (-by_id[t].score, t))
        out = [by_id[t] for t in picked + rest][: depth or k]
        for i, s in enumerate(out, start=1):
            s.rank = i
        return out
