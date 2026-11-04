"""The agent loop as a LangGraph state machine (docs/spec.md section 7.2).

get_evidence -> retrieve -> structure -> generate -> execute -> (done | rewrite_error)
rewrite_error -> retrieve      (mode re_retrieve, when ê is not empty)
rewrite_error -> generate      (mode frozen, or ê empty: same tables again)

At most `max_calls` generator calls. In frozen mode the generator sees the last SQL
and its error; the retriever never does.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from schemascout.agent.sql import ErrorClassifier, ErrorRewriter, SQLExecutor, SQLGenerator
from schemascout.models import Attempt, Example, ExecResult, ScoredTable, State, Trajectory
from schemascout.retrieval.pipeline import RetrievalPipeline
from schemascout.rules import EvidenceProvider


class AgentState(TypedDict, total=False):
    example: Example
    evidence: str
    error_query: str
    step: int
    ranking: list[ScoredTable]
    tables_sent: list[str]
    sql: str | None
    result: ExecResult | None
    attempts: list[Attempt]
    previous: tuple[str, str] | None  # (sql, error) for the frozen-mode prompt block
    evidence_ids: list[str]


class AgentGraph:
    """Build once per method/config; `run(example, mode)` returns a Trajectory."""

    def __init__(
        self,
        pipeline: RetrievalPipeline,
        evidence: EvidenceProvider,
        generator: SQLGenerator,
        executor: SQLExecutor,
        db_path_of: callable,
        max_calls: int = 3,
        method: str = "",
    ) -> None:
        self.pipeline = pipeline
        self.evidence = evidence
        self.generator = generator
        self.executor = executor
        self.db_path_of = db_path_of
        self.max_calls = max_calls
        self.method = method
        self.classifier = ErrorClassifier()
        self.rewriter = ErrorRewriter()
        self.mode = "re_retrieve"
        self.graph = self._build()

    # ---- nodes ----------------------------------------------------------------------
    def _get_evidence(self, s: AgentState) -> AgentState:
        ex = s["example"]
        chunks = self.evidence.chunks(ex)
        return {
            "evidence": self.evidence.get(ex),
            "evidence_ids": [c.rule_id for c in chunks],
            "error_query": "",
            "step": 0,
            "attempts": [],
            "previous": None,
        }

    def _state(self, s: AgentState) -> State:
        return State(
            question=s["example"].question,
            evidence=s["evidence"],
            error_query=s.get("error_query", ""),
            step=s["step"],
        )

    def _retrieve(self, s: AgentState) -> AgentState:
        return {"ranking": self.pipeline.rank(self._state(s))}

    def _structure(self, s: AgentState) -> AgentState:
        out = self.pipeline.structure(s["ranking"])
        return {"ranking": out.ranking, "tables_sent": out.tables_sent}

    def _generate(self, s: AgentState) -> AgentState:
        previous = s.get("previous") if self.mode == "frozen" else None
        sql, _ = self.generator.generate(
            s["example"].question, s["evidence"], s["tables_sent"], previous
        )
        return {"sql": sql}

    def _execute(self, s: AgentState) -> AgentState:
        result = self.executor.execute(s["sql"], self.db_path_of(s["example"].db_id))
        attempt = Attempt(
            step=s["step"],
            state=self._state(s),
            ranking=s["ranking"],
            tables_sent=s["tables_sent"],
            sql=s["sql"],
            result=result,
        )
        return {"result": result, "attempts": [*s["attempts"], attempt], "step": s["step"] + 1}

    def _rewrite_error(self, s: AgentState) -> AgentState:
        result = s["result"]
        error = result.error_msg or "the query returned no rows"
        e_hat = self.rewriter.rewrite(s["sql"], result) if self.mode == "re_retrieve" else ""
        return {"error_query": e_hat, "previous": (s["sql"], error)}

    # ---- edges ----------------------------------------------------------------------
    def _after_execute(self, s: AgentState) -> str:
        if self.classifier.classify(s["result"]) == "ok" or s["step"] >= self.max_calls:
            return "done"
        return "retry"

    def _after_rewrite(self, s: AgentState) -> str:
        if self.mode == "re_retrieve" and s.get("error_query"):
            return "retrieve"
        return "generate"

    def _build(self):  # noqa: ANN202 - compiled LangGraph
        g = StateGraph(AgentState)
        g.add_node("get_evidence", self._get_evidence)
        g.add_node("retrieve", self._retrieve)
        g.add_node("structure", self._structure)
        g.add_node("generate", self._generate)
        g.add_node("execute", self._execute)
        g.add_node("rewrite_error", self._rewrite_error)
        g.set_entry_point("get_evidence")
        g.add_edge("get_evidence", "retrieve")
        g.add_edge("retrieve", "structure")
        g.add_edge("structure", "generate")
        g.add_edge("generate", "execute")
        g.add_conditional_edges(
            "execute", self._after_execute, {"done": END, "retry": "rewrite_error"}
        )
        g.add_conditional_edges(
            "rewrite_error", self._after_rewrite, {"retrieve": "retrieve", "generate": "generate"}
        )
        return g.compile()

    # ---- public ---------------------------------------------------------------------
    def run(self, example: Example, mode: str = "re_retrieve") -> Trajectory:
        if mode not in ("re_retrieve", "frozen"):
            raise ValueError(mode)
        self.mode = mode
        t0 = time.perf_counter()
        final = self.graph.invoke({"example": example}, {"recursion_limit": 50})
        attempts = final["attempts"]
        return Trajectory(
            qid=example.qid,
            method=self.method,
            mode=mode,
            attempts=attempts,
            final_sql=attempts[-1].sql if attempts else "",
            n_calls=len(attempts),
            total_ms=(time.perf_counter() - t0) * 1000,
        )

    def evidence_ids(self, example: Example) -> list[str]:
        return [c.rule_id for c in self.evidence.chunks(example)]


def db_resolver(paths: dict[str, Path]) -> callable:
    """db_id -> SQLite path, from the catalog's db_paths."""
    return lambda db_id: paths[db_id.lower()]
