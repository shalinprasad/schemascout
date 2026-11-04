"""Foreign-key structure: graph, neighbour bonus and join-path expansion."""

from __future__ import annotations

import networkx as nx

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.models import ScoredTable
from schemascout.retrieval.base import rerank_in_place


class FKGraph:
    """Undirected NetworkX graph: one node per table, one edge per FK."""

    def __init__(self, catalog: SchemaCatalog) -> None:
        self.graph = nx.Graph()
        self.graph.add_nodes_from(catalog.ids())
        self.graph.add_edges_from(catalog.fk_edges())

    def neighbors(self, tid: str) -> set[str]:
        return set(self.graph.neighbors(tid)) if tid in self.graph else set()

    def shortest_path(self, a: str, b: str) -> list[str] | None:
        """Table ids from a to b inclusive, or None if not connected."""
        try:
            return nx.shortest_path(self.graph, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None


class FKScorer:
    """Add λ · max score of an FK neighbour among the top m: s'(t) = s(t) + λ max s(u)."""

    def __init__(self, graph: FKGraph, fk_lambda: float) -> None:
        self.graph = graph
        self.fk_lambda = fk_lambda

    def rescore(self, top_m: list[ScoredTable]) -> list[ScoredTable]:
        """Rescore and re-sort the top-m list (uses the original scores, one pass)."""
        if self.fk_lambda == 0:
            return top_m
        base = {s.table_id: s.score for s in top_m}
        for s in top_m:
            neigh = [base[u] for u in self.graph.neighbors(s.table_id) if u in base]
            s.fk_bonus = self.fk_lambda * max(neigh) if neigh else 0.0
            s.score = base[s.table_id] + s.fk_bonus
        return rerank_in_place(top_m)


class JoinPathExpander:
    """If top tables from one database are not connected, add the tables on the
    shortest FK path between them (paths up to `max_hops` edges)."""

    def __init__(self, graph: FKGraph, catalog: SchemaCatalog, max_hops: int = 3) -> None:
        self.graph = graph
        self.catalog = catalog
        self.max_hops = max_hops

    def expand(self, top_k: list[ScoredTable]) -> list[ScoredTable]:
        """Return top_k plus any bridge tables (appended, marked `added_by_join_path`)."""
        selected = [s.table_id for s in top_k]
        added: list[str] = []
        by_db: dict[str, list[str]] = {}
        for tid in selected:
            by_db.setdefault(self.catalog.db_of(tid), []).append(tid)

        for tids in by_db.values():
            if len(tids) < 2:
                continue
            anchor = tids[0]  # highest-ranked table of this database
            for other in tids[1:]:
                group = set(tids) | set(added)
                if nx.has_path(self.graph.graph.subgraph(group), anchor, other):
                    continue  # already joined through selected tables
                path = self.graph.shortest_path(anchor, other)
                if path is None or len(path) - 1 > self.max_hops:
                    continue
                added.extend(t for t in path[1:-1] if t not in group)

        extra = [
            ScoredTable(table_id=t, score=0.0, rank=len(top_k) + i + 1, added_by_join_path=True)
            for i, t in enumerate(dict.fromkeys(added))
        ]
        return top_k + extra
