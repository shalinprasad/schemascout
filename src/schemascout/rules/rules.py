"""Business-rule evidence: chunk Markdown docs, retrieve chunks, provide P_i."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import bm25s
import numpy as np

from schemascout.models import Example, RuleChunk
from schemascout.retrieval.encoder import Encoder
from schemascout.utils.text import tokenize

_H1 = re.compile(r"^#\s+(.+)$")
_H2 = re.compile(r"^##\s+(.+)$")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class RuleChunker:
    """Split each Markdown doc at `##` headings; id = `<file stem>#<heading slug>`.

    Text before the first `##` (after the `#` title) becomes an `#intro` chunk if it
    is not empty. Each chunk's title is "Doc title — Section".
    """

    def chunk(self, files: Iterable[str | Path]) -> list[RuleChunk]:
        chunks: list[RuleChunk] = []
        for f in sorted(Path(p) for p in files):
            doc_title, section, buf = f.stem.replace("_", " "), "intro", []
            for line in f.read_text().splitlines():
                if m := _H1.match(line):
                    doc_title = m.group(1).strip()
                elif m := _H2.match(line):
                    chunks += self._make(f, doc_title, section, buf)
                    section, buf = m.group(1).strip(), []
                else:
                    buf.append(line)
            chunks += self._make(f, doc_title, section, buf)
        return chunks

    @staticmethod
    def _make(f: Path, doc_title: str, section: str, buf: list[str]) -> list[RuleChunk]:
        """One chunk for a finished section, or none if it has no text."""
        text = "\n".join(buf).strip()
        if not text:
            return []
        title = f"{doc_title} — {section}" if section != "intro" else doc_title
        return [
            RuleChunk(
                rule_id=f"{f.stem}#{slugify(section)}", title=title, text=text, source_file=f.name
            )
        ]


class RuleRetriever:
    """Hybrid search over rule chunks: dense cosine + BM25, fused with reciprocal rank
    fusion (RRF, constant 60) so the two score scales never need calibrating."""

    RRF_K = 60

    def __init__(self, chunks: list[RuleChunk], encoder: Encoder, hybrid: bool = True) -> None:
        self.chunks = chunks
        self.encoder = encoder
        self.hybrid = hybrid
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        self.matrix = encoder.encode(texts) if chunks else np.zeros((0, 1), dtype=np.float32)
        self.bm25 = bm25s.BM25()
        if chunks:
            self.bm25.index([tokenize(t) for t in texts], show_progress=False)

    def retrieve(self, q: str, k: int) -> list[RuleChunk]:
        """Top-k chunks for question q (deterministic tie-break on rule id)."""
        if not self.chunks:
            return []
        dense = self.matrix @ self.encoder.query(q)
        order = {"dense": np.argsort(-dense, kind="stable")}
        if self.hybrid:
            tokens = tokenize(q)
            bm = self.bm25.get_scores(tokens) if tokens else np.zeros(len(self.chunks))
            order["bm25"] = np.argsort(-bm, kind="stable")
        fused = np.zeros(len(self.chunks))
        for ranks in order.values():
            for pos, idx in enumerate(ranks):
                fused[idx] += 1.0 / (self.RRF_K + pos + 1)
        best = sorted(range(len(self.chunks)), key=lambda i: (-fused[i], self.chunks[i].rule_id))
        return [self.chunks[i] for i in best[:k]]


class NearestEvidenceRetriever:
    """Evidence as an agent would get it without hand-written hints: the evidence of the
    most similar BIRD train question (top-1 by question cosine, same encoder).

    BIRD train and dev share no databases, so the evidence can only help through
    general knowledge (formulas, value codes), never by naming the dev question's
    columns directly.
    """

    def __init__(self, pool: list[Example], encoder: Encoder) -> None:
        self.pool = [e for e in pool if e.evidence.strip()]
        self.encoder = encoder
        self.matrix = encoder.encode(
            [encoder.query_prefix + e.question for e in self.pool]
            if hasattr(encoder, "query_prefix")
            else [e.question for e in self.pool]
        )

    def nearest(self, question: str) -> Example | None:
        """The pool question most similar to `question` (ties: lowest qid)."""
        if not self.pool:
            return None
        sims = self.matrix @ self.encoder.query(question)
        best = max(range(len(self.pool)), key=lambda i: (sims[i], -i))
        return self.pool[best]


class EvidenceProvider:
    """P_i: BIRD's hand-written evidence (or the nearest train question's evidence),
    the top rule chunks for ERP questions, and nothing for Spider."""

    def __init__(
        self,
        rule_retriever: RuleRetriever | None = None,
        k: int = 3,
        nearest: NearestEvidenceRetriever | None = None,
    ) -> None:
        self.rule_retriever = rule_retriever
        self.k = k
        self.nearest = nearest

    def chunks(self, example: Example) -> list[RuleChunk]:
        if example.source != "erp" or self.rule_retriever is None:
            return []
        return self.rule_retriever.retrieve(example.question, self.k)

    def get(self, example: Example) -> str:
        if example.source == "bird":
            if self.nearest is not None:
                hit = self.nearest.nearest(example.question)
                return hit.evidence if hit else ""
            return example.evidence
        if example.source == "spider":
            return ""
        return format_rules(self.chunks(example))


def format_rules(chunks: list[RuleChunk]) -> str:
    """Rule chunks as prompt/retrieval text."""
    return "\n\n".join(f"[{c.rule_id}] {c.title}\n{c.text}" for c in chunks)
