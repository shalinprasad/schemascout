"""Text document per table, the thing BM25 and the encoder index.

Two layouts (config `table_doc.layout`):

- "budget" (default since 2026-12-05): spends the encoder's 512-token budget on what
  matches first. Order: table name, FK neighbours, every column name, then
  descriptions and sample values. bge-base (and the cross-encoder) truncate at 512
  tokens, so anything cut falls in the enrichment part, never in the names.
- "legacy": the earlier layout (one line per column with its description and samples,
  FK neighbours last). Kept as a variant to measure what the layout changes.

Documents are never cut here: BM25 reads all of a document; the encoder truncates.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import lru_cache

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.models import Table
from schemascout.utils.config import TableDocOpts
from schemascout.utils.text import split_identifier

log = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]


@lru_cache(maxsize=4)
def token_counter(model_name: str) -> TokenCounter:
    """Length in the encoder's tokens, [CLS]/[SEP] included (they count toward 512)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    return lambda text: len(tok(text, add_special_tokens=True, verbose=False)["input_ids"])


class TableDocBuilder:
    """Build a table's text. The same documents are used by every method.

    `count_tokens` (from `token_counter(embed_model)`) is needed by the "budget" layout
    to decide whether all column names fit with their split forms.
    """

    def __init__(self, catalog: SchemaCatalog, count_tokens: TokenCounter | None = None) -> None:
        self.catalog = catalog
        self.count_tokens = count_tokens
        # Tables whose name + FK + column-name section alone exceeds the limit (so even
        # some column names are cut by the encoder), with that section's token count.
        self.names_over_limit: dict[str, int] = {}

    def build(self, tid: str, opts: TableDocOpts) -> str:
        t = self.catalog.get(tid)
        if opts.layout == "legacy":
            return self._legacy(t, opts)
        return self._budget(t, opts)

    def build_all(self, opts: TableDocOpts) -> dict[str, str]:
        """Docs for every table in the catalog, keyed by table id."""
        return {tid: self.build(tid, opts) for tid in self.catalog.ids()}

    # ---- shared ---------------------------------------------------------------------

    def _neighbors(self, t: Table, opts: TableDocOpts) -> list[str]:
        # Outgoing FKs first (what this table points to), then incoming ones (a header
        # should mention its line table). Capped: hub tables like a customer master have
        # 40+ incoming FKs, which would drown the rest of the document.
        out = sorted({self.catalog.get(fk.ref_table).name for fk in t.fks} - {t.name})
        inc = sorted(
            {
                o.name
                for o in self.catalog.tables(t.db_id)
                if o.id != t.id and any(fk.ref_table == t.id for fk in o.fks)
            }
            - set(out)
        )
        return (out + inc)[: opts.max_neighbors]

    # ---- layouts --------------------------------------------------------------------

    def _budget(self, t: Table, opts: TableDocOpts) -> str:
        head = [f"table {t.name} ({split_identifier(t.name)})"]
        if opts.fk_neighbors and (neigh := self._neighbors(t, opts)):
            head.append("related tables: " + ", ".join(neigh))

        def names(with_split: bool) -> str:
            parts = []
            for c in t.columns:
                split = split_identifier(c.name)
                # The split form adds nothing when it equals the name (e.g. "cds").
                add = with_split and split != c.name.lower()
                parts.append(f"{c.name} ({split})" if add else c.name)
            return "columns: " + ", ".join(parts)

        cols = names(with_split=True)
        if self.count_tokens is None:
            raise ValueError("the budget layout needs count_tokens (token_counter(model))")
        if self.count_tokens("\n".join([*head, cols])) > opts.max_tokens:
            cols = names(with_split=False)  # drop the duplicated (split) name to fit all
            n_names = self.count_tokens("\n".join([*head, cols]))
            if n_names > opts.max_tokens:
                self.names_over_limit[t.id] = n_names
                log.warning(
                    "%s: column names alone take %d tokens (> %d)", t.id, n_names, opts.max_tokens
                )
        missing = [c.name for c in t.columns if c.name not in cols]
        assert not missing, f"{t.id}: column names missing from the document: {missing}"

        enrich = []
        if opts.descriptions and t.description:
            enrich.append(f"description: {t.description}")
        for c in t.columns:
            bits = []
            if opts.descriptions and c.desc:
                bits.append(c.desc[:200])
            if opts.samples > 0 and c.samples:
                bits.append("e.g. " + ", ".join(c.samples[: opts.samples]))
            if bits:
                enrich.append(f"{c.name}: " + " ".join(bits))
        doc = "\n".join([*head, cols, *enrich])
        n = self.count_tokens(doc)
        if n > opts.max_tokens:
            # Expected for wide tables: the encoder cuts the enrichment part only.
            log.info("%s: %d tokens (> %d)", t.id, n, opts.max_tokens)
        return doc

    def _legacy(self, t: Table, opts: TableDocOpts) -> str:
        lines = [f"table {t.name} ({split_identifier(t.name)})"]
        if opts.descriptions and t.description:
            lines.append(f"description: {t.description}")
        for c in t.columns:
            line = f"column {c.name} ({split_identifier(c.name)})"
            if opts.descriptions and c.desc:
                line += f": {c.desc[:200]}"
            if opts.samples > 0 and c.samples:
                line += f" e.g. {', '.join(c.samples[: opts.samples])}"
            lines.append(line)
        if opts.fk_neighbors and (neigh := self._neighbors(t, opts)):
            lines.append("related tables: " + ", ".join(neigh))
        return "\n".join(lines)


def doc_length_stats(docs: dict[str, str], count_tokens: TokenCounter, limit: int) -> dict:
    """Token lengths of the documents: how many exceed `limit`, and the longest."""
    lens = {tid: count_tokens(d) for tid, d in docs.items()}
    over = sorted(((n, tid) for tid, n in lens.items() if n > limit), reverse=True)
    return {
        "n_docs": len(lens),
        "limit": limit,
        "n_over_limit": len(over),
        "max_tokens": max(lens.values(), default=0),
        "over_limit": [{"table": tid, "tokens": n} for n, tid in over],
    }
