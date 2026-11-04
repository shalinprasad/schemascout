"""Text document per table, the thing BM25 and the encoder index."""

from __future__ import annotations

from schemascout.catalog.schema_catalog import SchemaCatalog
from schemascout.utils.config import TableDocOpts
from schemascout.utils.text import split_identifier


class TableDocBuilder:
    """Build a table's text: name, split identifiers, columns, descriptions, FK
    neighbours and sample values. The same documents are used by every method."""

    def __init__(self, catalog: SchemaCatalog) -> None:
        self.catalog = catalog

    def build(self, tid: str, opts: TableDocOpts) -> str:
        t = self.catalog.get(tid)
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
        if opts.fk_neighbors:
            # Outgoing FKs first (what this table points to), then incoming ones (a
            # header should mention its line table). Capped: hub tables like a customer
            # master have 40+ incoming FKs, which would drown the rest of the document
            # and push it past the encoder's 512-token limit.
            out = sorted({self.catalog.get(fk.ref_table).name for fk in t.fks} - {t.name})
            inc = sorted(
                {
                    o.name
                    for o in self.catalog.tables(t.db_id)
                    if o.id != t.id and any(fk.ref_table == t.id for fk in o.fks)
                }
                - set(out)
            )
            neigh = (out + inc)[: opts.max_neighbors]
            if neigh:
                lines.append("related tables: " + ", ".join(neigh))
        return "\n".join(lines)

    def build_all(self, opts: TableDocOpts) -> dict[str, str]:
        """Docs for every table in the catalog, keyed by table id."""
        return {tid: self.build(tid, opts) for tid in self.catalog.ids()}
