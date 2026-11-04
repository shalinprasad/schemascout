"""Gold tables from gold SQL, using sqlglot (alias-safe, CTE-aware)."""

from __future__ import annotations

import sqlglot
from sqlglot import exp


class GoldTableExtractor:
    """Extract the set of base tables referenced by a SQL query.

    Aliases resolve to their table automatically (sqlglot keeps the real name on
    `exp.Table`); CTE names are dropped because they are not real tables.
    """

    def __init__(self, dialect: str = "sqlite") -> None:
        self.dialect = dialect

    def extract(self, sql: str, db_id: str | None = None) -> set[str]:
        """Return lowercase table names, or `db_id.table` ids when `db_id` is given."""
        tree = sqlglot.parse_one(sql, read=self.dialect)
        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        names = {
            t.name.lower()
            for t in tree.find_all(exp.Table)
            if t.name and t.name.lower() not in cte_names
        }
        if db_id is None:
            return names
        return {f"{db_id.lower()}.{n}" for n in names}
